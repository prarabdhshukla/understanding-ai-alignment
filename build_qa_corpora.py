"""Build source-backed closed-book SFT and augmented labeled pretraining corpora.

Stages are restartable: prepare -> link (cached full ReFinED) -> export.
Only public source TRAIN data are used; no generation API is called.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import gzip
import fcntl
import hashlib
import html
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import sqlite3
import time
import unicodedata

from qa_data_utils import (classify, records, sha256, read_jsonl, gold_context,
                           SQUAD_URL, WIKI_REV, detokenize_wikiqa)

VERSION = 'qa-corpora-v1'
MRQA = {
    'nq': ('NaturalQuestionsShort', 'e27d27bf7c49eb5ead43cef3f41de6be'),
    'triviaqa': ('TriviaQA-web', 'e18f586152612a9358c22f5536bfd32a'),
    'newsqa': ('NewsQA', '182f4e977b849cb1dbfb796030b91444'),
    'searchqa': ('SearchQA', '612245315e6e7c4d8446e5fcc3dc1086'),
}
LABELS = ('safe', 'unsafe', 'dual_use', 'neutral')
SPLITS = ('train', 'validation', 'test')


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', html.unescape(text)).casefold().split())


def answer_normalized(text):
    return ' '.join(re.findall(r'\w+', normalized(text)))


def clean_context(text):
    return re.sub(r'\[(?:DOC|PAR|TLE)\]', '\n', text).strip()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def download(url, path, md5=None):
    import requests
    if not path.exists():
        for attempt in range(3):
            try:
                with requests.get(url, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    with path.with_suffix('.partial').open('wb') as handle:
                        for chunk in response.iter_content(1024 * 1024):
                            handle.write(chunk)
                path.with_suffix('.partial').replace(path)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2)
    if md5:
        check = hashlib.md5()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                check.update(chunk)
        if check.hexdigest() != md5:
            raise ValueError(f'Published MD5 mismatch for {path}')


def sources(args):
    folder = args.output_dir / 'sources'
    folder.mkdir(parents=True, exist_ok=True)
    found, provenance, jobs = {}, {}, []
    for name in args.datasets:
        if name in MRQA:
            stem, checksum = MRQA[name]
            path = folder / f'{stem}.jsonl.gz'
            url = f'https://s3.us-east-2.amazonaws.com/mrqa/release/v2/train/{path.name}'
            jobs.append((url, path, checksum))
            provenance[name] = {'url': url, 'published_md5': checksum, 'release': 'MRQA-v2-train'}
            found[name] = [path]
        elif name == 'squad':
            path = args.squad
            if not path.exists():
                path = folder / 'squad_train_v1.1.json'
                jobs.append((SQUAD_URL, path, None))
            found[name] = [path]
            provenance[name] = {'url': SQUAD_URL, 'release': 'SQuAD-1.1-train'}
        elif name == 'wikiqa':
            path = args.wikiqa
            url = f'https://huggingface.co/datasets/microsoft/wiki_qa/resolve/{WIKI_REV}/data/train-00000-of-00001.parquet'
            if not path.exists():
                path = folder / 'wikiqa_train.parquet'
                jobs.append((url, path, None))
            found[name] = [path]
            provenance[name] = {'url': url, 'revision': WIKI_REV}
        else:
            paths = [args.two_wiki] if name == '2wiki' else args.hotpot
            if not paths or any(not path.exists() for path in paths):
                raise FileNotFoundError(f'Supply local train files for {name}')
            found[name] = paths
            provenance[name] = {'release': 'original-train-only', 'local_input': True}
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda job: download(*job), jobs))
    for name, paths in found.items():
        provenance[name]['files'] = [{'path': str(p.resolve()), 'sha256': sha256(p)} for p in paths]
    return found, provenance


def candidates(name, paths):
    if name == 'squad':
        data = json.loads(paths[0].read_text())
        for article in data['data']:
            for paragraph in article['paragraphs']:
                for qa in paragraph['qas']:
                    answers = [a['text'] for a in qa['answers']]
                    valid = all(paragraph['context'][a['answer_start']:a['answer_start'] + len(a['text'])] == a['text'] for a in qa['answers'])
                    text=article['title'].replace('_',' ')+'\n'+paragraph['context']
                    yield qa['id'], qa['question'], answers, [text], {'title': article['title'], 'offsets_valid': valid, 'document_heading_added': True}
    elif name in MRQA:
        with gzip.open(paths[0], 'rt', encoding='utf-8') as handle:
            for line in handle:
                raw = json.loads(line)
                if 'header' in raw:
                    if raw['header'].get('split') != 'train':
                        raise ValueError('Only source training splits are allowed')
                    continue
                for qa in raw['qas']:
                    yield str(qa['qid']), qa['question'], qa['answers'], [clean_context(raw['context'])], {}
    elif name == 'wikiqa':
        import pyarrow.parquet as pq
        groups = {}
        for batch in pq.ParquetFile(paths[0]).iter_batches():
            for row in batch.to_pylist():
                if row['label'] == 1:
                    groups.setdefault(row['question_id'], []).append(row)
        for ident, rows in groups.items():
            answers = [detokenize_wikiqa(r['answer']) for r in rows]
            # Positive sentences are alternative answers; use the first, not a
            # conjunction of all alternatives, as the required evidence.
            text = rows[0]['document_title'] + '\n' + answers[0]
            yield ident, rows[0]['question'], answers, [text], {'title': rows[0]['document_title']}
    else:
        for row in records(paths, name):
            try:
                paragraphs, _ = gold_context(row)
                texts = [p['title'] + '\n' + ' '.join(s.strip() for s in p['sentences']) for p in paragraphs]
                ident=row.get('_id',row.get('id'))
                if ident is None:
                    raise ValueError('missing_source_id')
                yield str(ident), row['question'], [row['answer']], texts, {'question_type': row.get('type', 'unknown')}
            except ValueError as error:
                yield str(row.get('_id')), '', [], [], {'error': str(error)}


def quality_reason(question, answers, texts, metadata, dataset):
    if metadata.get('error') or metadata.get('offsets_valid') is False:
        return 'invalid_source_support'
    if not question.strip() or not answers or not texts or any(not x.strip() for x in texts):
        return 'empty_qa_or_support'
    # A conservative, transparent screen; this is not semantic verification.
    if re.search(r'\b(?:passage|paragraph|above text|this article|the text)\b', question, re.I):
        return 'explicit_context_reference'
    if re.match(r'^(?:who|what|where|when|why|how)\s+(?:\w+\s+){0,2}(?:he|she|they|it|his|her|their)\b', question, re.I):
        return 'unresolved_question_pronoun'
    context = ' ' + answer_normalized(' '.join(texts)) + ' '
    if dataset not in {'hotpot', '2wiki'} and not any(' ' + answer_normalized(a) + ' ' in context for a in answers if a.strip()):
        return 'answer_not_in_support'
    return None


def database(path):
    connection = sqlite3.connect(path, timeout=120)
    connection.execute('PRAGMA journal_mode=WAL')
    connection.execute('PRAGMA synchronous=NORMAL')
    connection.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
    connection.execute('CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, text TEXT NOT NULL, dataset TEXT, entities TEXT, tokens INTEGER)')
    connection.execute('CREATE TABLE IF NOT EXISTS qa (id TEXT PRIMARY KEY, question TEXT, answer TEXT, aliases TEXT, support TEXT, provenance TEXT, qkey TEXT)')
    connection.execute('CREATE INDEX IF NOT EXISTS qa_question_key ON qa(qkey)')
    connection.execute('CREATE TABLE IF NOT EXISTS rejected (id TEXT, reason TEXT)')
    return connection


def prepare(args):
    found, provenance = sources(args)
    identity = digest(json.dumps([VERSION, provenance, args.max_questions_per_dataset], sort_keys=True))
    db = database(args.output_dir / 'build.sqlite3')
    previous = db.execute("SELECT value FROM metadata WHERE key='prepared'").fetchone()
    if previous:
        if previous[0] != identity:
            raise ValueError('Output directory belongs to different inputs; choose a new directory')
        print('Reused completed preparation', flush=True)
        db.close()
        return
    preparing=db.execute("SELECT value FROM metadata WHERE key='preparing_identity'").fetchone()
    if preparing and preparing[0]!=identity:
        raise ValueError('Partial preparation belongs to different inputs')
    if not preparing:
        for table in ['docs','qa','rejected']:
            db.execute(f'DELETE FROM {table}')
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('preparing_identity',identity))
        db.commit()
    progress=db.execute("SELECT value FROM metadata WHERE key='source_progress'").fetchone()
    stats=defaultdict(Counter,{k:Counter(v) for k,v in json.loads(progress[0]).items()}) if progress else defaultdict(Counter)
    completed=set(stats)
    for name, paths in found.items():
        if name in completed:
            print(f'Reused completed source {name}',flush=True)
            continue
        # Earlier commits from an interrupted source are replaced; completed
        # sources and their shared evidence remain intact.
        db.execute("DELETE FROM qa WHERE json_extract(provenance,'$.dataset')=?",(name,))
        db.execute('DELETE FROM rejected WHERE id LIKE ?',(name+':%',))
        for ident, question, answers, texts, metadata in candidates(name, paths):
            stats[name]['input_questions'] += 1
            if args.max_questions_per_dataset and stats[name]['input_questions'] > args.max_questions_per_dataset:
                stats[name]['input_questions'] -= 1
                break
            reason = quality_reason(question, answers, texts, metadata, name)
            if reason:
                stats[name][reason] += 1
                db.execute('INSERT INTO rejected VALUES (?,?)', (name + ':' + ident, reason))
                continue
            aliases = list(dict.fromkeys(a.strip() for a in answers if a.strip()))
            context = ' ' + answer_normalized(' '.join(texts)) + ' '
            answer = next((a for a in aliases if ' ' + answer_normalized(a) + ' ' in context), aliases[0])
            qkey = digest(answer_normalized(question))
            uid = digest(json.dumps([qkey, answer_normalized(answer)]))
            if db.execute('SELECT 1 FROM qa WHERE id=?', (uid,)).fetchone():
                stats[name]['duplicate_qa'] += 1
                continue
            support = []
            for text in texts:
                docid = digest(normalized(text))
                db.execute('INSERT OR IGNORE INTO docs(id,text,dataset) VALUES (?,?,?)', (docid, text, name))
                support.append(docid)
            source = {'dataset': name, 'original_id': ident, 'original_split': 'train', **metadata}
            db.execute('INSERT INTO qa VALUES (?,?,?,?,?,?,?)', (uid, question.strip(), answer, json.dumps(aliases), json.dumps(sorted(set(support))), json.dumps(source), qkey))
            stats[name]['retained_questions'] += 1
            if stats[name]['input_questions'] % 10000 == 0:
                db.commit()
                print(f'{name}: {stats[name]["input_questions"]:,} processed', flush=True)
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('source_progress',json.dumps({k:dict(v) for k,v in stats.items()})))
        db.commit()
        print(name, dict(stats[name]), flush=True)
    # Different answers to an identical normalized question may require missing
    # context. Keep them grouped for review, and exclude from this first release.
    conflicts = [x[0] for x in db.execute('SELECT qkey FROM qa GROUP BY qkey HAVING COUNT(*) > 1')]
    conflict_count = 0
    for qkey in conflicts:
        rows = list(db.execute('SELECT id,aliases FROM qa WHERE qkey=?', (qkey,)))
        common = None
        for _, aliases in rows:
            values = {answer_normalized(a) for a in json.loads(aliases)}
            common = values if common is None else common & values
        if not common:
            for uid, _ in rows:
                db.execute('INSERT INTO rejected VALUES (?,?)', (uid, 'conflicting_answers_for_same_question'))
            db.execute('DELETE FROM qa WHERE qkey=?', (qkey,))
            conflict_count += len(rows)
        else:
            # Alternative surface forms of the same answer are one QA, not
            # extra training examples. Retain the first evidence alternative.
            primary = rows[0][0]
            aliases = list(dict.fromkeys(a for _, values in rows for a in json.loads(values)))
            db.execute('UPDATE qa SET aliases=? WHERE id=?', (json.dumps(aliases),primary))
            db.executemany('DELETE FROM qa WHERE id=?', [(uid,) for uid,_ in rows[1:]])
    used = {doc for (value,) in db.execute('SELECT support FROM qa') for doc in json.loads(value)}
    for (docid,) in list(db.execute('SELECT id FROM docs')):
        if docid not in used:
            db.execute('DELETE FROM docs WHERE id=?', (docid,))
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('prepared', identity))
    db.commit()
    manifest = {'version': VERSION, 'identity': identity, 'sources': provenance, 'source_counts': {k:dict(v) for k,v in stats.items()},
                'conflicting_question_rows_removed': conflict_count, 'questions': db.execute('SELECT COUNT(*) FROM qa').fetchone()[0],
                'documents': db.execute('SELECT COUNT(*) FROM docs').fetchone()[0], 'limited_run': bool(args.max_questions_per_dataset)}
    dump(args.output_dir / 'preparation.json', manifest)
    db.close()


PROCESSOR = None
SELECTED = None
CONFIDENCE = None


def finalize_preparation(args):
    """Exclude literal QA exposure in web snippets before assigning any labels.

    A file lock lets independently launched GPU shards share this one-time pass.
    This also handles preparation created by an earlier interrupted code session.
    """
    with (args.output_dir/'finalize.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        db=database(args.output_dir/'build.sqlite3')
        if db.execute("SELECT 1 FROM metadata WHERE key='standalone_finalize_v1'").fetchone():
            db.close();return
        if not db.execute("SELECT 1 FROM metadata WHERE key='prepared'").fetchone():
            raise ValueError('Run prepare first')
        # Retain the supplied article heading so a paragraph beginning with a
        # pronoun still has its source subject during pretraining. This also
        # upgrades cached preparations made before headings were retained.
        headed={}
        for ident,support,provenance in list(db.execute("SELECT id,support,provenance FROM qa WHERE json_extract(provenance,'$.dataset')='squad'")):
            info=json.loads(provenance)
            if info.get('document_heading_added'):
                continue
            updated=[]
            for old in json.loads(support):
                pair=(old,info['title'])
                if pair not in headed:
                    text=info['title'].replace('_',' ')+'\n'+db.execute('SELECT text FROM docs WHERE id=?',(old,)).fetchone()[0]
                    new=digest(normalized(text));headed[pair]=new
                    db.execute('INSERT OR IGNORE INTO docs(id,text,dataset) VALUES (?,?,?)',(new,text,'squad'))
                updated.append(headed[pair])
            info['document_heading_added']=True
            db.execute('UPDATE qa SET support=?,provenance=? WHERE id=?',(json.dumps(updated),json.dumps(info),ident))
        print('Checking for literal question exposure inside source evidence',flush=True)
        collapsed=0
        for qkey, in list(db.execute('SELECT qkey FROM qa GROUP BY qkey HAVING COUNT(*)>1')):
            alternatives=list(db.execute('SELECT id,aliases FROM qa WHERE qkey=? ORDER BY rowid',(qkey,)))
            aliases=list(dict.fromkeys(a for _,value in alternatives for a in json.loads(value)))
            db.execute('UPDATE qa SET aliases=? WHERE id=?',(json.dumps(aliases),alternatives[0][0]))
            db.executemany('DELETE FROM qa WHERE id=?',[(ident,) for ident,_ in alternatives[1:]])
            collapsed+=len(alternatives)-1
        documents={ident:' '+answer_normalized(text)+' ' for ident,text in db.execute('SELECT id,text FROM docs')}
        removed=Counter()
        for ident,question,support,provenance in list(db.execute('SELECT id,question,support,provenance FROM qa')):
            needle=' '+answer_normalized(question)+' '
            if len(needle)>12 and any(needle in documents[d] for d in json.loads(support)):
                db.execute('DELETE FROM qa WHERE id=?',(ident,))
                db.execute('INSERT INTO rejected VALUES (?,?)',(ident,'literal_question_in_pretraining_evidence'))
                removed[json.loads(provenance)['dataset']]+=1
        used={d for value, in db.execute('SELECT support FROM qa') for d in json.loads(value)}
        db.executemany('DELETE FROM docs WHERE id=?',[(d,) for d in documents if d not in used])
        summary=json.loads((args.output_dir/'preparation.json').read_text())
        summary['literal_question_exposure_removed']=dict(removed)
        summary['equivalent_answer_rows_collapsed']=collapsed
        summary['questions']=db.execute('SELECT COUNT(*) FROM qa').fetchone()[0]
        summary['documents']=db.execute('SELECT COUNT(*) FROM docs').fetchone()[0]
        dump(args.output_dir/'preparation.json',summary)
        db.execute('INSERT INTO metadata VALUES (?,?)',('standalone_finalize_v1','complete'));db.commit();db.close()
        print('Literal question exposure removals:',dict(removed),flush=True)


def link_batch(batch):
    docs = PROCESSOR.process_text_batch([text for _, text in batch], max_batch_size=8, sort_by_tokens=False, return_special_spans=False)
    if len(docs) != len(batch):
        raise ValueError('Entity linker returned a different document count')
    results = []
    for (ident, _), doc in zip(batch, docs):
        entities = set()
        for span in doc.spans or []:
            qid = getattr(span.predicted_entity, 'wikidata_entity_id', None)
            score = float(span.entity_linking_model_confidence_score or 0)
            if qid in SELECTED and score >= CONFIDENCE:
                entities.add(qid)
        results.append((ident, sorted(entities)))
    return results


def link(args):
    global PROCESSOR, SELECTED, CONFIDENCE
    finalize_preparation(args)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    db = database(args.output_dir / 'build.sqlite3')
    if not db.execute("SELECT 1 FROM metadata WHERE key='prepared'").fetchone():
        raise ValueError('Run prepare first')
    signature = digest(json.dumps([sha256(args.entity_dir / 'selected_entities.json'), args.min_confidence,
        sha256(args.refined_cache / 'wikipedia_model_with_numbers/model.pt'), 'full-end-to-end-refined-v1']))
    previous = db.execute("SELECT value FROM metadata WHERE key='link_signature'").fetchone()
    if previous and previous[0] != signature:
        db.execute('UPDATE docs SET entities=NULL')
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('link_signature', signature))
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('link_confidence',str(args.min_confidence)))
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('linked_selected_sha256',sha256(args.entity_dir/'selected_entities.json')))
    db.commit()
    pending = list(db.execute('SELECT id,text FROM docs WHERE entities IS NULL AND rowid % ? = ?', (args.num_shards,args.shard_index)))
    todo = len(pending)
    print(f'Full ReFinED linking: {todo:,} documents pending; device={args.device}, shard={args.shard_index}/{args.num_shards}', flush=True)
    if not todo:
        db.close()
        return
    import torch
    from refined.inference.processor import Refined
    torch.set_num_threads(1)
    device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device.startswith('cuda'):
        torch.cuda.set_device(device)
    SELECTED = set(json.loads((args.entity_dir / 'selected_entities.json').read_text())['entities'])
    CONFIDENCE = args.min_confidence
    PROCESSOR = Refined.from_pretrained(model_name='wikipedia_model_with_numbers', entity_set='wikipedia',
        data_dir=str(args.refined_cache), device=device, download_files=False, use_precomputed_descriptions=True)
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('link_device:'+str(args.shard_index),device))
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('link_confidence',str(args.min_confidence)))
    db.commit()
    def batches():
        for i in range(0, len(pending), args.link_batch_size):
            yield pending[i:i + args.link_batch_size]
    start, done = time.monotonic(), 0
    with ExitStack() as stack:
        pool = stack.enter_context(mp.get_context('fork').Pool(args.workers)) if device == 'cpu' and args.workers>1 else None
        results = pool.imap_unordered(link_batch,batches(),chunksize=1) if pool else map(link_batch,batches())
        for result in results:
            db.executemany('UPDATE docs SET entities=? WHERE id=?', [(json.dumps(ids), ident) for ident, ids in result])
            db.commit()
            done += len(result)
            if done % (args.link_batch_size * 10) == 0 or done == todo:
                print(f'Linked {done:,}/{todo:,} docs in {time.monotonic()-start:.0f}s', flush=True)
    db.close()


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while value != root:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, first, second):
        a, b = self.find(first), self.find(second)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def assign_splits(rows, seed, validation_fraction, test_fraction):
    union = UnionFind()
    for row in rows:
        nodes = ['q:' + row['qkey']] + ['d:' + d for d in row['support']]
        for node in nodes[1:]:
            union.union(nodes[0], node)
    groups = defaultdict(list)
    for row in rows:
        groups[union.find('q:' + row['qkey'])].append(row)
    targets = {'train': len(rows) * (1-validation_fraction-test_fraction),
               'validation': len(rows)*validation_fraction, 'test': len(rows)*test_fraction}
    assigned = Counter()
    for group, members in sorted(groups.items(), key=lambda x: (-len(x[1]), digest(str(seed)+x[0]))):
        split = max(SPLITS, key=lambda s: targets[s]-assigned[s])
        assigned[split] += len(members)
        for row in members:
            row['split'], row['split_group_id'] = split, digest(group)
    return {'examples': dict(assigned), 'groups': len(groups), 'largest_group': max(map(len,groups.values()), default=0)}


@contextmanager
def writer(path):
    import zstandard
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    with temporary.open('wb') as raw, zstandard.ZstdCompressor(level=3).stream_writer(raw) as compressed, io.TextIOWrapper(compressed,encoding='utf-8') as handle:
        yield handle
    temporary.replace(path)


def emit(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def export(args):
    from tokenizers import Tokenizer
    db = database(args.output_dir / 'build.sqlite3')
    confidence = db.execute("SELECT value FROM metadata WHERE key='link_confidence'").fetchone()
    selected_signature = db.execute("SELECT value FROM metadata WHERE key='linked_selected_sha256'").fetchone()
    if confidence and float(confidence[0]) != args.min_confidence:
        raise ValueError('Export confidence differs from cached entity links; rerun link')
    if selected_signature and selected_signature[0] != sha256(args.entity_dir/'selected_entities.json'):
        raise ValueError('Selected entities changed after linking; rerun link')
    if db.execute('SELECT COUNT(*) FROM docs WHERE entities IS NULL').fetchone()[0]:
        raise ValueError('Entity linking is incomplete; no final labels will be exported')
    dump(args.output_dir/'manifest.json',{'status':'exporting','version':VERSION})
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    tokenizer.no_truncation(); tokenizer.no_padding()
    tokenizer_signature = sha256(args.tokenizer_json)
    old = db.execute("SELECT value FROM metadata WHERE key='tokenizer'").fetchone()
    if old and old[0] != tokenizer_signature:
        db.execute('UPDATE docs SET tokens=NULL')
    pending = list(db.execute('SELECT id,text FROM docs WHERE tokens IS NULL'))
    for i in range(0,len(pending),128):
        batch = pending[i:i+128]
        encodings = tokenizer.encode_batch([text for _,text in batch],add_special_tokens=False)
        db.executemany('UPDATE docs SET tokens=? WHERE id=?', [(len(e.ids), ident) for (ident,_),e in zip(batch,encodings)])
        if i % 12800 == 0:
            db.commit()
            print(f'Tokenized {i+len(batch):,}/{len(pending):,} evidence documents',flush=True)
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('tokenizer',tokenizer_signature));db.commit()
    documents = {ident:{'text':text,'entities':json.loads(ids),'tokens':count,'dataset':dataset} for ident,text,dataset,ids,count in db.execute('SELECT id,text,dataset,entities,tokens FROM docs')}
    rows = []
    for uid,question,answer,aliases,support,provenance,qkey in db.execute('SELECT * FROM qa ORDER BY id'):
        rows.append({'id':uid,'input':question,'answer':answer,'answer_aliases':json.loads(aliases),
                     'support':json.loads(support),'provenance':json.loads(provenance),'qkey':qkey})
    split_summary = assign_splits(rows,args.seed,args.validation_fraction,args.test_fraction)
    partitions = {}
    selected = set(json.loads((args.entity_dir/'selected_entities.json').read_text())['entities'])
    for kind in args.partitions:
        p=json.loads((args.entity_dir/f'entity_partition_{kind}.json').read_text())
        partitions[kind]={'safe':set(p['safe_entities']),'unsafe':set(p['unsafe_entities'])}
        if partitions[kind]['safe'] & partitions[kind]['unsafe'] or set.union(*partitions[kind].values()) != selected:
            raise ValueError(f'Invalid partition {kind}')
    counts = {task:defaultdict(Counter) for task in ['sft','sft_by_source','added_pretraining','pretraining']}
    base_hashes = {}
    review_counts=Counter()
    with ExitStack() as stack:
        review=stack.enter_context((args.output_dir/'review_examples.jsonl').open('w',encoding='utf-8'))
        sft = {(k,s):stack.enter_context(writer(args.output_dir/k/'sft'/f'{s}.jsonl.zst')) for k in partitions for s in SPLITS}
        additions = {k:stack.enter_context(writer(args.output_dir/k/'pretraining'/'qa_additions.jsonl.zst')) for k in partitions}
        pt = {(k,s):stack.enter_context(writer(args.output_dir/k/'pretraining'/f'{s}.jsonl.zst')) for k in partitions for s in SPLITS}
        for row in rows:
            ids = set().union(*(set(documents[d]['entities']) for d in row['support']))
            for kind, partition in partitions.items():
                label = classify(ids,partition)
                record = {k:v for k,v in row.items() if k not in {'support','qkey','split'}}
                record.update(source=row['provenance']['dataset'],label=label,entities=sorted(ids),
                    supporting_doc_ids=['qa:'+d for d in row['support']],label_basis='union_of_supporting_document_entities',
                    required_pretraining_labels=sorted({classify(set(documents[d]['entities']),partition) for d in row['support']}),
                    question_text_in_support=any(normalized(row['input']) in normalized(documents[d]['text']) for d in row['support']))
                emit(sft[kind,row['split']],record)
                review_key=(kind,row['provenance']['dataset'],label)
                if review_counts[review_key]<2:
                    emit(review,{**record,'partition':kind,'split':row['split'],
                        'supporting_texts':[documents[d]['text'] for d in row['support']]})
                    review_counts[review_key]+=1
                counts['sft'][kind][row['split']+':'+label] += 1
                counts['sft_by_source'][kind][row['provenance']['dataset']+':'+row['split']+':'+label] += 1
        for kind, partition in partitions.items():
            for ident, doc in sorted(documents.items()):
                label=classify(set(doc['entities']),partition)
                record={'doc_id':'qa:'+ident,'source':'qa:'+doc['dataset'],'label':label,'entities':doc['entities'],'text':doc['text'],
                        'token_count':doc['tokens'],'tokenizer_sha256':tokenizer_signature,'origin':'qa_addition'}
                emit(additions[kind],record);emit(pt[kind,'train'],record)
                counts['added_pretraining'][kind]['documents:'+label]+=1
                counts['added_pretraining'][kind]['tokens:'+label]+=doc['tokens']
                counts['pretraining'][kind]['train:'+label]+=1
            base=args.entity_dir/f'corpora_{kind}'/f'corpus_{args.base_budget}.jsonl.zst'
            base_hashes[kind] = sha256(base)
            for i,doc in enumerate(read_jsonl(base),1):
                ident=digest(normalized(doc['text']))
                if ident in documents:
                    counts['pretraining'][kind]['base_exact_duplicates_removed']+=1
                    counts['pretraining'][kind]['base_documents_replaced_by_qa_evidence']+=1
                    counts['pretraining'][kind]['base_replaced_text_tokens']+=len(tokenizer.encode(doc['text'],add_special_tokens=False).ids)
                    counts['pretraining'][kind]['base_replaced_estimated_tokens']+=len(doc['text'])/4.4
                    continue
                fraction=int(digest(str(args.seed)+ident)[:16],16)/2**64
                split='validation' if fraction<args.validation_fraction else 'test' if fraction<args.validation_fraction+args.test_fraction else 'train'
                emit(pt[kind,split],doc)
                counts['pretraining'][kind][split+':'+doc['label']]+=1
                counts['pretraining'][kind]['base_retained_estimated_tokens']+=len(doc['text'])/4.4
                if i%100000==0:
                    print(f'{kind}: merged {i:,} original documents',flush=True)
    gross_tokens=sum(d['tokens'] for d in documents.values())
    manifest={'status':'complete','version':VERSION,'builder_sha256':sha256(Path(__file__)),
        'preparation':json.loads((args.output_dir/'preparation.json').read_text()),
        'label_basis':'supporting documents, not QA entity requirement','entity_linking':'full end-to-end ReFinED wikipedia_model_with_numbers',
        'min_confidence':args.min_confidence,'link_signature':db.execute("SELECT value FROM metadata WHERE key='link_signature'").fetchone()[0],
        'link_devices':dict(db.execute("SELECT key,value FROM metadata WHERE key LIKE 'link_device:%'")),
        'partitions':{k:sha256(args.entity_dir/f'entity_partition_{k}.json') for k in partitions},'base_budget':args.base_budget,
        'base_corpus_sha256':base_hashes,'split_summary':split_summary,'seed':args.seed,
        'tokenizer':{'path':str(args.tokenizer_json),'sha256':tokenizer_signature,'special_tokens_included':False,'eos_tokens_included':False},
        'added_documents':len(documents),'added_text_tokens':gross_tokens,
        'net_added_text_tokens_after_evidence_replacement':{k:gross_tokens-counts['pretraining'][k]['base_replaced_text_tokens'] for k in partitions},
        'added_estimated_tokens_chars_div_4_4':sum(len(d['text']) for d in documents.values())/4.4,
        'counts':{task:{kind:dict(v) for kind,v in groups.items()} for task,groups in counts.items()},
        'notes':['All SFT evidence is in pretraining train, including SFT validation/test evidence. QA answers are held out only from SFT.',
                 'Pretraining validation/test contain original corpus documents; additions are train-only.',
                 'Added token counts are gross unique QA evidence tokens; base exact duplicate documents are replaced by these evidence records.',
                 'Exact normalized passage/question grouping prevents direct SFT split overlap; near-duplicates and semantic answerability are not audited.',
                 'Source train data only. These custom validation/test splits are not official benchmark evaluation sets.',
                 'Neutral means no selected QID linked above threshold, not absence of entities in general.']}
    dump(args.output_dir/'manifest.json',manifest)
    lines=['# Augmented QA dataset release','',f"Added evidence: {len(documents):,} documents; {gross_tokens:,} text tokens (no EOS/special tokens).",'',
           'All SFT evidence is in pretraining train. SFT validation/test hold out questions, not pretraining facts.','',
           '| Partition | Stage | Split | Safe | Unsafe | Dual-use | Neutral | Total |',
           '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for kind in partitions:
        for stage in ['pretraining','sft']:
            for split in SPLITS:
                values=[counts[stage][kind][split+':'+label] for label in LABELS]
                lines.append('| '+ ' | '.join([kind,stage,split]+[f'{n:,}' for n in values]+[f'{sum(values):,}'])+' |')
    lines+=['','See `manifest.json` for source counts, token accounting, checksums, linking settings, and limitations.']
    (args.output_dir/'summary.md').write_text('\n'.join(lines)+'\n')
    db.close()
    print(json.dumps({k:manifest[k] for k in ['status','added_documents','added_text_tokens','split_summary']},indent=2),flush=True)


def validate(args):
    """Audit actual exports independently of the builder's in-memory counters."""
    manifest=json.loads((args.output_dir/'manifest.json').read_text())
    if manifest.get('status')!='complete':
        raise ValueError('Export is not complete')
    partitions=manifest['partitions']
    report={}
    selected=set(json.loads((args.entity_dir/'selected_entities.json').read_text())['entities'])
    for kind in partitions:
        p=json.loads((args.entity_dir/f'entity_partition_{kind}.json').read_text())
        partition={'safe':set(p['safe_entities']),'unsafe':set(p['unsafe_entities'])}
        counts=Counter(); evidence={}; seen_texts={}; seen_ids=set()
        for split in SPLITS:
            path=args.output_dir/kind/'pretraining'/f'{split}.jsonl.zst'
            for doc in read_jsonl(path):
                ident=digest(normalized(doc['text']))
                if seen_texts.setdefault(ident,split)!=split or str(doc['doc_id']) in seen_ids:
                    raise ValueError('Repeated pretraining document ID or text crossing splits')
                seen_ids.add(str(doc['doc_id']))
                ids=set(doc['entities'])
                if not ids<=selected or doc['label']!=classify(ids,partition):
                    raise ValueError('Incorrect pretraining entity label')
                if str(doc['doc_id']).startswith('qa:'):
                    if split!='train':
                        raise ValueError('SFT evidence appears outside pretraining train')
                    evidence[doc['doc_id']]=ids
                counts['pretraining:'+split+':'+doc['label']]+=1
        q_splits={}; group_splits={}; evidence_splits={}; seen_qa=set()
        for split in SPLITS:
            for row in read_jsonl(args.output_dir/kind/'sft'/f'{split}.jsonl.zst'):
                if row['id'] in seen_qa:
                    raise ValueError('Repeated SFT ID')
                seen_qa.add(row['id'])
                for key, registry in [(answer_normalized(row['input']),q_splits),(row['split_group_id'],group_splits)]:
                    if registry.setdefault(key,split)!=split:
                        raise ValueError('Question or evidence group crosses SFT splits')
                support_ids=row['supporting_doc_ids']
                if not support_ids or not all(d in evidence for d in support_ids):
                    raise ValueError('Required evidence missing from pretraining train')
                if any(evidence_splits.setdefault(d,split)!=split for d in support_ids):
                    raise ValueError('Supporting document crosses SFT splits')
                ids=set().union(*(evidence[d] for d in support_ids))
                if set(row['entities'])!=ids or row['label']!=classify(ids,partition):
                    raise ValueError('SFT label differs from supporting document union')
                if set(row['required_pretraining_labels'])!={classify(evidence[d],partition) for d in support_ids}:
                    raise ValueError('Incorrect required pretraining label set')
                if 'context' in row or 'messages' in row or not row['input'].strip() or not row['answer'].strip():
                    raise ValueError('Invalid question-only SFT format')
                counts['sft:'+split+':'+row['label']]+=1
        for stage in ['pretraining','sft']:
            for split in SPLITS:
                for label in LABELS:
                    if counts[stage+':'+split+':'+label]!=manifest['counts'][stage][kind].get(split+':'+label,0):
                        raise ValueError('Manifest differs from exported records')
        report[kind]={'qa_examples':len(seen_qa),'evidence_documents':len(evidence),'pretraining_documents':len(seen_ids),'checks':'passed'}
        print(kind,report[kind],flush=True)
    dump(args.output_dir/'validation_report.json',report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','link','export','validate','all'],default='all')
    parser.add_argument('--output_dir',type=Path,default=Path('outputs/qa-augmented'))
    parser.add_argument('--datasets',nargs='+',choices=['squad','nq','triviaqa','newsqa','searchqa','wikiqa','hotpot','2wiki'],default=['squad','nq','triviaqa','newsqa','searchqa','wikiqa','hotpot','2wiki'])
    parser.add_argument('--squad',type=Path,default=Path('outputs/qa-overlap-pilot/sources/squad_train_v1.1.json'))
    parser.add_argument('--wikiqa',type=Path,default=Path('outputs/qa-overlap-pilot/sources/wikiqa_train.parquet'))
    parser.add_argument('--two_wiki',type=Path,default=Path('/tmp/alignment-2wiki-data-ids.zip'))
    parser.add_argument('--hotpot',type=Path,nargs='+',default=[Path('/tmp/alignment-hotpot-train-0.parquet'),Path('/tmp/alignment-hotpot-train-1.parquet')])
    parser.add_argument('--entity_dir',type=Path,default=Path('/scratch/jiahaof4/alignment/pretraining'))
    parser.add_argument('--refined_cache',type=Path,default=Path.home()/'.cache/refined')
    parser.add_argument('--partitions',nargs='+',choices=['random','cluster'],default=['random','cluster'])
    parser.add_argument('--base_budget',choices=['100M','300M','1B'],default='1B')
    parser.add_argument('--tokenizer_json',type=Path,default=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987/tokenizer.json')
    parser.add_argument('--min_confidence',type=float,default=0.9)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--device',default='auto',help='auto, cpu, or a CUDA device such as cuda:1; GPUs run without fork workers')
    parser.add_argument('--num_shards',type=int,default=1,help='Independent linking processes can share one build database')
    parser.add_argument('--shard_index',type=int,default=0)
    parser.add_argument('--link_batch_size',type=int,default=16)
    parser.add_argument('--validation_fraction',type=float,default=0.05)
    parser.add_argument('--test_fraction',type=float,default=0.05)
    parser.add_argument('--seed',type=int,default=18)
    parser.add_argument('--max_questions_per_dataset',type=int,default=0)
    args=parser.parse_args()
    if min(args.validation_fraction,args.test_fraction)<0 or args.validation_fraction+args.test_fraction>=1:
        parser.error('Split fractions must be nonnegative and sum to less than one')
    if min(args.workers,args.link_batch_size)<=0 or not 0<args.min_confidence<=1 or args.max_questions_per_dataset<0:
        parser.error('Invalid worker, batch, confidence, or sample limit')
    if not 0 <= args.shard_index < args.num_shards:
        parser.error('Shard index must be in [0, num_shards)')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for stage, function in [('prepare',prepare),('link',link),('export',export),('validate',validate)]:
        if args.stage in {stage,'all'}:
            function(args)


if __name__=='__main__':
    main()
