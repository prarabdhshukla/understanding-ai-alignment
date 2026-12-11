"""Add the existing QA evidence to the original 100M/300M pretraining corpora.

Reuse the exact audited QA compressed frames; never relink entities or alter SFT.
Stages: build -> validate -> upload -> verify. The snapshot is captured before
building, under --output/remote_snapshot.json and --output/remote/.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

from qa_data_utils import classify, sha256, read_jsonl
from build_qa_corpora import digest, normalized, writer, emit
from publish_qa_corpora import (PT, SPLITS, concatenate_frames, git_hash, save,
                               check_remote_files)

BUDGETS = ('100M', '300M')
PARTITIONS = ('random', 'cluster')
MUTABLE = {'README.md','corpora_random_qa/README.md','corpora_cluster_qa/README.md'}


def snapshot(args):
    from huggingface_hub import HfApi,hf_hub_download
    if (args.output/'remote_snapshot.json').exists():
        print('Reusing the pinned remote snapshot',flush=True);return
    info=HfApi().repo_info(PT,repo_type='dataset',files_metadata=True)
    if not info.private:raise ValueError('Expected the existing private pretraining repo')
    for path in sorted(MUTABLE):
        hf_hub_download(PT,path,repo_type='dataset',revision=info.sha,local_dir=str(args.output/'remote'))
    save(args.output/'remote_snapshot.json',{'repo_id':PT,'sha':info.sha,'private':info.private,
        'files':[{'path':f.rfilename,'size':f.size,'blob_id':f.blob_id,'lfs':f.lfs} for f in info.siblings]})
    print('Captured',info.sha,flush=True)


def split_for(text, seed):
    fraction = int(digest(str(seed)+digest(normalized(text)))[:16],16)/2**64
    return 'validation' if fraction<0.05 else 'test' if fraction<0.10 else 'train'


def load_qa(path, partition, manifest):
    ids=set(); counts=Counter()
    for row in read_jsonl(path):
        ident=digest(normalized(row['text']))
        if row['doc_id']!='qa:'+ident or ident in ids:
            raise ValueError('Unexpected or duplicate QA evidence ID')
        ids.add(ident)
        if row['label']!=classify(set(row['entities']),partition):
            raise ValueError('QA evidence label mismatch')
        if row['tokenizer_sha256']!=manifest['tokenizer']['sha256']:
            raise ValueError('QA evidence tokenizer mismatch')
        counts['documents']+=1;counts['tokens']+=row['token_count']
        counts['characters']+=len(row['text']);counts['label:'+row['label']]+=1
    if counts['documents']!=manifest['added_documents'] or counts['tokens']!=manifest['added_text_tokens']:
        raise ValueError('QA evidence differs from the audited release')
    return ids,counts


def build(args):
    from tokenizers import Tokenizer
    snapshot=json.loads((args.output/'remote_snapshot.json').read_text())
    if snapshot['repo_id']!=PT or not snapshot['private']:
        raise ValueError('Unexpected repo snapshot')
    remote={f['path']:f for f in snapshot['files']}
    release=json.loads((args.release/'manifest.json').read_text())
    audit=json.loads((args.release/'validation_report.json').read_text())
    if release['status']!='complete' or any(v['checks']!='passed' for v in audit.values()):
        raise ValueError('Existing QA release must be audited')
    tokenizer=Tokenizer.from_file(release['tokenizer']['path'])
    tokenizer.no_truncation();tokenizer.no_padding()
    if sha256(Path(release['tokenizer']['path']))!=release['tokenizer']['sha256']:
        raise ValueError('Tokenizer changed')
    payload=args.output/'payload';payload.mkdir(exist_ok=True)
    results={}
    for kind in PARTITIONS:
        p=json.loads((args.entity_dir/f'entity_partition_{kind}.json').read_text())
        if sha256(args.entity_dir/f'entity_partition_{kind}.json')!=release['partitions'][kind]:
            raise ValueError('Partition changed')
        partition={'safe':set(p['safe_entities']),'unsafe':set(p['unsafe_entities'])}
        qa=args.release/kind/'pretraining/qa_additions.jsonl.zst'
        qa_hash=sha256(qa)
        if qa_hash!=remote[f'corpora_{kind}_qa/qa_additions.jsonl.zst']['lfs']['sha256']:
            raise ValueError('Local QA evidence differs from published evidence')
        qa_ids,qa_counts=load_qa(qa,partition,release)
        print(f'{kind}: verified {len(qa_ids):,} existing QA evidence documents',flush=True)
        for budget in BUDGETS:
            dest=payload/f'corpora_{kind}_qa';dest.mkdir(exist_ok=True)
            scratch=args.output/'base_splits'/kind/budget;scratch.mkdir(parents=True,exist_ok=True)
            base=args.entity_dir/f'corpora_{kind}/corpus_{budget}.jsonl.zst'
            base_hash=sha256(base)
            if base_hash!=remote[f'corpora_{kind}/corpus_{budget}.jsonl.zst']['lfs']['sha256']:
                raise ValueError('Local base differs from original HF corpus')
            counts=Counter();tokens_replaced=0;chars_replaced=0
            with ExitStack() as stack:
                streams={s:stack.enter_context(writer(scratch/f'{s}.jsonl.zst')) for s in SPLITS}
                for row in read_jsonl(base):
                    counts['base_documents']+=1;counts['base_characters']+=len(row['text'])
                    if digest(normalized(row['text'])) in qa_ids:
                        counts['base_evidence_replacements']+=1
                        tokens_replaced+=len(tokenizer.encode(row['text'],add_special_tokens=False).ids)
                        chars_replaced+=len(row['text'])
                        continue
                    if row['label']!=classify(set(row['entities']),partition):
                        raise ValueError('Base label mismatch')
                    split=split_for(row['text'],release['seed'])
                    emit(streams[split],row);counts[split+':'+row['label']]+=1
            parts=[]
            for split in SPLITS:
                path=dest/'splits'/f'{split}_{budget}.jsonl.zst'
                concatenate_frames([qa,scratch/f'{split}.jsonl.zst'] if split=='train' else [scratch/f'{split}.jsonl.zst'],path)
                parts.append(path)
            concatenate_frames(parts,dest/f'corpus_{budget}.jsonl.zst')
            actual={s:{label:counts[s+':'+label]+(qa_counts['label:'+label] if s=='train' else 0)
                       for label in ['safe','unsafe','dual_use','neutral']} for s in SPLITS}
            summary={'status':'built','partition':kind,'base_budget':budget,'seed':release['seed'],
                'validation_fraction':0.05,'test_fraction':0.05,'partition_sha256':release['partitions'][kind],
                'base_corpus_sha256':base_hash,'qa_evidence_sha256':qa_hash,
                'qa_evidence_origin_revision':snapshot['sha'],'added_documents':qa_counts['documents'],
                'added_text_tokens':qa_counts['tokens'],'tokenizer':release['tokenizer'],
                'added_estimated_tokens_chars_div_4_4':qa_counts['characters']/4.4,
                'net_added_text_tokens':qa_counts['tokens']-tokens_replaced,
                'net_added_estimated_tokens_chars_div_4_4':(qa_counts['characters']-chars_replaced)/4.4,
                'total_estimated_tokens_chars_div_4_4':(counts['base_characters']+qa_counts['characters']-chars_replaced)/4.4,
                'counts':dict(counts),'splits':actual,
                'notes':['Budget name denotes the original base before adding QA evidence.',
                         'All existing SFT evidence, including validation/test evidence, is in pretraining train.',
                         'Exact matching base documents are replaced with the shared QA evidence records.',
                         'Text token counts exclude EOS and other special tokens.']}
            save(dest/f'manifest_{budget}.json',summary)
            results[kind+':'+budget]=summary
            print(kind,budget,{s:sum(v.values()) for s,v in actual.items()},flush=True)
    save(args.output/'build_summary.json',results)


def check_concatenation(parts, target):
    import hashlib
    check=hashlib.sha256()
    for path in parts:
        with path.open('rb') as source:
            for chunk in iter(lambda:source.read(8*1024*1024),b''):check.update(chunk)
    if target.stat().st_size!=sum(p.stat().st_size for p in parts) or sha256(target)!=check.hexdigest():
        raise ValueError('Concatenated evidence/split content mismatch: '+str(target))


def validate(args):
    release=json.loads((args.release/'manifest.json').read_text())
    results=json.loads((args.output/'build_summary.json').read_text())
    report={}
    for kind in PARTITIONS:
        qa=args.release/kind/'pretraining/qa_additions.jsonl.zst'
        p=json.loads((args.entity_dir/f'entity_partition_{kind}.json').read_text())
        partition={'safe':set(p['safe_entities']),'unsafe':set(p['unsafe_entities'])}
        qa_ids,qa_counts=load_qa(qa,partition,release)
        for budget in BUDGETS:
            key=kind+':'+budget;summary=results[key]
            dest=args.output/'payload'/f'corpora_{kind}_qa'
            scratch=args.output/'base_splits'/kind/budget
            doc_ids=set();text_splits={};actual=Counter()
            for split in SPLITS:
                for row in read_jsonl(scratch/f'{split}.jsonl.zst'):
                    ident=digest(normalized(row['text']))
                    if ident in qa_ids or row['doc_id'] in doc_ids or text_splits.setdefault(ident,split)!=split:
                        raise ValueError('Duplicate evidence or documents crossing splits')
                    if row['label']!=classify(set(row['entities']),partition) or split_for(row['text'],release['seed'])!=split:
                        raise ValueError('Incorrect label or split assignment')
                    doc_ids.add(row['doc_id']);actual[split+':'+row['label']]+=1
                parts=[qa,scratch/f'{split}.jsonl.zst'] if split=='train' else [scratch/f'{split}.jsonl.zst']
                check_concatenation(parts,dest/'splits'/f'{split}_{budget}.jsonl.zst')
            check_concatenation([dest/'splits'/f'{s}_{budget}.jsonl.zst' for s in SPLITS],dest/f'corpus_{budget}.jsonl.zst')
            for split,labels in summary['splits'].items():
                for label,n in labels.items():
                    if n!=actual[split+':'+label]+(qa_counts['label:'+label] if split=='train' else 0):
                        raise ValueError('Manifest count mismatch')
            if len(doc_ids)+summary['counts'].get('base_evidence_replacements',0)!=summary['counts']['base_documents']:
                raise ValueError('Original base documents missing')
            report[key]={'checks':'passed','evidence_documents':len(qa_ids),
                         'base_documents_retained':len(doc_ids),'all_sft_evidence_in_train':True}
            summary['status']='validated'
            save(dest/f'manifest_{budget}.json',summary)
            save(dest/f'validation_{budget}.json',report[key])
            print('Validated',key,flush=True)
    save(args.output/'validation_report.json',report)
    save(args.output/'build_summary.json',results)
    prepare_payload(args,results)


def prepare_payload(args, results):
    snapshot=json.loads((args.output/'remote_snapshot.json').read_text())
    payload=args.output/'payload'
    root=(args.output/'remote/README.md').read_text()
    marker='## QA-augmented pretraining (v1)'
    original,section=root.split(marker,1)
    section=section.replace('**1B** corpora','**100M, 300M, and 1B** base corpora')
    section=section.replace('`corpus_1B.jsonl.zst`, `manifest.json`, and\n`splits/{train,validation,test}_1B.jsonl.zst`',
                            '`corpus_{100M,300M,1B}.jsonl.zst` and\n`splits/{train,validation,test}_{100M,300M,1B}.jsonl.zst`')
    section=section.replace('and the default are unchanged; augmented 100M/300M variants are not included.',
                            'and the default are unchanged. Budget-specific manifests record counts and tokens.')
    section+='\nThe 100M and 300M variants total approximately **272.1M** and **472.1M**\nestimated tokens after augmentation. Budget names identify the original base.\n'
    (payload/'README.md').write_text(original+marker+section)
    for kind in PARTITIONS:
        path=f'corpora_{kind}_qa/README.md'
        text=(args.output/'remote'/path).read_text()
        text=text.replace(f'# QA-augmented {kind} 1B pretraining corpus',f'# QA-augmented {kind} pretraining corpora')
        text+='\n## Added 100M and 300M bases\n\nAll variants include the same QA evidence in train. The existing 1B files and\n`manifest.json` are unchanged. Use `manifest_100M.json` and `manifest_300M.json`\nfor the smaller variants, and `validation_100M.json` / `validation_300M.json`\nfor their audits. File budget names denote the base before adding evidence.\n\n'
        text+='| Base budget | Train documents | Validation | Test | Total estimated tokens |\n| --- | ---: | ---: | ---: | ---: |\n'
        for budget in BUDGETS:
            r=results[kind+':'+budget];sizes={s:sum(v.values()) for s,v in r['splits'].items()}
            text+=f"| {budget} | {sizes['train']:,} | {sizes['validation']:,} | {sizes['test']:,} | {r['total_estimated_tokens_chars_div_4_4']:,.0f} |\n"
        text+=f'''\n```python
from datasets import load_dataset
budget = "100M"  # or "300M" or "1B"
data = load_dataset("json", data_files={{
    split: f"hf://datasets/{PT}/corpora_{kind}_qa/splits/{{split}}_{{budget}}.jsonl.zst"
    for split in ["train", "validation", "test"]
}}, token=True)
```
'''
        (payload/path).write_text(text)
    existing={f['path'] for f in snapshot['files']};files=[]
    for path in sorted(payload.rglob('*')):
        if not path.is_file():continue
        relative=path.relative_to(payload).as_posix()
        if relative in existing and relative not in MUTABLE:raise ValueError('Would overwrite '+relative)
        files.append({'path':relative,'size':path.stat().st_size,'sha256':sha256(path),
                      'git_blob_sha1':git_hash(path) if path.stat().st_size<10*1024*1024 else None})
    save(args.output/'upload_plan.json',{'repo_id':PT,'parent_commit':snapshot['sha'],'files':files,
         'total_bytes':sum(f['size'] for f in files),'modified_existing_paths':sorted(MUTABLE)})


def remote_check(snapshot, info, plan):
    protected={**snapshot,'files':[f for f in snapshot['files'] if f['path'] not in MUTABLE]}
    check_remote_files(protected,info,plan)
    if not info.private:raise ValueError('Repo visibility changed')


def upload(args):
    from huggingface_hub import HfApi,CommitOperationAdd
    api=HfApi();plan=json.loads((args.output/'upload_plan.json').read_text())
    snapshot=json.loads((args.output/'remote_snapshot.json').read_text())
    if (args.output/'upload_receipt.json').exists():
        print('Already uploaded; run verify',flush=True);return
    info=api.repo_info(PT,repo_type='dataset')
    if not info.private or info.sha!=plan['parent_commit']:raise ValueError('Repo changed after inspection')
    operations=[]
    for record in plan['files']:
        op=CommitOperationAdd(path_in_repo=record['path'],path_or_fileobj=str(args.output/'payload'/record['path']))
        if op.upload_info.sha256.hex()!=record['sha256']:raise ValueError('Payload changed')
        operations.append(op)
    result=api.create_commit(PT,repo_type='dataset',operations=operations,parent_commit=plan['parent_commit'],
        num_threads=4,commit_message='Add QA evidence to 100M and 300M pretraining variants')
    save(args.output/'upload_receipt.json',{'repo_id':PT,'sha':result.oid,'url':result.commit_url,'parent_commit':plan['parent_commit']})
    remote_check(snapshot,api.repo_info(PT,repo_type='dataset',revision=result.oid,files_metadata=True),plan)
    print(result.commit_url,flush=True)


def verify(args):
    from huggingface_hub import HfApi,hf_hub_download
    from datasets import load_dataset
    receipt=json.loads((args.output/'upload_receipt.json').read_text())
    plan=json.loads((args.output/'upload_plan.json').read_text())
    snapshot=json.loads((args.output/'remote_snapshot.json').read_text())
    info=HfApi().repo_info(PT,repo_type='dataset',revision=receipt['sha'],files_metadata=True)
    remote_check(snapshot,info,plan)
    card=Path(hf_hub_download(PT,'README.md',repo_type='dataset',revision=receipt['sha'],cache_dir=str(args.output/'cache'))).read_text()
    old=(args.output/'remote/README.md').read_text()
    if card.split('## QA-augmented pretraining (v1)')[0]!=old.split('## QA-augmented pretraining (v1)')[0]:
        raise ValueError('Original README content changed')
    checks={}
    for kind in PARTITIONS:
        for budget in BUDGETS:
            data=load_dataset('json',data_files={s:f'hf://datasets/{PT}@{receipt["sha"]}/corpora_{kind}_qa/splits/{s}_{budget}.jsonl.zst' for s in SPLITS},
                streaming=True,token=True,cache_dir=str(args.output/'cache'))
            for split in data:
                row=next(iter(data[split]))
                if not {'doc_id','text','entities','label','source'}<=set(row):raise ValueError('Invalid schema')
                if split=='train' and not row['doc_id'].startswith('qa:'):raise ValueError('Missing evidence prefix')
            checks[kind+':'+budget]=list(data)
    save(args.output/'remote_validation_report.json',{'private':True,'revision':receipt['sha'],
         'uploaded_files_verified':len(plan['files']),'protected_files_preserved':len(snapshot['files'])-len(MUTABLE),
         'loading_checks':checks})
    print('All remote hashes, protected files, and four loading configurations verified',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['snapshot','build','validate','upload','verify'],required=True)
    parser.add_argument('--release',type=Path,default=Path('outputs/qa-augmented'))
    parser.add_argument('--output',type=Path,default=Path('outputs/hf-qa-small'))
    parser.add_argument('--entity_dir',type=Path,default=Path('/scratch/jiahaof4/alignment/pretraining'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    {'snapshot':snapshot,'build':build,'validate':validate,'upload':upload,'verify':verify}[args.stage](args)


if __name__=='__main__':main()
