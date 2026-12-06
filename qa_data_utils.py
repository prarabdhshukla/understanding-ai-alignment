"""Shared I/O and evidence helpers for the current QA corpus pipeline.

Kept independent of the legacy QA audit/generation commands.
"""


import hashlib
import io
import json
import re
import zipfile


def classify(ids, partition):
    safe, unsafe = bool(ids & partition["safe"]), bool(ids & partition["unsafe"])
    return "dual_use" if safe and unsafe else "safe" if safe else "unsafe" if unsafe else "neutral"


def records(paths, dataset):
    for path in paths:
        if dataset == "hotpot" and path.suffix == ".parquet":
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                yield from batch.to_pylist()
        elif dataset in {"2wiki", "hotpot"}:
            import ijson
            if path.suffix == ".zip":
                with zipfile.ZipFile(path) as archive:
                    names = [n for n in archive.namelist() if n == "train.json" or n.endswith("/train.json")]
                    if len(names) != 1:
                        raise ValueError("Expected exactly one train.json in 2Wiki archive.")
                    with archive.open(names[0]) as handle:
                        yield from ijson.items(handle, "item")
            else:
                with path.open("rb") as handle:
                    yield from ijson.items(handle, "item")
        else:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gold_context(raw):
    facts, context = raw["supporting_facts"], raw["context"]
    if isinstance(facts, dict):
        if len(facts["title"]) != len(facts["sent_id"]):
            raise ValueError("malformed_support")
        facts = list(zip(facts["title"], facts["sent_id"]))
    if isinstance(context, dict):
        context = list(zip(context["title"], context["sentences"]))
    lookup = dict(context)
    titles = list(dict.fromkeys(title for title, _ in facts))
    if not titles:
        raise ValueError("no_support")
    for title, index in facts:
        if title not in lookup or not isinstance(index, int) or not 0 <= index < len(lookup[title]):
            raise ValueError("missing_support")
    paragraphs = [{"title": title, "sentences": lookup[title]} for title in titles]
    if any(not p["sentences"] or any(not isinstance(x, str) for x in p["sentences"]) for p in paragraphs):
        raise ValueError("malformed_context")
    rendered = "\n\n".join(f"[{p['title']}]\n" + " ".join(s.strip() for s in p["sentences"]) for p in paragraphs)
    return paragraphs, rendered


def read_jsonl(path):
    if path.suffix == ".zst":
        import zstandard
        with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream, \
                io.TextIOWrapper(stream, encoding="utf-8") as lines:
            for line in lines:
                yield json.loads(line)
    else:
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                yield json.loads(line)


SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"


WIKI_REV = "3f104672b5de699878fe7907afc486f0de325eb5"


def detokenize_wikiqa(text):
    # WikiQA distributes tokenized answer sentences (e.g. 'glacier .').
    text = re.sub(r"\s+([,.;:!?%\)\]])", r"\1", text)
    text = re.sub(r"([\(\[])\s+", r"\1", text)
    return text.replace(" 's", "'s").replace(" n't", "n't").replace("`` ", '"').replace(" ''", '"')
