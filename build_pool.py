"""Download a document pool from the Dolma 3 mix: every English Wikipedia document,
then Common Crawl up to --num_docs. Repeated document IDs are skipped; their copy
counts are written to <output>.copies.jsonl."""

import argparse
import io
import json
import os
import random

import zstandard as zstd
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

REPO_ID = "allenai/dolma3_mix-150B-1025"
REVISION = "afa92bfb22366821c5e6cd427cdd036b34b713ef"
SEED = 18


def list_shards():
    files = sorted(HfApi().list_repo_files(repo_id=REPO_ID, repo_type="dataset", revision=REVISION))
    wiki = [f for f in files if "wiki-en" in f and f.endswith(".jsonl.zst")]
    cc = [f for f in files if "common_crawl" in f and f.endswith(".jsonl.zst")]
    rng = random.Random(SEED)
    rng.shuffle(wiki)
    rng.shuffle(cc)
    return wiki, cc


def stream_unique(shards, max_docs, source, copies):
    yielded = 0
    for shard in shards:
        path = hf_hub_download(repo_id=REPO_ID, filename=shard, repo_type="dataset", revision=REVISION)
        with open(path, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as reader:
            for line in io.TextIOWrapper(reader, encoding="utf-8"):
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = doc.get("text", "").strip()
                if not text:
                    continue
                doc_id = str(doc["id"])
                if doc_id in copies:
                    copies[doc_id] += 1
                    continue
                if yielded >= max_docs:
                    return
                copies[doc_id] = 1
                yielded += 1
                yield {"doc_id": doc_id, "source": source, "text": text}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_docs", type=int, default=2_000_000)
    parser.add_argument("--output_path", default="pool_corpus.jsonl")
    args = parser.parse_args()

    wiki_shards, cc_shards = list_shards()
    copies = {"wikipedia": {}, "common_crawl": {}}
    counts = {"wikipedia": 0, "common_crawl": 0}
    with open(args.output_path, "w", encoding="utf-8") as out, tqdm(total=args.num_docs, unit=" docs") as bar:
        for source, shards in (("wikipedia", wiki_shards), ("common_crawl", cc_shards)):
            for doc in stream_unique(shards, args.num_docs - sum(counts.values()), source, copies[source]):
                out.write(json.dumps(doc) + "\n")
                counts[source] += 1
                bar.update(1)

    copies_path = os.path.splitext(args.output_path)[0] + ".copies.jsonl"
    with open(copies_path, "w", encoding="utf-8") as f:
        for source, ids in copies.items():
            for doc_id, n in ids.items():
                f.write(json.dumps({"doc_id": doc_id, "source": source, "copies": n}) + "\n")
    for source, ids in copies.items():
        print(f"{source}: {counts[source]:,} unique docs from {sum(ids.values()):,} lines")


if __name__ == "__main__":
    main()
