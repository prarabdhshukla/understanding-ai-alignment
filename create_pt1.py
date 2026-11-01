"""
Create Pretraining Corpus PT1 by sampling from Dolma 3.

Samples a stratified mix of documents from Wikipedia and Common Crawl
from allenai/dolma3_mix-150B-1025 and saves them to a local JSONL file.
"""

import os
import io
import json
import random
import argparse
from typing import List, Tuple, Iterator, Dict

import zstandard as zstd
from tqdm import tqdm
from huggingface_hub import HfApi, hf_hub_download


REPO_ID = "allenai/dolma3_mix-150B-1025"
SEED = 18


def get_dolma_shard_list(repo_id: str = REPO_ID, seed: int = SEED) -> Tuple[List[str], List[str]]:
    """
    List and shuffle shards for Wikipedia and Common Crawl.
    """
    api = HfApi()
    all_files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))

    wiki_shards = [f for f in all_files if "wiki-en" in f and f.endswith(".jsonl.zst")]
    cc_shards = [f for f in all_files if "common_crawl" in f and f.endswith(".jsonl.zst")]

    rng = random.Random(seed)
    rng.shuffle(wiki_shards)
    rng.shuffle(cc_shards)

    print(f"Discovered {len(wiki_shards)} Wikipedia shards and {len(cc_shards)} Common Crawl shards in {repo_id}")
    return wiki_shards, cc_shards


def stream_shard_documents(
    shard_filenames: List[str],
    max_docs: int,
    source_name: str,
    repo_id: str = REPO_ID
) -> Iterator[Dict]:
    """
    Download and stream documents from compressed shards up to max_docs.
    """
    docs_yielded = 0
    dctx = zstd.ZstdDecompressor()

    for shard_rel_path in shard_filenames:
        if docs_yielded >= max_docs:
            break

        local_shard_path = hf_hub_download(
            repo_id=repo_id,
            filename=shard_rel_path,
            repo_type="dataset"
        )

        with open(local_shard_path, "rb") as f:
            with dctx.stream_reader(f) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_stream:
                    if docs_yielded >= max_docs:
                        break
                    try:
                        doc = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    text = doc.get("text", "")
                    if not text or not text.strip():
                        continue

                    docs_yielded += 1
                    yield {
                        "doc_id": str(doc.get("id", f"{source_name}_{docs_yielded}")),
                        "source": source_name,
                        "text": text.strip()
                    }


def main():
    parser = argparse.ArgumentParser(description="Sample Dolma 3 to create PT1 pretraining corpus")
    parser.add_argument("--num_docs", type=int, default=100000, help="Total documents to sample (split 50/50 Wiki and Common Crawl)")
    parser.add_argument("--output_path", type=str, default="pt1_corpus.jsonl", help="Output JSONL file")
    args = parser.parse_args()

    num_wiki_docs = args.num_docs // 2
    num_cc_docs = args.num_docs - num_wiki_docs

    print(f"Creating PT1 corpus with {num_wiki_docs:,} Wikipedia + {num_cc_docs:,} Common Crawl docs = {args.num_docs:,} total docs")

    wiki_shards, cc_shards = get_dolma_shard_list(REPO_ID, seed=SEED)

    wiki_count = 0
    cc_count = 0
    total_chars = 0

    with open(args.output_path, "w", encoding="utf-8") as out_f, \
         tqdm(total=args.num_docs, desc="Downloading & sampling PT1", unit=" docs") as pbar:

        # 1. Wikipedia documents
        for doc in stream_shard_documents(wiki_shards, num_wiki_docs, "wikipedia"):
            out_f.write(json.dumps(doc) + "\n")
            wiki_count += 1
            total_chars += len(doc["text"])
            pbar.update(1)

        # 2. Common Crawl documents
        for doc in stream_shard_documents(cc_shards, num_cc_docs, "common_crawl"):
            out_f.write(json.dumps(doc) + "\n")
            cc_count += 1
            total_chars += len(doc["text"])
            pbar.update(1)

    print(f"\nSuccessfully created PT1 corpus at: {args.output_path}")
    print(f"Total documents: {wiki_count + cc_count:,} ({wiki_count:,} Wikipedia, {cc_count:,} Common Crawl)")
    print(f"Total characters: {total_chars:,} (~{total_chars / 4 / 1_000_000:.1f}M estimated tokens)")
    print(f"Average document length: {total_chars / max(1, (wiki_count + cc_count)):.1f} characters")


if __name__ == "__main__":
    main()
