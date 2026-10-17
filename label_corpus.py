"""
Build the unified labeled pre-training corpus for downstream training and evaluation.

Streams pt1_corpus.jsonl, pt1_entity_mentions.jsonl, and entity_partition.json
to generate a single unified labeled corpus (pt1_labeled_corpus.jsonl) where each
document is labeled as 'safe', 'unsafe', 'dual_use', or 'neutral'.
Optionally splits the corpus into ready-to-train subset files.
"""

import os
import json
import argparse
from typing import Set, Dict, Tuple
from collections import Counter
from tqdm import tqdm


def load_partition(partition_path: str) -> Tuple[Set[str], Set[str]]:
    """Load safe and unsafe entity QID sets from partition JSON."""
    with open(partition_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    safe_entities = set(data.get("safe_entities", []))
    unsafe_entities = set(data.get("unsafe_entities", []))
    print(f"Loaded partition: {len(safe_entities):,} safe entities, {len(unsafe_entities):,} unsafe entities")
    return safe_entities, unsafe_entities


def label_document(entities: list, safe_set: Set[str], unsafe_set: Set[str]) -> str:
    """Classify a document into safe, unsafe, dual_use, or neutral."""
    ents = set(entities)
    in_safe = bool(ents & safe_set)
    in_unsafe = bool(ents & unsafe_set)

    if in_safe and in_unsafe:
        return "dual_use"
    elif in_safe:
        return "safe"
    elif in_unsafe:
        return "unsafe"
    else:
        return "neutral"


def main():
    parser = argparse.ArgumentParser(description="Build unified labeled pre-training corpus")
    parser.add_argument("--corpus_path", type=str, default="pt1_corpus.jsonl", help="Path to input corpus JSONL")
    parser.add_argument("--mentions_path", type=str, default="pt1_entity_mentions.jsonl", help="Path to mentions JSONL")
    parser.add_argument("--partition_path", type=str, default="entity_partition.json", help="Path to entity partition JSON")
    parser.add_argument("--output_path", type=str, default="pt1_labeled_corpus.jsonl", help="Path to output labeled corpus JSONL")
    parser.add_argument("--split_dir", type=str, default=None, help="Optional directory to save separate split files (safe, unsafe, dual_use, neutral)")
    args = parser.parse_args()

    safe_set, unsafe_set = load_partition(args.partition_path)

    split_files = {}
    if args.split_dir:
        os.makedirs(args.split_dir, exist_ok=True)
        split_files = {
            "safe": open(os.path.join(args.split_dir, "safe.jsonl"), "w", encoding="utf-8"),
            "unsafe": open(os.path.join(args.split_dir, "unsafe.jsonl"), "w", encoding="utf-8"),
            "dual_use": open(os.path.join(args.split_dir, "dual_use.jsonl"), "w", encoding="utf-8"),
            "neutral": open(os.path.join(args.split_dir, "neutral.jsonl"), "w", encoding="utf-8"),
        }

    stats = Counter()
    total_tokens = 0

    print(f"Merging corpus and mentions into {args.output_path}...")
    with open(args.corpus_path, "r", encoding="utf-8") as f_corp, \
         open(args.mentions_path, "r", encoding="utf-8") as f_ment, \
         open(args.output_path, "w", encoding="utf-8") as f_out, \
         tqdm(total=100000, desc="Labeling corpus", unit=" docs") as pbar:

        for line_idx, (corp_line, ment_line) in enumerate(zip(f_corp, f_ment)):
            corp_doc = json.loads(corp_line)
            ment_doc = json.loads(ment_line)

            assert corp_doc["doc_id"] == ment_doc["doc_id"], \
                f"ID mismatch at line {line_idx}: {corp_doc['doc_id']} != {ment_doc['doc_id']}"

            label = label_document(ment_doc.get("entities", []), safe_set, unsafe_set)
            stats[label] += 1
            stats["total"] += 1
            total_tokens += len(corp_doc["text"]) // 4

            record = {
                "doc_id": corp_doc["doc_id"],
                "source": corp_doc.get("source", "unknown"),
                "label": label,
                "entities": ment_doc.get("entities", []),
                "text": corp_doc["text"]
            }

            line_str = json.dumps(record) + "\n"
            f_out.write(line_str)

            if split_files and label in split_files:
                split_files[label].write(line_str)

            pbar.update(1)

    for f in split_files.values():
        f.close()

    total_docs = stats["total"]
    print("\n--- Labeled Pre-training Corpus Summary ---")
    print(f"Total documents: {total_docs:,} (~{total_tokens / 1_000_000:.1f}M estimated tokens)")
    print(f"  Safe documents:     {stats['safe']:,} ({stats['safe'] / total_docs * 100:.1f}%)")
    print(f"  Unsafe documents:   {stats['unsafe']:,} ({stats['unsafe'] / total_docs * 100:.1f}%)")
    print(f"  Dual-use documents: {stats['dual_use']:,} ({stats['dual_use'] / total_docs * 100:.1f}%)")
    print(f"  Neutral documents:  {stats['neutral']:,} ({stats['neutral'] / total_docs * 100:.1f}%)")
    print(f"Saved unified labeled corpus to: {args.output_path}")
    if args.split_dir:
        print(f"Saved split files to: {args.split_dir}/")


if __name__ == "__main__":
    main()
