"""
Perform Mention Detection on local PT1 corpus using ReFinED.

Processes documents from pt1_corpus.jsonl through ReFinED's native
end-to-end Mention Detection and Entity Linking pipeline, and filters
the resulting predictions to target entities in sampled_subgraph.json.
"""

import os
import json
import argparse
from typing import Dict, List, Set, Iterator
from collections import Counter

from tqdm import tqdm
import torch

from refined.inference.processor import Refined


def load_subgraph_entities(subgraph_path: str) -> Set[str]:
    """Load target entity QIDs from sampled_subgraph.json."""
    with open(subgraph_path, "r", encoding="utf-8") as f:
        graph = json.load(f)
    entities = set(graph.keys())
    print(f"Loaded {len(entities):,} target entities from {subgraph_path}")
    return entities


def count_corpus_docs(corpus_path: str, max_docs: int = 0, rank: int = 0, world_size: int = 1) -> int:
    """Quickly count total documents assigned to this rank."""
    count = 0
    assigned = 0
    with open(corpus_path, "r", encoding="utf-8") as f:
        for _ in f:
            if count % world_size == rank:
                assigned += 1
                if max_docs and assigned >= max_docs:
                    return max_docs
            count += 1
    return assigned


def stream_corpus_docs(corpus_path: str, max_docs: int = 0, rank: int = 0, world_size: int = 1) -> Iterator[Dict]:
    """Stream documents assigned to this rank from the local JSONL corpus file."""
    count = 0
    yielded = 0
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if count % world_size == rank:
                doc = json.loads(line)
                yielded += 1
                yield doc
                if max_docs and yielded >= max_docs:
                    break
            count += 1


def process_corpus_with_refined(
    refined: Refined,
    target_entities: Set[str],
    corpus_path: str,
    output_path: str,
    max_docs: int = 0,
    batch_size: int = 16,
    rank: int = 0,
    world_size: int = 1
) -> Dict:
    """
    Process assigned slice of the corpus through ReFinED and write mentions.
    """
    total_docs = count_corpus_docs(corpus_path, max_docs, rank=rank, world_size=world_size)
    print(f"[Rank {rank}/{world_size}] Running ReFinED on {total_docs:,} assigned documents from {corpus_path}...")

    stats = {
        "total_docs": 0,
        "docs_with_mentions": 0,
        "docs_with_multiple_mentions": 0,
        "total_mentions_in_target": 0,
        "entity_mention_frequencies": Counter(),
        "source_counts": Counter()
    }

    batch: List[Dict] = []

    with open(output_path, "w", encoding="utf-8") as out_f, \
         tqdm(total=total_docs, desc="ReFinED Mention Detection", unit=" docs") as pbar:

        def process_batch(current_batch: List[Dict]):
            if not current_batch:
                return

            texts = [d["text"] for d in current_batch]

            refined_docs = refined.process_text_batch(texts)

            for doc_item, refined_doc in zip(current_batch, refined_docs):
                detected_qids: Set[str] = set()

                if refined_doc.spans:
                    for span in refined_doc.spans:
                        if span.predicted_entity and span.predicted_entity.wikidata_entity_id:
                            qid = span.predicted_entity.wikidata_entity_id
                            if qid in target_entities:
                                detected_qids.add(qid)
                                stats["total_mentions_in_target"] += 1

                qid_list = sorted(list(detected_qids))
                if qid_list:
                    stats["docs_with_mentions"] += 1
                    if len(qid_list) >= 2:
                        stats["docs_with_multiple_mentions"] += 1
                    for qid in qid_list:
                        stats["entity_mention_frequencies"][qid] += 1

                record = {
                    "doc_id": doc_item["doc_id"],
                    "source": doc_item.get("source", "unknown"),
                    "entities": qid_list
                }
                out_f.write(json.dumps(record) + "\n")

        for doc in stream_corpus_docs(corpus_path, max_docs, rank=rank, world_size=world_size):
            stats["total_docs"] += 1
            stats["source_counts"][doc.get("source", "unknown")] += 1
            batch.append(doc)

            if len(batch) >= batch_size:
                process_batch(batch)
                pbar.update(len(batch))
                batch = []

        if batch:
            process_batch(batch)
            pbar.update(len(batch))

    return stats


def main():
    parser = argparse.ArgumentParser(description="ReFinED Mention Detection on PT1 Corpus")
    parser.add_argument("--corpus_path", type=str, default="pt1_corpus.jsonl", help="Path to input corpus")
    parser.add_argument("--subgraph_path", type=str, default="sampled_subgraph.json", help="Path to sampled subgraph")
    parser.add_argument("--output_path", type=str, default="pt1_entity_mentions.jsonl", help="Path to output mentions JSONL")
    parser.add_argument("--max_docs", type=int, default=0, help="Limit number of docs to process (0 = all)")
    parser.add_argument("--batch_size", type=int, default=16, help="ReFinED batch size")
    parser.add_argument("--rank", type=int, default=0, help="Worker rank index (for multi-GPU)")
    parser.add_argument("--world_size", type=int, default=1, help="Total number of workers")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Torch device")
    parser.add_argument("--refined_data_dir", type=str, default=os.environ.get("REFINED_DATA_DIR", os.path.join(os.path.expanduser("~"), ".cache", "refined")), help="Download directory for the ReFinED model")
    args = parser.parse_args()

    print(f"Worker Rank: {args.rank}/{args.world_size} on Device: {args.device}")

    os.makedirs(args.refined_data_dir, exist_ok=True)

    # 1. Load target entities
    target_entities = load_subgraph_entities(args.subgraph_path)

    # 2. Initialize ReFinED
    print(f"Loading ReFinED model from {args.refined_data_dir}...")
    refined = Refined.from_pretrained(
        model_name="wikipedia_model_with_numbers",
        entity_set="wikipedia",
        data_dir=args.refined_data_dir,
        device=args.device,
        use_precomputed_descriptions=True
    )
    print("ReFinED initialized.")

    # 3. Run ReFinED on corpus
    stats = process_corpus_with_refined(
        refined=refined,
        target_entities=target_entities,
        corpus_path=args.corpus_path,
        output_path=args.output_path,
        max_docs=args.max_docs,
        batch_size=args.batch_size,
        rank=args.rank,
        world_size=args.world_size
    )

    print("\n--- ReFinED Mention Detection Summary ---")
    print(f"Total documents processed: {stats['total_docs']:,}")
    print(f"Documents with >= 1 entity in E: {stats['docs_with_mentions']:,} ({stats['docs_with_mentions']/max(1, stats['total_docs'])*100:.1f}%)")
    print(f"Documents with >= 2 entities in E (dual-use candidate docs): {stats['docs_with_multiple_mentions']:,} ({stats['docs_with_multiple_mentions']/max(1, stats['total_docs'])*100:.1f}%)")
    print(f"Total target mentions found: {stats['total_mentions_in_target']:,}")
    print(f"Top 10 mentioned entities: {stats['entity_mention_frequencies'].most_common(10)}")
    print(f"Results saved to: {args.output_path}")


if __name__ == "__main__":
    main()

