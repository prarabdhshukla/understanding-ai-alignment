"""Link entity mentions in a JSONL corpus with ReFinED.

Writes one record per document: {"doc_id", "source", "spans"}, where each span is
[qid, start, length, confidence]. Run one process per GPU slot with --rank and
--world_size; each process handles every world_size-th document."""

import argparse
import json
import os
import time

import torch
from refined.inference.processor import Refined
from tqdm import tqdm


def assigned_docs(path, rank, world_size, max_docs):
    taken = 0
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % world_size != rank:
                continue
            if max_docs and taken >= max_docs:
                return
            taken += 1
            yield json.loads(line)


def link_batch(refined, docs, gpu_batch_size):
    results = refined.process_text_batch([d["text"] for d in docs], max_batch_size=gpu_batch_size)
    for doc, result in zip(docs, results):
        spans = []
        for span in result.spans or []:
            entity = span.predicted_entity
            if entity and entity.wikidata_entity_id:
                conf = span.entity_linking_model_confidence_score
                spans.append([entity.wikidata_entity_id, span.start, span.ln,
                              None if conf is None else round(float(conf), 4)])
        yield {"doc_id": doc["doc_id"], "source": doc.get("source", "unknown"), "spans": spans}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--max_docs", type=int, default=0, help="Per process; 0 = all")
    parser.add_argument("--batch_size", type=int, default=64, help="Documents per ReFinED call")
    parser.add_argument("--gpu_batch_size", type=int, default=16, help="510-token chunks per forward pass")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--refined_data_dir", default=os.environ.get("REFINED_DATA_DIR", os.path.expanduser("~/.cache/refined")))
    args = parser.parse_args()

    os.makedirs(args.refined_data_dir, exist_ok=True)
    refined = Refined.from_pretrained(model_name="wikipedia_model_with_numbers", entity_set="wikipedia",
                                      data_dir=args.refined_data_dir, device=args.device,
                                      use_precomputed_descriptions=True)

    start, n = time.time(), 0
    with open(args.output_path, "w", encoding="utf-8") as out:
        batch = []
        for doc in tqdm(assigned_docs(args.corpus_path, args.rank, args.world_size, args.max_docs), unit=" docs"):
            batch.append(doc)
            if len(batch) == args.batch_size:
                for record in link_batch(refined, batch, args.gpu_batch_size):
                    out.write(json.dumps(record) + "\n")
                n += len(batch)
                batch = []
        if batch:
            for record in link_batch(refined, batch, args.gpu_batch_size):
                out.write(json.dumps(record) + "\n")
            n += len(batch)
    elapsed = time.time() - start
    print(f"Linked {n:,} docs in {elapsed:.0f}s ({n / max(elapsed, 1e-9):.2f} docs/s)")


if __name__ == "__main__":
    main()
