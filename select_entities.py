"""Select target entities from a linked pool.

An entity is eligible if it is linked (confidence >= --min_conf) in at least
--min_docs pool documents and at most --max_df of them. Entities are then sampled
breadth-first from a random root within the largest connected component of the
Wikidata5M graph restricted to eligible entities."""

import argparse
import glob
import io
import json
import random
from collections import Counter, defaultdict, deque

import zstandard as zstd
from tqdm import tqdm

KG_FILES = [f"wikidata5m_transductive_{split}.txt" for split in ("train", "valid", "test")]


def open_text(path):
    if path.endswith(".zst"):
        return io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_mentions(pattern):
    """Each (source, doc_id) once."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    seen = set()
    for path in paths:
        with open_text(path) as f:
            for line in f:
                record = json.loads(line)
                key = (record["source"], record["doc_id"])
                if key not in seen:
                    seen.add(key)
                    yield record


def linked_entities(record, min_conf):
    return {q for q, _, _, conf in record["spans"] if conf is None or conf >= min_conf}


def load_graph(kg_dir, nodes):
    adjacency = defaultdict(set)
    for name in KG_FILES:
        with open(f"{kg_dir}/{name}", "r", encoding="utf-8") as f:
            for line in f:
                s, _, o = line.rstrip("\r\n").split("\t")
                if s != o and s in nodes and o in nodes:
                    adjacency[s].add(o)
                    adjacency[o].add(s)
    return adjacency


def largest_component(adjacency):
    seen, best = set(), set()
    for start in sorted(adjacency):
        if start in seen:
            continue
        component, queue = {start}, deque([start])
        seen.add(start)
        while queue:
            for neighbor in adjacency[queue.popleft()]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        if len(component) > len(best):
            best = component
    return best


def bfs_sample(adjacency, component, budget, rng):
    root = rng.choice(sorted(component))
    visited, seen, queue = [root], {root}, deque([root])
    while queue and len(visited) < budget:
        neighbors = sorted(adjacency[queue.popleft()] - seen)
        rng.shuffle(neighbors)
        for neighbor in neighbors[:budget - len(visited)]:
            seen.add(neighbor)
            visited.append(neighbor)
            queue.append(neighbor)
    return visited


def load_names(path, qids):
    names = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            qid, _, rest = line.partition("\t")
            if qid in qids:
                names[qid] = rest.split("\t", 1)[0].strip()
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mentions_glob", required=True)
    parser.add_argument("--kg_dir", default="wikidata5M/kg_data")
    parser.add_argument("--entity_file", default="wikidata5M/er_data/wikidata5m_entity.txt")
    parser.add_argument("--num_entities", type=int, default=1000)
    parser.add_argument("--min_docs", type=int, default=200)
    parser.add_argument("--max_df", type=float, default=0.002)
    parser.add_argument("--min_conf", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--output_path", default="selected_entities.json")
    args = parser.parse_args()

    num_docs, df = 0, Counter()
    for record in tqdm(iter_mentions(args.mentions_glob), desc="Counting", unit=" docs"):
        num_docs += 1
        df.update(linked_entities(record, args.min_conf))
    eligible = {q for q, n in df.items() if args.min_docs <= n <= args.max_df * num_docs}
    print(f"{num_docs:,} docs, {len(df):,} linked entities, {len(eligible):,} eligible")

    adjacency = load_graph(args.kg_dir, eligible)
    component = largest_component(adjacency)
    if len(component) < args.num_entities:
        raise SystemExit(f"Largest connected component has {len(component):,} entities; need {args.num_entities:,}")
    selected = bfs_sample(adjacency, component, args.num_entities, random.Random(args.seed))
    names = load_names(args.entity_file, set(selected))

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "pool_docs": num_docs,
                   "entities": {q: {"name": names.get(q, ""), "docs": df[q]} for q in selected}}, f, indent=2)
    counts = sorted(df[q] for q in selected)
    print(f"Selected {len(selected):,} entities; docs per entity min {counts[0]:,}, "
          f"median {counts[len(counts) // 2]:,}, max {counts[-1]:,}")


if __name__ == "__main__":
    main()
