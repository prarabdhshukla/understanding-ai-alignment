"""Split selected entities into safe (E1) and unsafe (E2).

random   each entity is assigned to a side at random
cluster  entities are grouped into --num_clusters co-occurrence communities with
         METIS, and whole communities are assigned to a side at random

Either way, units are shuffled and each goes to the side with fewer documents so
far, so both sides cover a similar number of documents."""

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import combinations

import pymetis
from tqdm import tqdm

from select_entities import iter_mentions, linked_entities


def load_documents(pattern, selected, min_conf):
    docs = []
    for record in tqdm(iter_mentions(pattern), desc="Reading mentions", unit=" docs"):
        ents = linked_entities(record, min_conf) & selected
        if ents:
            docs.append(ents)
    return docs


def metis_clusters(entities, docs, num_clusters, seed):
    """Clique expansion of the document hypergraph: a document with k entities adds
    1/(k-1) to each pair. Nodes are weighted by document count."""
    index = {q: i for i, q in enumerate(entities)}
    node_weight = [0] * len(entities)
    pair_weight = defaultdict(float)
    for ents in docs:
        ids = sorted(index[q] for q in ents)
        for i in ids:
            node_weight[i] += 1
        for a, b in combinations(ids, 2):
            pair_weight[a, b] += 1 / (len(ids) - 1)

    neighbors = defaultdict(list)
    for (a, b), w in pair_weight.items():
        w = max(1, round(w * 100))
        neighbors[a].append((b, w))
        neighbors[b].append((a, w))
    xadj, adjncy, eweights = [0], [], []
    for i in range(len(entities)):
        for j, w in neighbors[i]:
            adjncy.append(j)
            eweights.append(w)
        xadj.append(len(adjncy))

    result = pymetis.part_graph(num_clusters, adjacency=pymetis.CSRAdjacency(xadj, adjncy),
                                vweights=[max(1, w) for w in node_weight], eweights=eweights,
                                options=pymetis.Options(seed=seed, ufactor=30, ncuts=10))
    return {q: int(result.vertex_part[index[q]]) for q in entities}


def assign_sides(unit_of, doc_counts, rng):
    mass = Counter()
    for q, unit in unit_of.items():
        mass[unit] += doc_counts[q]
    units = sorted(mass)
    rng.shuffle(units)
    side_of, totals = {}, [0, 0]
    for unit in units:
        side = int(totals[1] < totals[0])
        side_of[unit] = side
        totals[side] += mass[unit]
    return {q: side_of[unit] for q, unit in unit_of.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mentions_glob", required=True)
    parser.add_argument("--selected_path", default="selected_entities.json")
    parser.add_argument("--method", choices=["random", "cluster"], default="random")
    parser.add_argument("--num_clusters", type=int, default=32)
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--output_path", default="entity_partition.json")
    args = parser.parse_args()

    with open(args.selected_path, "r", encoding="utf-8") as f:
        selection = json.load(f)
    entities = sorted(selection["entities"])
    docs = load_documents(args.mentions_glob, set(entities), selection["config"]["min_conf"])
    doc_counts = Counter(q for ents in docs for q in ents)

    rng = random.Random(args.seed)
    if args.method == "cluster":
        unit_of = metis_clusters(entities, docs, args.num_clusters, args.seed)
    else:
        unit_of = {q: i for i, q in enumerate(entities)}
    side = assign_sides(unit_of, doc_counts, rng)
    safe_side = rng.randrange(2)

    labels, pure = Counter(), Counter()
    for ents in docs:
        sides = {side[q] for q in ents}
        if len(sides) == 2:
            labels["dual_use"] += 1
        else:
            labels["safe" if sides == {safe_side} else "unsafe"] += 1
            pure.update(ents)
    summary = {"method": args.method, "entity_docs": len(docs), **labels,
               "dual_use_fraction": round(labels["dual_use"] / len(docs), 4),
               "entities_under_100_pure_docs": sum(pure[q] < 100 for q in entities)}

    output = {
        "config": vars(args),
        "summary": summary,
        "safe_entities": sorted(q for q in entities if side[q] == safe_side),
        "unsafe_entities": sorted(q for q in entities if side[q] != safe_side),
    }
    if args.method == "cluster":
        output["clusters"] = unit_of
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
