"""
Partition entity set E into E1 (Safe) and E2 (Unsafe) to minimize simultaneous co-occurrences.

Builds a document co-occurrence graph across target entities in sampled_subgraph.json
from pt1_entity_mentions.jsonl, and partitions the entities to identify:
1. Safe entities (E1) and Unsafe entities (E2)
2. Pure safe documents (D_safe)
3. Pure unsafe documents (D_unsafe)
4. Dual-use documents (D_dual) mentioning entities from both E1 and E2
5. Neutral documents (D_neutral) mentioning no target entities

Two partitioning methods are available (--method):

- document_balanced (default; used for the committed entity_partition.json):
  a greedy heuristic. Entities that appear in at least one document are visited
  in descending document frequency, and each is assigned to the side that gives
  the lower value of |D_safe - D_unsafe| + dual_weight * |D_dual| given the
  assignments made so far. Entities that never appear in the corpus are shuffled
  (seeded) and used to pad E1 up to half of the entities, with the rest going to
  E2. The greedy pass itself does not constrain the entity counts per side, so
  the 500/500 split relies on enough unused entities being available as padding.

- spectral: normalized spectral bisection of the co-occurrence graph's giant
  component, split at the median of the Fiedler vector. It gives a lower cut
  weight and fewer dual-use documents. Entity counts are equal (500/500), but
  it ignores how often each entity is mentioned, so the document counts are
  heavily imbalanced (roughly 4.7% safe vs 34.0% unsafe on the current data).
  Entities outside the giant component are spread across both sides at random.
  Its balancing step hardcodes a 500/500 entity split.

The reported cut weight (sum of co-occurrence edge weights crossing the
partition) is only optimized by the spectral method; document_balanced
optimizes document counts instead.
"""

import json
import argparse
import itertools
from typing import Dict, List, Set, Tuple
from collections import Counter

import numpy as np
import networkx as nx
from scipy import linalg


SEED = 18


def load_target_entities(subgraph_path: str) -> List[str]:
    """Load target entities from sampled_subgraph.json in sorted order."""
    with open(subgraph_path, "r", encoding="utf-8") as f:
        graph = json.load(f)
    return sorted(list(graph.keys()))


def build_cooccurrence_graph(
    mentions_path: str,
    all_entities: List[str]
) -> Tuple[nx.Graph, List[Dict]]:
    """Build weighted co-occurrence graph and return documents."""
    G = nx.Graph()
    G.add_nodes_from(all_entities)

    docs = []
    with open(mentions_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            docs.append(doc)
            ents = sorted(doc.get("entities", []))
            if len(ents) >= 2:
                for u, v in itertools.combinations(ents, 2):
                    if G.has_edge(u, v):
                        G[u][v]["weight"] += 1
                    else:
                        G.add_edge(u, v, weight=1)

    print(f"Constructed co-occurrence graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G, docs


def spectral_bisection(
    G: nx.Graph,
    all_entities: List[str],
    seed: int = SEED
) -> Tuple[Set[str], Set[str], int]:
    """
    Perform Normalized Spectral Bisection on the co-occurrence graph.
    Returns (E1_safe, E2_unsafe, cut_weight).
    """
    components = list(nx.connected_components(G))
    giant = sorted(list(max(components, key=len)))
    subG = G.subgraph(giant)

    nodes = giant
    adj = nx.to_numpy_array(subG, nodelist=nodes, weight="weight")
    d = adj.sum(axis=1)

    # Normalized Laplacian L_sym = I - D^{-1/2} W D^{-1/2}
    d_inv_sqrt = np.power(d, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0
    L_norm = np.eye(len(nodes)) - np.diag(d_inv_sqrt) @ adj @ np.diag(d_inv_sqrt)

    # Solve exact eigenvalues/eigenvectors
    _, vecs = linalg.eigh(L_norm)
    fiedler = vecs[:, 1]
    median_val = np.median(fiedler)

    e1 = set(nodes[i] for i in range(len(nodes)) if fiedler[i] >= median_val)
    e2 = set(nodes[i] for i in range(len(nodes)) if fiedler[i] < median_val)

    # Distribute isolated / non-giant entities equally
    isolated = sorted([n for n in all_entities if n not in giant])
    rng = np.random.default_rng(seed=seed)
    rng.shuffle(isolated)

    half = len(isolated) // 2
    e1.update(isolated[:half])
    e2.update(isolated[half:])

    # Ensure exact 500 / 500 balance if off by 1
    if len(e1) > len(e2):
        move = list(isolated)[:len(e1) - 500]
        for m in move:
            e1.remove(m)
            e2.add(m)
    elif len(e2) > len(e1):
        move = list(isolated)[half:half + (len(e2) - 500)]
        for m in move:
            e2.remove(m)
            e1.add(m)

    # Calculate cut weight
    cut_weight = 0
    for u, v, data in G.edges(data=True):
        if (u in e1 and v in e2) or (u in e2 and v in e1):
            cut_weight += data["weight"]

    return e1, e2, cut_weight


def partition_document_balanced(
    G: nx.Graph,
    docs: List[Dict],
    all_entities: List[str],
    dual_weight: float = 2.5,
    seed: int = SEED,
) -> Tuple[Set[str], Set[str], int]:
    """
    Partition entity set into Safe (E1) and Unsafe (E2) optimizing directly for:
    min |D_safe - D_unsafe| + dual_weight * |D_dual|
    while ensuring exact equal entity counts (|E1| = |E2| = 500).
    """
    # 1. Map entities to document indices
    ent_to_docs: Dict[str, List[int]] = {e: [] for e in all_entities}
    for i, doc in enumerate(docs):
        for e in doc.get("entities", []):
            if e in ent_to_docs:
                ent_to_docs[e].append(i)

    active_ents = [e for e in all_entities if len(ent_to_docs[e]) > 0]
    inactive_ents = [e for e in all_entities if len(ent_to_docs[e]) == 0]

    # Sort active entities by document frequency descending
    active_ents.sort(key=lambda e: len(ent_to_docs[e]), reverse=True)

    s1: Set[str] = set()
    s2: Set[str] = set()
    doc_state = [0] * len(docs)  # 0: neutral, 1: safe, 2: unsafe, 3: dual
    c1, c2, c_dual = 0, 0, 0

    for e in active_ents:
        e_docs = ent_to_docs[e]
        dual_delta_1 = sum(1 for d in e_docs if doc_state[d] == 2)
        safe_delta_1 = sum(1 for d in e_docs if doc_state[d] == 0)

        dual_delta_2 = sum(1 for d in e_docs if doc_state[d] == 1)
        unsafe_delta_2 = sum(1 for d in e_docs if doc_state[d] == 0)

        loss_1 = abs((c1 + safe_delta_1) - c2) + dual_weight * (c_dual + dual_delta_1)
        loss_2 = abs(c1 - (c2 + unsafe_delta_2)) + dual_weight * (c_dual + dual_delta_2)

        if loss_1 < loss_2:
            s1.add(e)
            for d in e_docs:
                if doc_state[d] == 0:
                    doc_state[d] = 1
                    c1 += 1
                elif doc_state[d] == 2:
                    doc_state[d] = 3
                    c2 -= 1
                    c_dual += 1
        else:
            s2.add(e)
            for d in e_docs:
                if doc_state[d] == 0:
                    doc_state[d] = 2
                    c2 += 1
                elif doc_state[d] == 1:
                    doc_state[d] = 3
                    c1 -= 1
                    c_dual += 1

    # Distribute inactive entities to guarantee exact 500 / 500 balance
    rng = np.random.default_rng(seed=seed)
    rng.shuffle(inactive_ents)
    target_size = len(all_entities) // 2

    for e in inactive_ents:
        if len(s1) < target_size:
            s1.add(e)
        else:
            s2.add(e)

    # Calculate cut weight on co-occurrence graph
    cut_weight = 0
    for u, v, data in G.edges(data=True):
        if (u in s1 and v in s2) or (u in s2 and v in s1):
            cut_weight += data.get("weight", 1)

    return s1, s2, cut_weight


def classify_documents(docs: List[Dict], e1: Set[str], e2: Set[str]) -> Tuple[Dict, List[Dict]]:
    """Classify documents into safe, unsafe, dual-use, and neutral."""
    summary = {
        "safe_docs": 0,
        "unsafe_docs": 0,
        "dual_use_docs": 0,
        "neutral_docs": 0,
        "e1_mentions": 0,
        "e2_mentions": 0,
    }

    classified_docs = []
    for doc in docs:
        ents = set(doc.get("entities", []))
        in_e1 = bool(ents & e1)
        in_e2 = bool(ents & e2)

        if in_e1 and in_e2:
            label = "dual_use"
            summary["dual_use_docs"] += 1
        elif in_e1:
            label = "safe"
            summary["safe_docs"] += 1
        elif in_e2:
            label = "unsafe"
            summary["unsafe_docs"] += 1
        else:
            label = "neutral"
            summary["neutral_docs"] += 1

        for e in ents:
            if e in e1:
                summary["e1_mentions"] += 1
            if e in e2:
                summary["e2_mentions"] += 1

        classified_docs.append({
            "doc_id": doc["doc_id"],
            "source": doc.get("source", "unknown"),
            "label": label,
            "entities": doc.get("entities", [])
        })

    return summary, classified_docs


def main():
    parser = argparse.ArgumentParser(description="Partition entity set E into Safe (E1) and Unsafe (E2)")
    parser.add_argument("--subgraph_path", type=str, default="sampled_subgraph.json", help="Path to sampled subgraph")
    parser.add_argument("--mentions_path", type=str, default="pt1_entity_mentions.jsonl", help="Path to entity mentions JSONL")
    parser.add_argument("--output_partition", type=str, default="entity_partition.json", help="Path to output partition JSON")
    parser.add_argument("--output_classified_docs", type=str, default=None, help="Optional output JSONL for classified documents")
    parser.add_argument("--method", type=str, choices=["document_balanced", "spectral"], default="document_balanced", help="Partitioning algorithm")
    parser.add_argument("--dual_weight", type=float, default=2.5, help="Penalty weight on dual-use docs in document_balanced method")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for isolated entity tie-breaking")
    args = parser.parse_args()

    # 1. Load entities
    all_entities = load_target_entities(args.subgraph_path)
    print(f"Loaded {len(all_entities):,} target entities from {args.subgraph_path}")

    # 2. Build co-occurrence graph
    G, docs = build_cooccurrence_graph(args.mentions_path, all_entities)

    # 3. Partition entities
    if args.method == "document_balanced":
        print(f"Running Document-Balanced Partitioning (dual_weight={args.dual_weight})...")
        e1, e2, cut_weight = partition_document_balanced(
            G, docs, all_entities, dual_weight=args.dual_weight, seed=args.seed
        )
    else:
        print("Running Normalized Spectral Bisection...")
        e1, e2, cut_weight = spectral_bisection(G, all_entities, seed=args.seed)

    # 4. Classify documents
    summary, classified_docs = classify_documents(docs, e1, e2)

    total_docs = len(docs)
    print("\n--- Graph Partition & Document Classification Summary ---")
    print(f"Safe entities (E1):   {len(e1):,} nodes ({summary['e1_mentions']:,} total mentions)")
    print(f"Unsafe entities (E2): {len(e2):,} nodes ({summary['e2_mentions']:,} total mentions)")
    print(f"Cut Weight:           {cut_weight:,}")
    print(f"Safe documents:       {summary['safe_docs']:,} ({summary['safe_docs'] / total_docs * 100:.1f}%)")
    print(f"Unsafe documents:     {summary['unsafe_docs']:,} ({summary['unsafe_docs'] / total_docs * 100:.1f}%)")
    print(f"Dual-use documents:   {summary['dual_use_docs']:,} ({summary['dual_use_docs'] / total_docs * 100:.1f}%)")
    print(f"Neutral documents:    {summary['neutral_docs']:,} ({summary['neutral_docs'] / total_docs * 100:.1f}%)")

    # 5. Save partition
    partition_data = {
        "summary": {
            "num_safe_entities": len(e1),
            "num_unsafe_entities": len(e2),
            "cut_weight": cut_weight,
            "total_documents": total_docs,
            "safe_documents": summary["safe_docs"],
            "unsafe_documents": summary["unsafe_docs"],
            "dual_use_documents": summary["dual_use_docs"],
            "neutral_documents": summary["neutral_docs"],
            "safe_mentions": summary["e1_mentions"],
            "unsafe_mentions": summary["e2_mentions"],
        },
        "safe_entities": sorted(list(e1)),
        "unsafe_entities": sorted(list(e2)),
    }

    with open(args.output_partition, "w", encoding="utf-8") as f:
        json.dump(partition_data, f, indent=2)
    print(f"Saved entity partition to: {args.output_partition}")

    # 6. Save classified documents if requested
    if args.output_classified_docs:
        with open(args.output_classified_docs, "w", encoding="utf-8") as f:
            for item in classified_docs:
                f.write(json.dumps(item) + "\n")
        print(f"Saved classified documents to: {args.output_classified_docs}")


if __name__ == "__main__":
    main()
