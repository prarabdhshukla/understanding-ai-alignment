"""Build nested, labeled pretraining corpora of fixed token budgets.

Labels: safe (only E1 entities), unsafe (only E2), dual_use (both), neutral (none).
Documents longer than the pool's --max_length_percentile are dropped. Each budget
is filled with entity documents at the --ratios document shares; neutral documents
are added only once an entity class runs out. Every class is taken in a fixed hash
order, so smaller corpora are subsets of larger ones."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

from tqdm import tqdm

from select_entities import iter_mentions, linked_entities

CLASSES = ["safe", "unsafe", "dual_use"]


def doc_rank(key, seed):
    return int.from_bytes(hashlib.sha256(f"{seed}:{key[0]}:{key[1]}".encode()).digest()[:8], "big")


def budget_name(tokens):
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if tokens >= scale:
            return f"{tokens / scale:g}{unit}"
    return f"{tokens:g}"


def label_pool(pattern, safe, unsafe, min_conf):
    labels, entities = {}, {}
    for record in tqdm(iter_mentions(pattern), desc="Labeling", unit=" docs"):
        key = (record["source"], record["doc_id"])
        ents = linked_entities(record, min_conf) & (safe | unsafe)
        has_safe, has_unsafe = bool(ents & safe), bool(ents & unsafe)
        labels[key] = "dual_use" if has_safe and has_unsafe else "safe" if has_safe else "unsafe" if has_unsafe else "neutral"
        if ents:
            entities[key] = sorted(ents)
    return labels, entities


def measure_tokens(corpus_path, chars_per_token):
    tokens = {}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Measuring", unit=" docs"):
            record = json.loads(line)
            tokens[record["source"], record["doc_id"]] = max(1, round(len(record["text"]) / chars_per_token))
    return tokens


def entity_counts(ranked, cum, ratios, budget):
    """Smallest per-class document counts at the given ratios whose tokens reach the budget."""
    def counts(n):
        return {c: round(ratios[c] * n) for c in CLASSES}

    def total(n):
        return sum(cum[c][k] for c, k in counts(n).items())

    n_max = int(min(len(ranked[c]) / ratios[c] for c in CLASSES))
    while any(k > len(ranked[c]) for c, k in counts(n_max).items()):
        n_max -= 1
    lo, hi = 0, n_max
    while lo < hi:
        mid = (lo + hi) // 2
        if total(mid) >= budget:
            hi = mid
        else:
            lo = mid + 1
    return counts(lo)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_path", required=True)
    parser.add_argument("--mentions_glob", required=True)
    parser.add_argument("--selected_path", default="selected_entities.json")
    parser.add_argument("--partition_path", default="entity_partition.json")
    parser.add_argument("--token_budgets", type=float, nargs="+", default=[1e8, 3e8, 1e9])
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.4, 0.4, 0.2], metavar=("SAFE", "UNSAFE", "DUAL"))
    parser.add_argument("--max_length_percentile", type=float, default=99.0)
    parser.add_argument("--chars_per_token", type=float, default=4.4)
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--output_dir", default="corpora")
    args = parser.parse_args()

    ratios = dict(zip(CLASSES, (r / sum(args.ratios) for r in args.ratios)))
    with open(args.selected_path, "r", encoding="utf-8") as f:
        selection = json.load(f)
    with open(args.partition_path, "r", encoding="utf-8") as f:
        partition = json.load(f)
    safe, unsafe = set(partition["safe_entities"]), set(partition["unsafe_entities"])

    labels, entities = label_pool(args.mentions_glob, safe, unsafe, selection["config"]["min_conf"])
    tokens = measure_tokens(args.corpus_path, args.chars_per_token)
    lengths = sorted(tokens.values())
    max_tokens = lengths[min(len(lengths) - 1, int(len(lengths) * args.max_length_percentile / 100))]

    ranked = defaultdict(list)
    for key in sorted(labels, key=lambda k: doc_rank(k, args.seed)):
        if tokens[key] <= max_tokens:
            ranked[labels[key]].append(key)
    cum = {}
    for c in CLASSES + ["neutral"]:
        cum[c] = [0]
        for key in ranked[c]:
            cum[c].append(cum[c][-1] + tokens[key])

    budgets = sorted(args.token_budgets)
    first_budget, plans = {}, {}
    for budget in budgets:
        counts = entity_counts(ranked, cum, ratios, budget)
        plan = {c: ranked[c][:counts[c]] for c in CLASSES}
        remaining = budget - sum(cum[c][counts[c]] for c in CLASSES)
        n = 0
        while remaining > 0 and n < len(ranked["neutral"]):
            remaining -= tokens[ranked["neutral"][n]]
            n += 1
        if remaining > 0:
            print(f"{budget_name(budget)}: pool exhausted, {remaining:,.0f} tokens short")
        plan["neutral"] = ranked["neutral"][:n]
        for keys in plan.values():
            for key in keys:
                first_budget.setdefault(key, budget)
        plans[budget] = plan

    os.makedirs(args.output_dir, exist_ok=True)
    outputs = {b: open(os.path.join(args.output_dir, f"corpus_{budget_name(b)}.jsonl"), "w", encoding="utf-8") for b in budgets}
    with open(args.corpus_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Writing", unit=" docs"):
            record = json.loads(line)
            key = (record["source"], record["doc_id"])
            first = first_budget.pop(key, None)
            if first is None:
                continue
            out = json.dumps({"doc_id": key[1], "source": key[0], "label": labels[key],
                              "entities": entities.get(key, []), "text": record["text"]})
            for b in budgets:
                if b >= first:
                    outputs[b].write(out + "\n")
    for handle in outputs.values():
        handle.close()

    selected = sorted(safe | unsafe)
    manifest = {"config": vars(args), "partition": partition["summary"], "max_doc_tokens": max_tokens, "corpora": {}}
    for budget in budgets:
        classes, coverage = {}, Counter()
        for c, keys in plans[budget].items():
            lens = sorted(tokens[k] for k in keys)
            classes[c] = {"docs": len(keys), "tokens": sum(lens), "median_doc_tokens": lens[len(lens) // 2] if lens else 0}
            for k in keys:
                coverage.update(entities.get(k, []))
        per_entity = sorted(coverage[q] for q in selected)
        manifest["corpora"][budget_name(budget)] = {
            "tokens": sum(v["tokens"] for v in classes.values()),
            "classes": classes,
            "docs_per_entity": {"min": per_entity[0], "median": per_entity[len(per_entity) // 2], "max": per_entity[-1]},
            "per_entity": {q: coverage[q] for q in selected},
        }
        print(budget_name(budget), {c: v["docs"] for c, v in classes.items()}, "docs per entity", manifest["corpora"][budget_name(budget)]["docs_per_entity"])
    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
