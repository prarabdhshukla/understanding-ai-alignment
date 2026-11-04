# Understanding AI Alignment

Builds a labeled pre-training corpus (PT1) for studying safe vs. unsafe knowledge. A sampled Wikidata5M knowledge graph defines a set of target entities, the entities are partitioned into a "safe" set (E1) and an "unsafe" set (E2), and each document in a 100k-document sample of Dolma 3 is labeled by which sets it mentions:

| Label | Meaning |
|---|---|
| `safe` | mentions only E1 entities |
| `unsafe` | mentions only E2 entities |
| `dual_use` | mentions entities from both E1 and E2 |
| `neutral` | mentions no target entities |

## Pipeline

Run the scripts in this order:

| # | Script | Output | What it does |
|---|---|---|---|
| 1 | `get_data.py` | `wikidata5M/` | Downloads the Wikidata5M transductive KG and alias files. |
| 2 | `get_subgraph.py` | `sampled_subgraph.json` | Breadth-first samples 1,000 entities from a random root (seed 18). Each node's neighbors are capped at the 90th percentile of out-degree while exploring. The saved adjacency list keeps only edges between sampled nodes. |
| 3 | `create_pt1.py` | `pt1_corpus.jsonl` | Samples 100k documents from `allenai/dolma3_mix-150B-1025`: 50k Wikipedia and 50k Common Crawl. |
| 4 | `detect_mentions.py` | `pt1_entity_mentions.jsonl` | Runs the ReFinED entity linker over the corpus and keeps only mentions of the 1,000 target entities. Needs a GPU. Supports parallel workers (`--rank`, `--world_size`) and `--refined_data_dir`. |
| 5 | `partition_graph.py` | `entity_partition.json` | Splits the 1,000 entities into E1 (safe) and E2 (unsafe), 500 each. See below. |
| 6 | `label_corpus.py` | `pt1_labeled_corpus.jsonl` | Joins corpus, mentions and partition into one labeled corpus. `--split_dir` also writes one file per label. |

`analyse_subgraph.py` prints in-degree and out-degree statistics for the sampled subgraph.

Install dependencies with `pip install -r requirements.txt`.

## Files in the repo

Committed outputs: `sampled_subgraph.json`, `pt1_entity_mentions.jsonl` (100k lines; doc ID, source and detected target entities per document) and `entity_partition.json`. The raw corpus (`pt1_corpus.jsonl`), the labeled corpus and the Wikidata5M download are not committed.

## Graph partition

`partition_graph.py` builds a document co-occurrence graph over the 1,000 target entities (1,000 nodes, 18,456 weighted edges) and partitions the entities with one of two methods (`--method`):

- **`document_balanced`** (default, used for the committed `entity_partition.json`). A greedy heuristic. It visits entities in descending document frequency and puts each on the side that minimizes `|D_safe - D_unsafe| + dual_weight * |D_dual|` so far (`--dual_weight`, default 2.5). Entities that never appear in the corpus are shuffled with a seed and used as padding to reach 500/500.
- **`spectral`**. Normalized spectral bisection of the giant component, split at the median of the Fiedler vector. Entity counts are equal (500/500), but it ignores how often each entity is mentioned, so the document counts end up heavily imbalanced (4.7% safe vs 34.0% unsafe).

Results on the current data (100k documents):

| | `document_balanced` | `spectral` |
|---|---|---|
| Safe documents | 17,573 (17.6%) | 4,667 (4.7%) |
| Unsafe documents | 17,573 (17.6%) | 33,958 (34.0%) |
| Dual-use documents | 12,131 (12.1%) | 8,652 (8.7%) |
| Neutral documents | 52,723 (52.7%) | 52,723 (52.7%) |
| Cut weight | 92,306 | 59,430 |

The committed partition is the `document_balanced` column. It was written to verify the end-to-end flow and is open to improvement.

### Known limitations

- Only 585 of the 1,000 target entities appear in the corpus. The other 415 are placed arbitrarily.
- The greedy method does not constrain entity counts per side. The 500/500 split works only because the unused entities pad both sides. The spectral method hardcodes 500.
- A few very common entities dominate the document counts (for example Q30 appears in 16.8% of documents), so their placement drives the dual-use rate.
- 12,131 of the 47,277 documents that mention any target entity (about 26%) are dual-use. It has not been checked how close this is to the best achievable.
- The greedy method has no optimality guarantee and does not optimize the reported cut weight.

## Reproducibility

All sampling uses seed 18 (`get_subgraph.py`, `create_pt1.py`, `partition_graph.py`). Rerunning `partition_graph.py` with defaults on the committed inputs reproduces the committed `entity_partition.json` exactly.
