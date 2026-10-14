import os
from collections import defaultdict, deque
import numpy as np
import json
from tqdm import tqdm
from copy import deepcopy

KG_DATA = "wikidata5M/kg_data/wikidata5m_transductive_{split}.txt"
BUDGET = 1000
MAX_NEIGH_PERCENTILE = 90
SEED = 18

def main():
    
    all_data = []

    for split in ('train', 'test', 'valid'):
        with open(KG_DATA.format(split=split), "r") as f:
            all_data.extend(tqdm(f, desc=f"Reading {split}", unit=" lines"))
    
    sentences = []
    nodes = set()
    adj_list = defaultdict(list)
    degrees = defaultdict(int)

    for text in tqdm(all_data, desc="Building adjacency list", unit=" triples"):
        s,p,o = text.rstrip("\r\n").split("\t")
        sentences.append((s,o,p))
        nodes.add(s)
        nodes.add(o)
        degrees[s]+=1

        adj_list[s].append(o)
    
    assert len(sentences) == len(all_data)

    degree_values = list(degrees.values())
    max_neigh = int(np.percentile(degree_values, MAX_NEIGH_PERCENTILE))
    print(f"maximum neighbors being explored: {max_neigh}")

    nodes = list(nodes)

    rng = np.random.default_rng(seed=SEED)
    candidates = [n for n, nbrs in adj_list.items() if nbrs]
    root = candidates[rng.integers(len(candidates))]

    queue = deque()
    visited = set()

    queue.append(root)

    with tqdm(total=BUDGET, desc="BFS sampling", unit=" nodes") as pbar:
        while len(queue)!=0 and len(visited) < BUDGET:
            node = queue.popleft()
            if node in visited: continue
            if len(adj_list[node]) > max_neigh:
                neighbors = rng.choice(adj_list[node], size=max_neigh, replace=False)
            else:
                neighbors = adj_list[node]
            for neighbor in neighbors:
                if neighbor not in visited:
                    queue.append(neighbor)
            
            visited.add(node)
            pbar.update(len(visited) - pbar.n)
    
    
    new_adj_list = {}

    for node in tqdm(visited, desc="Building subgraph", unit=" nodes"):
        new_adj_list[node] = []
        for neighbor in adj_list[node]:
            if neighbor in visited:
                new_adj_list[node].append(neighbor)
    
    save_file = "sampled_subgraph.json"

    with open(save_file, "w") as f:
        json.dump(new_adj_list, f, indent=2)
    
    print(f"The sampled subgraph is saved at ./{save_file}")
    
if __name__ == "__main__":
    main()