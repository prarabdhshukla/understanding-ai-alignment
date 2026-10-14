import os
import json
from collections import defaultdict

KG_PATH = "./sampled_subgraph.json"

def main():
    
    with open(KG_PATH, "r") as f:
        adj_list = json.load(f)
    
    in_deg = defaultdict(int)

    for neighbors in adj_list.values():
        for n in neighbors:
            in_deg[n]+=1
    
    out_deg = defaultdict(int)

    out_deg = [len(v) for v in adj_list.values()]
    print("max out:", max(out_deg), "max in:", max(in_deg.values()))
    print(sorted(in_deg.items(), key=lambda x: -x[1])[:10])

    total_edges = sum(out_deg)
    top = sorted(in_deg.values(), reverse=True)[:5]
    print(total_edges, top, [round(d / total_edges, 3) for d in top])
    


if __name__ == "__main__":
    main()