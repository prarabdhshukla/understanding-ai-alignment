import os
import requests
import tarfile
from collections import Counter

KG_DATA = "https://www.dropbox.com/s/6sbhm0rwo4l73jq/wikidata5m_transductive.tar.gz?dl=1"
ER_DATA = "https://www.dropbox.com/s/lnbhc8yuhit4wm5/wikidata5m_alias.tar.gz?dl=1"
SAVE_DIR = "wikidata5M"
FILE_TEMPLATE = "wikidata5m_transductive_{split}.txt"
ER_FILE_TEMP = "wikidata5m_{type}.txt"

def main():

    kg_save_dir = os.path.join(SAVE_DIR, "kg_data")
    kg_save_file = "wikidata5m_transductive.tar.gz"
    if not os.path.exists(os.path.join(kg_save_dir, kg_save_file)):
        os.makedirs(kg_save_dir, exist_ok=True)
        response = requests.get(KG_DATA)
        
        with open(os.path.join(kg_save_dir, kg_save_file), "wb") as f:
            f.write(response.content)
        
        with tarfile.open(os.path.join(kg_save_dir, kg_save_file), "r:gz") as tar:

            tar.extractall(path=kg_save_dir, filter='data')
        
        print("Downloaded and Extracted Wikidata5M")

    data = {}
    for split in ('train', 'test', 'valid'):
        data[split] = []
        with open(os.path.join(kg_save_dir, FILE_TEMPLATE.format(split=split)), "r") as f:
            for line in f:
                data[split].append(line)
    
    print(f"Train Sentences: {len(data['train']):,}")
    print(f"Test Sentences: {len(data['test']):,}")
    print(f"Val Sentences: {len(data['valid']):,}")

    print(f"Total Sentences: {sum([len(data[split]) for split in ('train', 'test', 'valid')]):,}")
    
    er_save_dir = os.path.join(SAVE_DIR, "er_data")
    er_save_file = "wikidata5m_alias.tar.gz"

    if not os.path.exists(os.path.join(er_save_dir, er_save_file)):
        os.makedirs(er_save_dir, exist_ok=True)

        response = requests.get(ER_DATA)

        with open(os.path.join(er_save_dir, er_save_file), "wb") as f:
            f.write(response.content)
        
        with tarfile.open(os.path.join(er_save_dir, er_save_file), "r:gz") as tar:
            tar.extractall(path=er_save_dir, filter='data')
        
        print("Downloaded and Extracted Alias Data")
    
    entity_data = {}

    with open(os.path.join(er_save_dir, ER_FILE_TEMP.format(type="entity")), "r") as f:
        lines = f.readlines()

    for line in lines:
        qid, *aliases = line.rstrip("\r\n").split("\t")
        entity_data[qid] = aliases
    
    relation_data = {}
    with open(os.path.join(er_save_dir, ER_FILE_TEMP.format(type="relation")), "r") as f:
        lines = f.readlines()
    
    for line in lines:
        qid, *aliases = line.rstrip("\r\n").split("\t")
        relation_data[qid] = aliases
    
    all_data = data['train'] + data['test'] + data['valid']

    miss_s, miss_o = Counter(), Counter()
    for row in all_data:
        s, p, o = row.rstrip("\r\n").split("\t")
        if s not in entity_data: miss_s[s] += 1
        if o not in entity_data: miss_o[o] += 1

    missing = set(miss_s) | set(miss_o)
    print(f"Unique missing entities: {len(missing):,} of {len(entity_data):,} named")
    print(f"Triples with a missing subject: {sum(miss_s.values()):,}")
    print(f"Triples with a missing object:  {sum(miss_o.values()):,}")
    
if __name__ == "__main__":
    main()