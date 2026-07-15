import json
import os
import sys

def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    new_ids = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            new_ids.append(idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids

def main():
    data_path = "../data/train_corpus.txt"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found")
        sys.exit(1)
        
    print("Reading corpus...")
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # We convert to bytes
    raw_bytes = text.encode("utf-8")
    print(f"Corpus size: {len(raw_bytes):,} bytes")
    
    # Let's take a slice of the corpus to speed up training
    # 300,000 bytes is plenty for BPE merges
    training_bytes = raw_bytes[:300000]
    ids = list(training_bytes)
    
    vocab_size = 1024  # Target vocab size
    num_merges = vocab_size - 256
    
    merges = {}  # (p0, p1) -> new_id
    
    print(f"Training BPE for {num_merges} merges...")
    for i in range(num_merges):
        stats = get_stats(ids)
        if not stats:
            break
        best_pair = max(stats, key=stats.get)
        new_id = 256 + i
        ids = merge(ids, best_pair, new_id)
        merges[best_pair] = new_id
        if (i + 1) % 100 == 0 or i == num_merges - 1:
            print(f"Merge {i+1}/{num_merges}: {best_pair} -> {new_id} (frequency: {stats[best_pair]})")
            
    # Save the merges
    # JSON keys must be strings, so we convert the pair tuple to a string or list
    merges_json = {f"{p[0]},{p[1]}": idx for p, idx in merges.items()}
    out_path = "tokenizer_merges.json"
    with open(out_path, "w") as f:
        json.dump(merges_json, f)
    print(f"Saved merges to {out_path}. Vocab size: {256 + len(merges)}")

if __name__ == "__main__":
    main()
