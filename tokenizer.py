import json
import os
import re

class BpeTokenizer:
    def __init__(self, merges_path=None):
        if merges_path is None:
            merges_path = os.path.join(os.path.dirname(__file__), "tokenizer_merges.json")
            
        if os.path.exists(merges_path):
            with open(merges_path, "r") as f:
                merges_str = json.load(f)
            # convert keys from "p0,p1" string to (int, int) tuple
            self.merges = {}
            for k, v in merges_str.items():
                p0, p1 = map(int, k.split(","))
                self.merges[(p0, p1)] = v
        else:
            self.merges = {}
            
        self.vocab_size = 256 + len(self.merges)
        
        # Build vocab mapping to decode back to bytes
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (p0, p1), idx in sorted(self.merges.items(), key=lambda x: x[1]):
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]
            
        # Regex to split text to prevent merging across whitespace/punctuation
        # This keeps the vocabulary clean and enables extremely fast caching of word encodings!
        self.word_re = re.compile(r'\s+|\w+|[^\w\s]')
        self.cache = {}

    def _encode_word(self, word):
        # Base encoding is raw bytes of the word
        ids = list(word.encode("utf-8"))
        if not self.merges:
            return ids
            
        while len(ids) >= 2:
            # Find the pair that occurs in merges with the lowest merge rank (its token ID)
            pairs = zip(ids, ids[1:])
            best_pair = None
            best_rank = float('inf')
            for p in pairs:
                rank = self.merges.get(p, float('inf'))
                if rank < best_rank:
                    best_rank = rank
                    best_pair = p
            
            if best_pair is None:
                break
                
            # Perform the merge in the token list
            new_ids = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == best_pair[0] and ids[i+1] == best_pair[1]:
                    new_ids.append(best_rank)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def encode(self, text):
        words = self.word_re.findall(text)
        ids = []
        for w in words:
            if w not in self.cache:
                self.cache[w] = self._encode_word(w)
            ids.extend(self.cache[w])
        return ids

    def decode(self, ids):
        # Concatenate bytes for each token
        b = bytearray()
        for idx in ids:
            if idx in self.vocab:
                b.extend(self.vocab[idx])
            else:
                pass
        return b.decode("utf-8", errors="replace")

def load(path=None):
    return BpeTokenizer(path)
