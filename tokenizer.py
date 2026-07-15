import json
import os

class SimpleBPETokenizer:
    def __init__(self, vocab_size=1024):
        self.vocab_size = vocab_size
        self.merges = {}  # (int, int) -> int
        self.vocab = {i: bytes([i]) for i in range(256)}

    def train(self, text, verbose=False):
        # Convert text to raw bytes list
        ids = list(text.encode('utf-8'))
        num_merges = self.vocab_size - 256
        
        for i in range(num_merges):
            # Count pairs
            stats = {}
            for pair in zip(ids, ids[1:]):
                stats[pair] = stats.get(pair, 0) + 1
            if not stats:
                break
            # Find the most frequent pair
            best_pair = max(stats, key=stats.get)
            if stats[best_pair] < 2:
                break
            
            new_id = 256 + i
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            
            # Merge in the list (single pass replacement)
            new_ids = []
            idx = 0
            while idx < len(ids):
                if idx < len(ids) - 1 and ids[idx] == best_pair[0] and ids[idx+1] == best_pair[1]:
                    new_ids.append(new_id)
                    idx += 2
                else:
                    new_ids.append(ids[idx])
                    idx += 1
            ids = new_ids
            if verbose and (i + 1) % 100 == 0:
                print(f"Merge {i+1}/{num_merges}: {best_pair} -> {new_id} (count {stats[best_pair]})")
        
        self.vocab_size = len(self.vocab)

    def encode(self, text):
        if not text:
            return []
        # Convert to string where each byte is represented by a unicode char 0-255
        text_str = "".join(chr(b) for b in text.encode('utf-8'))
        
        # Sort merges by rank (the order they were learned)
        sorted_merges = sorted(self.merges.items(), key=lambda x: x[1])
        
        for pair, new_id in sorted_merges:
            text_str = text_str.replace(chr(pair[0]) + chr(pair[1]), chr(new_id))
            
        return [ord(c) for c in text_str]

    def decode(self, ids):
        byte_chunks = []
        for idx in ids:
            if idx in self.vocab:
                byte_chunks.append(self.vocab[idx])
            else:
                byte_chunks.append(bytes([idx]))
        raw_bytes = b''.join(byte_chunks)
        return raw_bytes.decode('utf-8', errors='replace')

    def save(self, file_path):
        serializable_merges = {f"{k[0]},{k[1]}": v for k, v in self.merges.items()}
        data = {
            "vocab_size": self.vocab_size,
            "merges": serializable_merges
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab_size = data["vocab_size"]
        self.merges = {}
        for k, v in data["merges"].items():
            p1, p2 = map(int, k.split(","))
            self.merges[(p1, p2)] = v
        # Reconstruct vocab
        self.vocab = {i: bytes([i]) for i in range(256)}
        sorted_merges = sorted(self.merges.items(), key=lambda x: x[1])
        for pair, new_id in sorted_merges:
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

class ByteTokenizer:
    vocab_size = 256
    def encode(self, text):
        return list(text.encode("utf-8"))
    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")

def load(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "tokenizer.json")
    if os.path.exists(path):
        tok = SimpleBPETokenizer()
        tok.load(path)
        return tok
    else:
        # Fallback to byte tokenizer if JSON doesn't exist yet
        return ByteTokenizer()
