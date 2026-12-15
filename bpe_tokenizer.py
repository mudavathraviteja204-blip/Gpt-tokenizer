"""GPT-style BPE tokenizer in pure Python (only dependency: `regex`).

Pipeline: text -> regex split into chunks -> UTF-8 bytes -> BPE merges -> token ids.
"""
import json
from collections import Counter

import regex as re

GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}"""
    r"""| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


def get_stats(ids, counts=None, weight=1):
    """Count adjacent pairs in ids. `weight` lets one chunk stand for many copies."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + weight
    return counts


def merge(ids, pair, idx):
    """Replace every adjacent occurrence of `pair` in ids with the new token idx."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(idx)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class GPTTokenizer:
    def __init__(self, pattern=GPT4_SPLIT_PATTERN):
        self.pattern = pattern
        self.compiled = re.compile(pattern)
        self.merges = {}                                  # (int, int) -> int
        self.vocab = {i: bytes([i]) for i in range(256)}  # int -> bytes
        self.special_tokens = {}                          # str -> int
        self.inverse_special = {}                         # int -> str
        self.train_log = []                               # one dict per merge (for the UI)
        self._cache = {}

    # ------------------------------------------------------------ training
    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256, "vocab_size must be at least 256"
        # Count unique chunks once: far faster than re-scanning the full text.
        chunk_counts = Counter(self.compiled.findall(text))
        words = [(list(c.encode("utf-8")), n) for c, n in chunk_counts.items()]

        self.merges, self.train_log, self._cache = {}, [], {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        for i in range(vocab_size - 256):
            stats = {}
            for ids, n in words:
                get_stats(ids, stats, n)
            if not stats:
                break  # nothing left to merge
            pair = max(stats, key=stats.get)
            idx = 256 + i
            words = [(merge(ids, pair, idx), n) for ids, n in words]
            self.merges[pair] = idx
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]
            self.train_log.append({
                "merge": i + 1,
                "pair": f"{pair[0]} + {pair[1]}",
                "new_id": idx,
                "token": self.vocab[idx].decode("utf-8", errors="replace"),
                "count": stats[pair],
            })
            if verbose:
                print(f"merge {i+1}/{vocab_size-256}: {pair} -> {idx} "
                      f"({self.vocab[idx]!r}) x{stats[pair]}")

    # ------------------------------------------------------ special tokens
    def register_special_tokens(self, special_tokens):
        """e.g. {"<|endoftext|>": 512}. Ids must not collide with the vocab."""
        self.special_tokens = dict(special_tokens)
        self.inverse_special = {v: k for k, v in special_tokens.items()}

    # ------------------------------------------------------------ encoding
    def _encode_chunk(self, chunk):
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text):
        ids = []
        for chunk in self.compiled.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def encode(self, text, allowed_special="none_raise"):
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            if any(tok in text for tok in self.special_tokens):
                raise ValueError("text contains a special token; set allowed_special")
        elif isinstance(allowed_special, set):
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_special}
        else:
            raise ValueError(f"allowed_special={allowed_special!r} not understood")

        if not special:
            return self.encode_ordinary(text)

        pattern = "(" + "|".join(re.escape(k) for k in special) + ")"
        ids = []
        for part in re.split(pattern, text):
            if part in special:
                ids.append(special[part])
            elif part:
                ids.extend(self.encode_ordinary(part))
        return ids

    # ------------------------------------------------------------ decoding
    def decode(self, ids):
        parts = []
        for idx in ids:
            if idx in self.vocab:
                parts.append(self.vocab[idx])
            elif idx in self.inverse_special:
                parts.append(self.inverse_special[idx].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id: {idx}")
        return b"".join(parts).decode("utf-8", errors="replace")

    # ---------------------------------------------------------- save / load
    def to_json(self):
        return json.dumps({
            "version": "gpt-tokenizer v1",
            "pattern": self.pattern,
            "merges": [[a, b] for (a, b) in self.merges],  # order = merge priority
            "special_tokens": self.special_tokens,
        }, indent=2)

    @classmethod
    def from_json(cls, s):
        data = json.loads(s)
        tok = cls(data["pattern"])
        for i, (a, b) in enumerate(data["merges"]):
            idx = 256 + i
            tok.merges[(a, b)] = idx
            tok.vocab[idx] = tok.vocab[a] + tok.vocab[b]
        tok.register_special_tokens(data["special_tokens"])
        return tok

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_json(f.read())