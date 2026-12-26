"""StayWise BPE tokenizer: text <-> token ids, trained on guest reviews.

Byte-level BPE with the GPT-4 split pattern:
  - ids 0..255 are the 256 single bytes (any text can be written with them)
  - ids 256.. are learned merges of two existing ids, in learning order
  - one special token, <|endoftext|>, gets the id after the last merge (1256 for 1,000 merges)
Saved as JSON: split pattern + merges list + special tokens. The vocab is rebuilt from the merges on load.
"""
import json
from collections import Counter

import regex

GPT4_SPLIT = (r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}"""
              r"""| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""")
EOT = "<|endoftext|>"


# ---------------- training ----------------
def get_pair_counts(chunks, freqs):
    """Count every pair of neighbouring ids inside each chunk, weighted by how often the chunk appears."""
    counts = Counter()
    for ids, f in zip(chunks, freqs):
        for pair in zip(ids, ids[1:]):
            counts[pair] += f
    return counts


def merge_pair(ids, pair, new_id):
    """Replace every occurrence of `pair` in the id list with `new_id`, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def text_chunks(texts, split):
    """Split all texts into chunks -> (list of byte-id lists, list of chunk counts)."""
    chunk_counts = Counter(c for t in texts for c in split.findall(t))
    chunks = [list(c.encode("utf-8")) for c in chunk_counts]
    return chunks, list(chunk_counts.values())


def train_bpe(chunks, freqs, n_merges):
    """Learn `n_merges` merges. Returns merges {pair: new_id}, vocab {id: bytes}, history (total tokens after each merge)."""
    chunks = [list(ids) for ids in chunks]
    merges = {}
    vocab = {i: bytes([i]) for i in range(256)}
    history = [sum(len(ids) * f for ids, f in zip(chunks, freqs))]
    for k in range(n_merges):
        counts = get_pair_counts(chunks, freqs)
        if not counts:
            break
        pair = max(counts, key=counts.get)
        new_id = 256 + k
        chunks = [merge_pair(ids, pair, new_id) for ids in chunks]
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        history.append(sum(len(ids) * f for ids, f in zip(chunks, freqs)))
    return merges, vocab, history


# ---------------- encode / decode ----------------
def encode_chunk(ids, merges):
    """Byte ids of one chunk -> token ids, applying the earliest-learned merge first."""
    ids = list(ids)
    while len(ids) >= 2:
        pair = min(set(zip(ids, ids[1:])), key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge_pair(ids, pair, merges[pair])
    return ids


def encode(text, split, merges):
    """Plain text -> token ids. <|endoftext|> in the text is treated as ordinary characters."""
    return [i for chunk in split.findall(text) for i in encode_chunk(chunk.encode("utf-8"), merges)]


def encode_with_special(text, split, merges, eot_id):
    """Like encode, but every <|endoftext|> in the text becomes the single id `eot_id`."""
    ids = []
    for part in regex.split("(" + regex.escape(EOT) + ")", text):
        if part == EOT:
            ids.append(eot_id)
        elif part:
            ids.extend(encode(part, split, merges))
    return ids


def decode(ids, vocab):
    """Token ids -> text. Bytes that don't form a whole character become the replacement character."""
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


# ---------------- save / load ----------------
def save_tokenizer(path, split, merges, eot_id):
    """Write split pattern, merges (in learning order) and special tokens to JSON."""
    tok = {"split_pattern": split.pattern,
           "merges": [[a, b] for (a, b) in merges],
           "special_tokens": {EOT: eot_id}}
    with open(path, "w") as f:
        json.dump(tok, f)


def load_tokenizer(path):
    """Read the JSON and rebuild everything -> (split, merges, vocab, eot_id)."""
    with open(path) as f:
        tok = json.load(f)
    merges = {}
    vocab = {i: bytes([i]) for i in range(256)}
    for k, (a, b) in enumerate(tok["merges"]):
        merges[(a, b)] = 256 + k
        vocab[256 + k] = vocab[a] + vocab[b]
    for text, i in tok["special_tokens"].items():
        vocab[i] = text.encode("utf-8")
    return regex.compile(tok["split_pattern"]), merges, vocab, tok["special_tokens"][EOT]
