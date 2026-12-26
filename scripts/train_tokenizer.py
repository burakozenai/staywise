"""Train the StayWise BPE tokenizer on 20,000 review texts and save it to tokenizer/.

Same data and settings as the tokenizer notebook: GPT-4 split, 1,000 merges, <|endoftext|> = id 1256.
If tokenizer/bpe_reviews_1256.json already exists, the new result is compared with it instead of
overwriting it. Run from the repo root (about 1 minute):
    uv run python scripts/train_tokenizer.py
"""
import html
import time
from pathlib import Path

import pandas as pd
import regex

from staywise import tokenizer as T

N_MERGES = 1000
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / f"tokenizer/bpe_reviews_{256 + N_MERGES}.json"

# Step 1: the same 20,000 texts as the notebook (liked and disliked fields, HTML codes fixed, empties dropped)
df = pd.read_csv(ROOT / "data/accommodation-reviews/train.csv",
                 usecols=["review_positive", "review_negative"], nrows=100_000)
texts = pd.concat([df["review_positive"], df["review_negative"]]).dropna()
texts = texts.map(html.unescape).str.strip()
texts = texts[texts.str.len() > 0].sample(20_000, random_state=0).tolist()

# Step 2: split into chunks and train
split = regex.compile(T.GPT4_SPLIT)
chunks, freqs = T.text_chunks(texts, split)
t0 = time.time()
merges, vocab, history = T.train_bpe(chunks, freqs, N_MERGES)
eot_id = 256 + len(merges)
print(f"{len(merges)} merges in {time.time() - t0:.0f} s | bytes per token {history[0] / history[-1]:.2f} | EOT id {eot_id}")

# Step 3: save, or compare with the saved file
if OUT.exists():
    _, merges_saved, _, eot_saved = T.load_tokenizer(OUT)
    print("same as saved file:", merges == merges_saved and eot_id == eot_saved)
else:
    OUT.parent.mkdir(exist_ok=True)
    T.save_tokenizer(OUT, split, merges, eot_id)
    print("saved:", OUT.relative_to(ROOT))

# Step 4: round trip on a few texts
split_l, merges_l, vocab_l, eot_l = T.load_tokenizer(OUT)
sample = texts[:500]
print("round trip ok:", all(T.decode(T.encode(t, split_l, merges_l), vocab_l) == t for t in sample))
