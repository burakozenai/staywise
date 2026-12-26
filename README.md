# StayWise

An agentic search assistant for travel, grounded in real guest reviews.

StayWise is built step by step, one component at a time, from public data only. Every component is built from scratch once, so each part can be understood, measured and explained.

**Data:** the public [Booking-com/accommodation-reviews](https://huggingface.co/datasets/Booking-com/accommodation-reviews) dataset on Hugging Face. It has about 1.6 million English reviews, each with a "liked" text (`review_positive`) and a "disliked" text (`review_negative`). Its licence is CC BY-SA 4.0 with non-commercial wording, so anything released from this repo follows the same terms.

---

## What is built so far

| Milestone | What it does | Where | Result |
|---|---|---|---|
| Data exploration | First look at the reviews: size, fields, text lengths, leakage risks | `notebooks/01_explore_reviews.ipynb` | Decided to split by hotel, not by review |
| GPU check | Confirms PyTorch runs on the Mac GPU (Apple MPS) and when it is faster than the CPU | `scripts/gpu_check.py` | GPU wins on big matrices, CPU on tiny ones |
| Aspect tagger v1 | Tags one review text with any of 9 aspects (location, staff, food_breakfast, cleanliness, bed_sleep, bathroom, noise, value, room) | `src/staywise/aspects.py`, `scripts/train_aspect_tagger.py` | TF-IDF + logistic regression, validation macro F1 0.852 (a small neural model reached 0.80) |
| BPE tokenizer | Turns review text into token ids and back. It is the input layer for the small GPT trained later on reviews | `src/staywise/tokenizer.py`, `scripts/train_tokenizer.py`, `tokenizer/bpe_reviews_1256.json` | Vocabulary of 1,256 tokens + `<|endoftext|>` (id 1256), about 3.3 bytes per token |

Coming next: a small GPT trained from scratch on reviews (transformer internals), then working with large LLMs, evaluation, fine-tuning, retrieval and ranking, and agentic search.

---

## Folder map

```
staywise/
├── README.md                  this file
├── LICENSE                    MIT licence for the code
├── pyproject.toml             project name, Python version, dependencies, build setup
├── uv.lock                    exact versions of every installed package
├── .python-version            Python 3.12, read by uv
├── .gitignore                 what git must not track (data, models, study notebooks)
├── src/staywise/              reusable code (importable tools)
│   ├── __init__.py
│   ├── aspects.py
│   └── tokenizer.py
├── scripts/                   runnable jobs that use the tools
│   ├── gpu_check.py
│   ├── train_aspect_tagger.py
│   └── train_tokenizer.py
├── tokenizer/                 the trained tokenizer (committed, it is small)
│   └── bpe_reviews_1256.json
├── notebooks/                 01_explore_reviews.ipynb is committed; other notebooks stay local
├── chapter_notebooks/         one clean notebook per finished learning chapter
│   └── chapter_2_pytorch_deep_learning.ipynb
├── data/                      NOT committed: raw reviews and labels
└── models/                    NOT committed: trained model files
```

---

## Why the code is split into `src/` and `scripts/`

1. **`src/staywise/` holds tools.** These are functions and classes that do one job and are reused in many places, like `train_bpe` or `fit_tagger`. Nothing runs when you import them.
2. **`scripts/` holds jobs.** A script runs one task from start to end: load data, call the tools, print checks, save the result.
3. **Why this split matters:** a notebook, a script and later the StayWise app all import the same tool from one place, with `from staywise import tokenizer as T`. A fix in the tool reaches every user of it.

`src/staywise/` is a Python package. The folder name `staywise` is the import name, `__init__.py` marks it as a package, and the `[build-system]` section in `pyproject.toml` tells uv to install it. That's why `from staywise import ...` works anywhere inside the project.

---

## File by file

### Setup files

| File | What it is | Why it is here |
|---|---|---|
| `pyproject.toml` | Project name, Python 3.12 or newer, the list of dependencies, the build system (hatchling) | uv reads it to build the environment and install `staywise` as a package |
| `uv.lock` | The exact version of every package, including sub-dependencies | Anyone who runs `uv sync` gets the same environment |
| `.python-version` | `3.12` | uv picks this Python version |
| `.gitignore` | Standard Python ignores plus `data/`, `models/` and `notebooks/*.ipynb`, with `!notebooks/01_explore_reviews.ipynb` as the exception | Keeps large data, trained weights and messy study notebooks out of git. The `!` line means "track this one anyway" |

### `src/staywise/aspects.py`: the aspect tagger

It tags one review text (a liked or disliked field) with 0, 1 or several of 9 aspects. That makes it a multi-label task. Two models share the same interface: each gives a probability matrix of shape (number of texts, 9).

| Group | Functions | What they do |
|---|---|---|
| Shared | `ASPECTS`, `to_aspects`, `macro_f1` | Aspect names, probabilities to aspect names (threshold 0.5), the evaluation metric |
| TF-IDF + logistic regression (v1) | `fit_tfidf_lr`, `tfidf_lr_proba`, `save_tfidf_lr`, `load_tfidf_lr` | Word and word-pair TF-IDF, one balanced yes/no model per aspect |
| Neural | `tokenize`, `build_vocab`, `encode`, `AspectTagger`, `fit_tagger`, `tagger_proba`, `save_tagger`, `load_tagger` | Learned word embeddings, then masked mean, then an MLP that outputs 9 logits, trained in PyTorch |

### `src/staywise/tokenizer.py`: the BPE tokenizer

It's a byte-level BPE tokenizer, the same kind GPT models use, trained on our reviews.

| Group | Functions | What they do |
|---|---|---|
| Training | `get_pair_counts`, `merge_pair`, `text_chunks`, `train_bpe` | Split texts with the GPT-4 split pattern, start from the 256 byte ids, then repeatedly merge the most frequent neighbouring pair into a new id |
| Encode / decode | `encode_chunk`, `encode`, `encode_with_special`, `decode` | Text to token ids (earliest-learned merge first, inside each chunk), and ids back to text |
| Save / load | `save_tokenizer`, `load_tokenizer` | Write and read the JSON file. The vocabulary is rebuilt from the merges |

### `scripts/`

| Script | What it does | Run time | Output |
|---|---|---|---|
| `gpu_check.py` | Times a matrix multiplication on CPU and on the Mac GPU (MPS) | seconds | Printed timings |
| `train_aspect_tagger.py` | Holds out validation texts grouped by hotel and scores both models. Then it refits both on all 3,000 labelled texts and saves them | about a minute | `models/aspect_tfidf_lr_v1.joblib`, `models/aspect_neural_v1.pt` |
| `train_tokenizer.py` | Loads 20,000 review texts, trains 1,000 merges and saves the tokenizer. If the file already exists, it checks that the new result is identical instead of overwriting it | about 1 minute | `tokenizer/bpe_reviews_1256.json` |

### `tokenizer/bpe_reviews_1256.json`

It's the trained tokenizer, and it is committed because it is small and every later model depends on it. It holds three things:

1. `split_pattern`: the GPT-4 regex that cuts text into chunks before BPE.
2. `merges`: 1,000 pairs of ids in learning order. Merge number k gets id 256 + k.
3. `special_tokens`: `<|endoftext|>` with id 1256. It marks where one review ends and the next starts in training, and it is the stop signal when generating text.

The vocabulary size (1,256) was chosen from a scan of 506 to 3,256: the largest size where no more than about 10% of tokens are rare (used fewer than 100 times).

### Notebooks

| Notebook | Committed? | What it is |
|---|---|---|
| `notebooks/01_explore_reviews.ipynb` | Yes | Product analysis of the dataset |
| other `notebooks/*.ipynb` | No | Personal study notebooks, kept on the local machine only |
| `chapter_notebooks/chapter_2_pytorch_deep_learning.ipynb` | Yes | Clean record of the PyTorch and deep learning chapter: tensors and autograd, training loops, MLPs and embeddings, training well, and the aspect classifier. It has a text cell before each code cell |

A clean chapter notebook is added to `chapter_notebooks/` at the end of each learning chapter. It sits at the same folder depth as `notebooks/`, so its `../data` paths work.

### Not committed: `data/` and `models/`

| Folder | Holds | How to get it |
|---|---|---|
| `data/accommodation-reviews/` | `train.csv`, `val.csv` from the Hugging Face dataset | Download (see Setup) |
| `data/labels/` | `train_labels_claude.csv`: 3,000 review texts tagged with the 9 aspects by an LLM, used to train the aspect tagger | Not public yet |
| `models/` | Trained aspect tagger files | Run `scripts/train_aspect_tagger.py` |

---

## Setup

Python packages are managed with [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/burakozenai/staywise.git
cd staywise
uv sync
uv run hf download Booking-com/accommodation-reviews train.csv val.csv --repo-type dataset --local-dir data/accommodation-reviews
```

Run scripts from the repo root:

```
uv run python scripts/gpu_check.py
uv run python scripts/train_tokenizer.py
```

Use the tokenizer from any notebook or script:

```python
from staywise import tokenizer as T

split, merges, vocab, eot_id = T.load_tokenizer("tokenizer/bpe_reviews_1256.json")
ids = T.encode("Great breakfast, noisy room.", split, merges)
print(ids, T.decode(ids, vocab))
```
