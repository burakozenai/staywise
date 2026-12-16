"""StayWise aspect tagger: tag one review text (liked or disliked part) with 9 aspects.

Multi-label: a text can have 0, 1 or several aspects. Two models with the same interface:
  - TF-IDF + logistic regression (one yes/no model per aspect)  -> tagger v1 candidate
  - neural: learned word embeddings -> masked mean -> MLP -> 9 logits
Each model gives a probability matrix P of shape (n_texts, 9); to_aspects(P) turns it into aspect names.
"""
import re
from collections import Counter

import joblib
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ASPECTS = ["location", "staff", "food_breakfast", "cleanliness", "bed_sleep",
           "bathroom", "noise", "value", "room"]
MAXLEN = 64        # neural model reads at most 64 words per text
THRESHOLD = 0.5    # probability >= 0.5 -> aspect is present


# ---------------- shared helpers ----------------
def to_aspects(P, threshold=THRESHOLD):
    """Probability matrix (n_texts, 9) -> one list of aspect names per text."""
    return [[a for a, p in zip(ASPECTS, row) if p >= threshold] for row in P]


def macro_f1(Y, P, threshold=THRESHOLD):
    """Average of the 9 per-aspect F1 scores. Y = true 0/1 matrix, P = probabilities."""
    return f1_score(Y, (P >= threshold).astype(int), average="macro", zero_division=0)


# ---------------- model 1: TF-IDF + logistic regression ----------------
def fit_tfidf_lr(texts, Y):
    """Fit vectorizer + 9 balanced logistic regressions as ONE object (a Pipeline)."""
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced")),
    )
    model.fit(texts, Y)
    return model


def tfidf_lr_proba(model, texts):
    return model.predict_proba(texts)


def save_tfidf_lr(model, path):
    joblib.dump(model, path)


def load_tfidf_lr(path):
    return joblib.load(path)


# ---------------- model 2: neural tagger ----------------
def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def build_vocab(texts, min_count=2):
    """itos = id -> word list. Id 0 = padding, id 1 = unknown word."""
    counts = Counter(w for t in texts for w in tokenize(t))
    return ["<pad>", "<unk>"] + [w for w, c in counts.items() if c >= min_count]


def encode(texts, stoi, maxlen=MAXLEN):
    """Texts -> LongTensor (n_texts, maxlen) of word ids, padded with 0."""
    ids = torch.zeros(len(texts), maxlen, dtype=torch.long)
    for i, t in enumerate(texts):
        seq = [stoi.get(w, 1) for w in tokenize(t)][:maxlen]
        if seq:
            ids[i, :len(seq)] = torch.tensor(seq)
    return ids


class AspectTagger(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=128, n_aspects=9, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_aspects),
        )

    def forward(self, ids):
        mask = (ids != 0).float().unsqueeze(-1)
        vecs = self.emb(ids)
        text_vec = (vecs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.mlp(text_vec)


def fit_tagger(texts, Y, epochs=30, lr=3e-3, weight_decay=1e-4, batch_size=64, seed=0):
    """Build vocab from these texts, train AspectTagger with pos_weight. Returns (model, itos)."""
    torch.manual_seed(seed)
    itos = build_vocab(texts)
    stoi = {w: i for i, w in enumerate(itos)}
    X = encode(texts, stoi)
    Yt = torch.tensor(Y, dtype=torch.float32)

    n_yes = Yt.sum(dim=0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(Yt) - n_yes) / n_yes)
    model = AspectTagger(len(itos))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(X, Yt), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    model.eval()
    return model, itos


def tagger_proba(model, itos, texts):
    stoi = {w: i for i, w in enumerate(itos)}
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(encode(texts, stoi))).numpy()


def save_tagger(model, itos, path):
    """Save the learned numbers + everything needed to rebuild the model around them."""
    torch.save({"state_dict": model.state_dict(), "itos": itos}, path)


def load_tagger(path):
    ckpt = torch.load(path, weights_only=True)
    model = AspectTagger(len(ckpt["itos"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["itos"]
