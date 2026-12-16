"""Train both aspect taggers on Claude's 3,000 labelled texts and save them to models/.

Step 1: hold out 556 texts (whole hotels) -> validation macro F1 for both models.
Step 2: refit both on all 3,000 texts -> save. Run from the repo root:
    uv run python scripts/train_aspect_tagger.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from staywise import aspects as A

ROOT = Path(__file__).resolve().parents[1]
lab = pd.read_csv(ROOT / "data/labels/train_labels_claude.csv", keep_default_na=False)

# Step 1: same hotel-grouped split as the notebook -> 2,444 train / 556 validation texts
splitter = GroupShuffleSplit(n_splits=1, test_size=500, random_state=0)
tr_idx, va_idx = next(splitter.split(lab, groups=lab["accommodation_id"]))
tr, va = lab.iloc[tr_idx], lab.iloc[va_idx]
Y_va = va[A.ASPECTS].values

tfidf = A.fit_tfidf_lr(tr["text"].tolist(), tr[A.ASPECTS].values)
neural, itos = A.fit_tagger(tr["text"].tolist(), tr[A.ASPECTS].values)
print("validation macro F1 | TF-IDF + LR:", round(A.macro_f1(Y_va, A.tfidf_lr_proba(tfidf, va["text"].tolist())), 3),
      "| neural:", round(A.macro_f1(Y_va, A.tagger_proba(neural, itos, va["text"].tolist())), 3))

# Step 2: refit on all 3,000 texts and save
texts, Y = lab["text"].tolist(), lab[A.ASPECTS].values
(ROOT / "models").mkdir(exist_ok=True)
A.save_tfidf_lr(A.fit_tfidf_lr(texts, Y), ROOT / "models/aspect_tfidf_lr_v1.joblib")
neural_all, itos_all = A.fit_tagger(texts, Y)
A.save_tagger(neural_all, itos_all, ROOT / "models/aspect_neural_v1.pt")
print("saved:", sorted(p.name for p in (ROOT / "models").iterdir()))
