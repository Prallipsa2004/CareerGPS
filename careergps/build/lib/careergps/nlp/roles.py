"""Role search model: free-text job title -> O*NET occupation (the one supervised model).

Features : word 1-2 gram TF-IDF  +  character 3-5 gram TF-IDF (typo tolerance), joined.
Classifier: LinearSVC (one-vs-rest linear hyperplane per occupation).
Serving   : decision_function scores -> top-k occupations.

Library refs: sklearn.feature_extraction.text.TfidfVectorizer, sklearn.svm.LinearSVC,
              sklearn.pipeline.FeatureUnion.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def flatten(texts: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """(title, code) pairs, lower-cased, exact duplicates removed (so a title cannot be in train and test)."""
    seen: dict[str, str] = {}
    for code, titles in texts.items():
        for t in titles:
            n = _norm(t)
            if n and n not in seen:
                seen[n] = code
    xs = list(seen.keys())
    return xs, [seen[x] for x in xs]


def make_pipeline(C: float = 1.0, char_range: tuple[int, int] = (3, 5), min_df: int = 1) -> Pipeline:
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=min_df)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=char_range, sublinear_tf=True, min_df=min_df)),
        ]
    )
    return Pipeline([("tfidf", feats), ("svc", LinearSVC(C=C))])


class RoleModel:
    def __init__(self, pipe: Pipeline):
        self.pipe = pipe
        self.classes: np.ndarray = pipe.named_steps["svc"].classes_

    @classmethod
    def train(cls, texts: dict[str, list[str]], C: float = 1.0) -> RoleModel:
        xs, ys = flatten(texts)
        pipe = make_pipeline(C=C)
        pipe.fit(xs, ys)
        return cls(pipe)

    def scores(self, queries: list[str]) -> np.ndarray:
        return self.pipe.decision_function([_norm(q) for q in queries])

    def top_k(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        s = self.scores([query])[0]
        idx = np.argsort(-s)[:k]
        return [(str(self.classes[i]), float(s[i])) for i in idx]

    def save(self, path: Path) -> None:
        joblib.dump(self.pipe, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> RoleModel:
        return cls(joblib.load(path))
