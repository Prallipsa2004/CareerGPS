"""Resource recommendation: courses, certifications and projects for a skill gap.

Score = 1.0 for an exact tag match on the descriptor name, otherwise TF-IDF cosine between the query
(descriptor name + synonyms) and each catalogue item's title + tags. Items below MIN_SCORE are dropped.
Deterministic search links are always returned so a gap never ends with nothing to click.
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

MIN_SCORE = 0.25
PER_TYPE = {"course": 2, "certification": 1, "project": 1}


def search_links(query: str) -> list[dict]:
    q = quote_plus(query)
    return [
        {"label": "Search Coursera", "url": f"https://www.coursera.org/search?query={q}"},
        {"label": "Search Khan Academy", "url": f"https://www.khanacademy.org/search?page_search_query={q}"},
        {"label": "Search YouTube tutorials", "url": f"https://www.youtube.com/results?search_query={q}+tutorial"},
    ]


class Recommender:
    def __init__(self, resources_path: str | Path, synonyms: dict[str, list[str]]):
        data = json.loads(Path(resources_path).read_text())
        self.items: list[dict] = data["items"]
        self.synonyms = synonyms
        docs = [f"{it['title']} {' '.join(it['tags'])}" for it in self.items]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.mat = self.vec.fit_transform(docs)
        self.tagsets = [set(t.lower() for t in it["tags"]) for it in self.items]

    def for_feature(self, key: str, name: str) -> dict:
        n = name.lower()
        syn = [s.lower() for s in self.synonyms.get(key, [])][:6]
        q = self.vec.transform([" ".join([name] + syn)])
        cos = (self.mat @ q.T).toarray().ravel()
        score = np.array([1.0 if n in tags else cos[i] for i, tags in enumerate(self.tagsets)])
        picks: list[dict] = []
        for typ, limit in PER_TYPE.items():
            idx = [i for i in np.argsort(-score) if self.items[i]["type"] == typ and score[i] >= MIN_SCORE][:limit]
            for i in idx:
                it = self.items[i]
                picks.append(
                    {"type": typ, "title": it["title"], "provider": it["provider"],
                     "url": it["url"] or None, "level": it["level"], "score": float(score[i])}
                )
        return {"resources": picks, "search": search_links(name)}
