from __future__ import annotations

import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from careergps.constants import SIGMA_BY_SOURCE
from careergps.engine.profile import Profile
from careergps.store import Store

MAX_CHARS = 50_000
TOP_ROLES = 8
SOFTMAX_T = 0.05
TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*")
MAX_NGRAM = 4

_STUDENT = re.compile(r"\b(student|intern|internship|fresher|fresh graduate|undergraduate|final[- ]year|b\.?\s?tech|b\.?\s?sc)\b", re.I)
_SENIOR = re.compile(
    r"\b(senior|principal|director|head of|chief|vice president|team lead|tech lead|"
    r"(?:engineering|general|operations|project|product|program|sales|account) manager)\b",
    re.I,
)
_YEARS = re.compile(r"(\d{1,2})\s*\+?\s*(?:years|yrs)\b", re.I)


def seniority_alpha(text: str) -> float:
    years = [int(m.group(1)) for m in _YEARS.finditer(text) if int(m.group(1)) <= 45]
    if years:
        y = max(years)
        alpha = 0.55 if y <= 1 else 0.70 if y <= 3 else 0.80 if y <= 9 else 0.90
    elif _STUDENT.search(text):
        alpha = 0.55
    else:
        alpha = 0.65
    if _SENIOR.search(text) and not (_STUDENT.search(text) and not years):
        alpha = max(alpha, 0.85)
    return alpha


def _tokens(text: str) -> list[str]:
    return [t.rstrip(".-") for t in TOKEN_RE.findall(text)]


class ResumeInferer:
    def __init__(self, store: Store, texts: dict[str, list[str]], synonyms: dict[str, list[str]]):
        self.store = store
        docs = [" ".join(texts.get(c, [])) + " " + store.descriptions[i] for i, c in enumerate(store.codes)]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.job_mat = self.vec.fit_transform(docs)
        used = ((store.R * store.W) > 0.15).sum(axis=0)
        self.rarity = np.log((store.n_jobs + 1) / (1 + used)).astype(np.float32)

        self.tool_index: dict[tuple[str, ...], str] = {}
        for name in store.tools:
            toks = tuple(t.lower() for t in _tokens(name))
            joined = "".join(toks)
            if not toks or len(toks) > MAX_NGRAM:
                continue
            if len(joined) <= 2 and not any(ch in joined for ch in "#+"):
                continue
            self.tool_index.setdefault(toks, name)
        for name in store.tools:
            raw = _tokens(name)
            if len(raw) < 2:
                continue
            for t in raw[1:]:
                if t.isupper() and 2 <= len(t) <= 6 and t.isalpha():
                    self.tool_index.setdefault((t.lower(),), name)

        self.kw: dict[int, re.Pattern] = {}
        for i in range(store.n_level):
            key, name = store.feat_keys[i], store.feat_name[i]
            phrases = {name.lower()} | {s.lower() for s in synonyms.get(key, [])}
            phrases = sorted((p for p in phrases if len(p) >= 2), key=len, reverse=True)
            self.kw[i] = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in phrases) + r")(?![a-z0-9])")

    def find_tools(self, text: str) -> Counter:
        raw = _tokens(text)
        low = [t.lower() for t in raw]
        found: Counter = Counter()
        n = len(low)
        for i in range(n):
            for k in range(1, MAX_NGRAM + 1):
                if i + k > n:
                    break
                name = self.tool_index.get(tuple(low[i : i + k]))
                if name is None:
                    continue
                if k == 1 and not (raw[i][0].isupper() or raw[i] == name or any(c in raw[i] for c in "#+.0123456789")):
                    continue
                found[name] += 1
        return found

    def role_scores(self, text: str) -> np.ndarray:
        q = self.vec.transform([text])
        return (self.job_mat @ q.T).toarray().ravel()

    def evidence_scores(self, evidence: np.ndarray) -> np.ndarray:
        mass = self.store.R * self.store.W
        weighted = evidence * self.rarity
        norm = np.linalg.norm(mass, axis=1) * np.linalg.norm(weighted)
        return np.where(norm > 0, (mass @ weighted) / np.maximum(norm, 1e-9), 0.0)

    def infer(self, text: str) -> dict:
        text = text[:MAX_CHARS]
        st = self.store
        profile = Profile.blank(st)
        low = text.lower()
        alpha = seniority_alpha(text)

        evidence = np.zeros(st.n_features, dtype=np.float32)
        keyword_levels: dict[int, float] = {}
        for i, pat in self.kw.items():
            if st.feat_kind[i] == "ability":
                continue
            c = len(pat.findall(low))
            if c:
                keyword_levels[i] = min(0.9, 0.5 + 0.1 * min(c, 3))
                evidence[i] = 1.0
        found = self.find_tools(text)
        tool_levels: dict[int, float] = {}
        extras = []
        for name, c in found.most_common():
            key = f"tool:{name}"
            if key in st.feat_idx:
                i = st.feat_idx[key]
                tool_levels[i] = 0.8 if c >= 3 else 0.5
                evidence[i] = 1.0
            else:
                extras.append({"name": name, "mentions": c})

        text_sim = self.role_scores(text)
        combined = text_sim / max(text_sim.max(), 1e-9)
        if evidence.any():
            ev = self.evidence_scores(evidence)
            combined = 0.5 * combined + 0.5 * ev / max(ev.max(), 1e-9)
        order = np.argsort(-combined)[:TOP_ROLES]
        top_roles = [{"code": st.codes[j], "title": st.titles[j], "score": float(combined[j])} for j in order[:5]]

        role_n = 0
        if text_sim.max() > 0.02:
            logits = combined[order] / SOFTMAX_T
            pi = np.exp(logits - logits.max())
            pi /= pi.sum()
            est = (pi[:, None] * st.R[order]).sum(axis=0)
            for i in range(st.n_level):
                if st.W[order, i].max() <= 0 or est[i] <= 0:
                    continue
                a = max(alpha, 0.70) if st.feat_kind[i] == "ability" else alpha
                profile.level[i] = np.float32(min(1.0, a * est[i]))
                profile.sigma[i] = SIGMA_BY_SOURCE["resume-role"]
                profile.source[i] = "resume-role"
                role_n += 1

        for i, lvl in keyword_levels.items():
            if lvl >= profile.level[i] or profile.source[i] == "unassessed":
                profile.level[i] = np.float32(lvl)
                profile.sigma[i] = SIGMA_BY_SOURCE["resume-keyword"]
                profile.source[i] = "resume-keyword"
        for i, lvl in tool_levels.items():
            profile.level[i] = np.float32(lvl)
            profile.sigma[i] = SIGMA_BY_SOURCE["resume-tool"]
            profile.source[i] = "resume-tool"

        return {
            "profile": profile,
            "top_roles": top_roles,
            "extra_tools": extras[:15],
            "alpha": alpha,
            "evidence": {"tools": len(tool_levels), "keywords": len(keyword_levels), "role_inferred": role_n},
        }
