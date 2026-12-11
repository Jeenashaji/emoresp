"""Response quality  Q = f(A, T, C, N, R), as a *measurable, learnable* object.

A  emotional acknowledgement   T  timing/appropriateness   C  contextual understanding
N  need alignment              R  respect for autonomy
Component scorers below are transparent heuristics (swap in learned/LLM scorers later).
f is a weighted geometric mean with learned non-negative weights, fit to human ratings:
a near-zero component (e.g. R after a pushy "you should") cannot be averaged away.
"""
import re
import numpy as np, torch, torch.nn as nn
from scipy.stats import spearmanr
from .schema import *
from .policy import ADVICE_ASK

COMP = ["A", "T", "C", "N", "R"]
ACK = re.compile(r"\b(sounds|hear|i'm glad|that must|i'm sorry|feel|heavy|matters|wonderful|congratulations|earned|achievement|i'm here|listening)\b", re.I)
DIRECT = re.compile(r"\b(you should|you need to|you must|just (do|say|tell|stop)|you have to)\b", re.I)
IMPOSE = re.compile(r"\b(you clearly|you obviously|you must be feeling|you are just|what you really)\b", re.I)
SOFTEN = re.compile(r"\b(if you want|would you like|no pressure|only if|take your time|no rush)\b", re.I)
STOP = set("the a an and or but to of in on is it that this i you my me was for with so be are".split())


def _words(t): return {w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP}


def components(context, response, strategy, turn_idx, emotion_p, need_p) -> np.ndarray:
    last_user = next((t for s, t in reversed(context) if s == "user"), "")
    intensity = float(np.max(np.asarray(emotion_p)[[i for i, e in enumerate(EMOTIONS) if e != "neutral"]]))
    A = min(1.0, 0.25 + 0.5 * len(ACK.findall(response)) / 1.0) * (0.6 + 0.4 * intensity)
    early_directive = strategy in DIRECTIVE and turn_idx < 3
    prior_bot = any(s == "bot" for s, _ in context)
    T = 1.0 - 0.6 * early_directive - 0.2 * (not prior_bot and strategy in DIRECTIVE) - 0.2 * (len(response.split()) > 60)
    ov = len(_words(last_user) & _words(response)) / max(1, min(len(_words(last_user)), len(_words(response))))
    C = float(min(1.0, 0.4 + ov))                # placeholder: replace with embedding/NLI coherence
    Nn = float(np.asarray(need_p) @ COMPAT[:, STRAT_I[strategy]])
    # Autonomy is violated by *unsolicited* direction, not by advice the person asked for.
    p_dir = float(np.asarray(need_p)[NEED_I["advice"]] + np.asarray(need_p)[NEED_I["problem_solving"]])
    solicited = max(p_dir, float(bool(ADVICE_ASK.search(last_user))))
    R = 1.0 - 0.45 * len(DIRECT.findall(response)) * (1 - solicited) - 0.4 * len(IMPOSE.findall(response)) \
        - 0.25 * max(0, response.count("?") - 1) + 0.15 * bool(SOFTEN.search(response))
    return np.clip([A, T, C, Nn, R], 0.02, 1.0)


class GeoQuality(nn.Module):
    """Q = prod_i x_i^{w_i/sum w}, w >= 0 learned. Q in [0,1]; any x_i -> 0 drives Q -> 0."""
    def __init__(self):
        super().__init__(); self.raw = nn.Parameter(torch.zeros(len(COMP)))
        self.scale, self.bias = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))   # map Q onto the rating scale
    @property
    def w(self): return nn.functional.softplus(self.raw)
    def forward(self, x):
        w = self.w; return torch.exp((w * torch.log(x.clamp(1e-3))).sum(-1) / w.sum())


def fit_quality(X, y, epochs=800, lr=0.05):
    m = GeoQuality(); opt = torch.optim.Adam(m.parameters(), lr=lr)
    X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad(); loss = ((nn.functional.softplus(m.scale) * m(X) + m.bias - y) ** 2).mean(); loss.backward(); opt.step()
    return m


def evaluate_quality(m, X, y):
    """Spearman of Q with human ratings vs single-component baselines (does the *composition* help?)."""
    with torch.no_grad(): q = m(torch.tensor(X, dtype=torch.float32)).numpy()
    res = {"Q": float(spearmanr(q, y)[0])}
    for i, c in enumerate(COMP): res[f"only_{c}"] = float(spearmanr(X[:, i], y)[0])
    res["arith_mean"] = float(spearmanr(X.mean(1), y)[0])
    return res
