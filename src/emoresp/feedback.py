"""Layer 5: human feedback. Rating schema, logging, inter-rater agreement, and conversion to a training target."""
import json, time, itertools
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List
import numpy as np
from sklearn.metrics import cohen_kappa_score

RATING_FIELDS = ["heard", "appropriate", "room_to_continue", "autonomy", "naturalness"]   # 1..5 Likert


@dataclass
class FeedbackRecord:
    item_id: str                 # dialogue_id:turn_idx
    rater_id: str
    strategy: str
    response: str
    heard: int                   # "I felt heard"
    appropriate: int             # "the response suited the moment"
    room_to_continue: int        # "I felt free to carry on (or stop)"
    autonomy: int                # "it didn't push me or tell me what I feel"
    naturalness: int
    timestamp: float = 0.0


def append_feedback(path, rec: FeedbackRecord):
    rec.timestamp = rec.timestamp or time.time()
    with open(path, "a", encoding="utf-8") as f: f.write(json.dumps(asdict(rec)) + "\n")


def load_feedback(path) -> List[FeedbackRecord]:
    return [FeedbackRecord(**json.loads(l)) for l in Path(path).read_text().splitlines() if l.strip()]


def agreement(records: List[FeedbackRecord], field: str) -> float:
    """Mean pairwise quadratic-weighted Cohen's kappa over raters on shared items. Report it; if it is
    low, 'felt heard' is too subjective to be a stable target and you need to say so."""
    by = {}
    for r in records: by.setdefault(r.rater_id, {})[r.item_id] = getattr(r, field)
    ks = []
    for a, b in itertools.combinations(by, 2):
        common = sorted(set(by[a]) & set(by[b]))
        if len(common) >= 5: ks.append(cohen_kappa_score([by[a][i] for i in common], [by[b][i] for i in common], weights="quadratic"))
    return float(np.mean(ks)) if ks else float("nan")


def to_target(rec: FeedbackRecord) -> float:
    """Composite human target in [0,1]. Weights are a design choice: justify/ablate them."""
    v = np.array([rec.heard, rec.appropriate, rec.room_to_continue, rec.autonomy])
    return float(((v - 1) / 4).mean())
