"""Layer 4: response strategy selection. Hedge when unsure, gate directive moves, respect autonomy."""
import re
from dataclasses import dataclass, field
import numpy as np
from .schema import *
from .calibration import entropy_norm

ADVICE_ASK = re.compile(r"\b(what should i do|any advice|how do i|how can i|what would you do|i need a plan|some advice)\b", re.I)


@dataclass
class PolicyConfig:
    alpha: float = 0.5               # weight of learned strategy head vs need-compatibility utility
    tau_entropy: float = 0.80        # normalised need-entropy above which we hedge
    directive_p: float = 0.60        # P(advice)+P(problem_solving) needed to allow a directive move unprompted
    min_turn_directive: int = 3      # ...and not before this many context turns (acknowledge first)


@dataclass
class Decision:
    strategy: str
    hedged: bool
    reason: str
    scores: dict = field(default_factory=dict)


def select_strategy(need_p, strat_p, turn_idx, last_user_text, cfg: PolicyConfig = PolicyConfig()) -> Decision:
    need_p, strat_p = np.asarray(need_p), np.asarray(strat_p)
    util = need_p @ COMPAT                                    # expected need-alignment of each strategy
    score = cfg.alpha * strat_p + (1 - cfg.alpha) * util / util.max()
    p_dir = need_p[NEED_I["advice"]] + need_p[NEED_I["problem_solving"]]
    asked = bool(ADVICE_ASK.search(last_user_text or ""))
    allow_dir = (asked and p_dir >= 0.3) or (p_dir >= cfg.directive_p and turn_idx >= cfg.min_turn_directive)
    for s in DIRECTIVE:
        if not allow_dir: score[STRAT_I[s]] = -np.inf         # autonomy (R): no unrequested directives
    ent = entropy_norm(need_p)
    if ent > cfg.tau_entropy:
        return Decision(FALLBACK_STRATEGY, True, f"need entropy {ent:.2f} > {cfg.tau_entropy}: acknowledge, then invite")
    best = STRATEGIES[int(np.argmax(score))]
    return Decision(best, False, "directive allowed" if allow_dir else "directive gated", dict(zip(STRATEGIES, score.round(3))))
