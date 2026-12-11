import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
from emoresp.data import make_synthetic, split_by_dialogue, Collator
from emoresp.train import TrainConfig, train
from emoresp.policy import select_strategy
from emoresp.quality import components
from emoresp.schema import *


def test_split_has_no_dialogue_leakage():
    tr, va, te = split_by_dialogue(make_synthetic(200))
    ids = [{e.dialogue_id for e in s} for s in (tr, va, te)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_context_is_required_to_solve_ambiguous_turns():
    ex = make_synthetic(900); tr, va, te = split_by_dialogue(ex)
    m1, _ = train(TrainConfig(epochs=8), tr, va, Collator(max_turns=1), log=lambda *_: None)
    m4, _ = train(TrainConfig(epochs=8), tr, va, Collator(max_turns=4), log=lambda *_: None)
    from emoresp.inference import predict
    def f1(m, c):
        from sklearn.metrics import f1_score
        R = predict(m, te, c); k = R["need_mask"] > 0
        amb = np.array([len(e.context[-1][1].split()) <= 4 for e in te]) & k
        return f1_score(R["need_t"][amb].argmax(1), R["need"][amb].argmax(1), average="macro", zero_division=0)
    assert f1(m4, Collator(max_turns=4)) > f1(m1, Collator(max_turns=1)) + 0.2


def test_policy_gates_unrequested_advice_and_hedges():
    need = np.full(N, 0.02); need[NEED_I["advice"]] = 0.9; need /= need.sum()
    strat = np.full(S, 1 / S); strat[STRAT_I["suggest"]] = 0.9; strat /= strat.sum()
    assert select_strategy(need, strat, 1, "I had a rough day").strategy not in DIRECTIVE        # too early, not asked
    assert select_strategy(need, strat, 1, "What should I do?").strategy in DIRECTIVE            # explicitly asked
    assert select_strategy(np.full(N, 1 / N), strat, 5, "hm").hedged                              # max entropy -> hedge


def test_pushy_reply_scores_low_on_autonomy_unless_requested():
    ctx = [("user", "I feel lost.")]; emo = np.ones(E) * 0.5
    pushy = "You should just quit and tell them."
    unsolicited = components(ctx, pushy, "suggest", 1, emo, np.eye(N)[NEED_I["listening"]])[4]
    solicited = components(ctx, pushy, "suggest", 1, emo, np.eye(N)[NEED_I["advice"]])[4]
    assert unsolicited < solicited
