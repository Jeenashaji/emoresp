"""Evaluation: task metrics, calibration, selective prediction, context ablation, policy behaviour."""
from dataclasses import replace
import numpy as np
from sklearn.metrics import f1_score, average_precision_score
from .schema import *
from .calibration import softmax, ece, brier, entropy_norm, mutual_information
from .inference import predict
from .policy import select_strategy, PolicyConfig


def _need_f1(R, probs=None, mask=None):
    m = R["need_mask"] > 0 if mask is None else (R["need_mask"] > 0) & mask
    p = softmax(R["need"]) if probs is None else probs
    return float(f1_score(R["need_t"][m].argmax(1), p[m].argmax(1), average="macro", zero_division=0)) if m.any() else float("nan")


def risk_coverage(probs, y, unc):
    order = np.argsort(unc); correct = (probs.argmax(1) == y)[order]
    cov = {c: float(correct[: max(1, int(c * len(y)))].mean()) for c in (0.5, 0.7, 0.9, 1.0)}
    aurc = float((1 - np.cumsum(correct) / np.arange(1, len(y) + 1)).mean())
    return {"acc_at_coverage": cov, "aurc": aurc}


def evaluate_all(model, collator, val, test, device="cpu", policy_cfg=PolicyConfig(), mc_samples=20):
    from .calibration import fit_temperature
    Rv, Rt = predict(model, val, collator, device), predict(model, test, collator, device, mc_samples=mc_samples)
    rep = {}
    # --- task metrics
    me = Rt["emo_mask"] > 0
    rep["emotion"] = {"macro_f1@0.5": float(f1_score(Rt["emo"][me], (1 / (1 + np.exp(-Rt["emotion"][me])) > 0.5).astype(int), average="macro", zero_division=0)),
                      "mAP": float(average_precision_score(Rt["emo"][me], Rt["emotion"][me], average="macro"))}
    mn = Rt["need_mask"] > 0; yn = Rt["need_t"].argmax(1)
    mv = Rv["need_mask"] > 0
    T = fit_temperature(Rv["need"][mv], Rv["need_t"][mv].argmax(1))
    p_raw, p_cal = softmax(Rt["need"]), softmax(Rt["need"] / T)
    rep["need"] = {"macro_f1": _need_f1(Rt), "majority_f1": float(f1_score(yn[mn], np.full(mn.sum(), np.bincount(yn[mn]).argmax()), average="macro", zero_division=0)),
                   "temperature": T, "ece_raw": ece(p_raw[mn], yn[mn]), "ece_cal": ece(p_cal[mn], yn[mn]),
                   "brier_cal": brier(p_cal[mn], yn[mn]), "nll_cal": float(-np.log(p_cal[mn][np.arange(mn.sum()), yn[mn]] + 1e-9).mean())}
    ms = Rt["strat"] != -100
    rep["strategy"] = {"macro_f1": float(f1_score(Rt["strat"][ms], Rt["strategy"][ms].argmax(1), average="macro", zero_division=0)),
                       "acc": float((Rt["strategy"][ms].argmax(1) == Rt["strat"][ms]).mean())}
    # --- uncertainty: does predictive entropy / epistemic MI tell us when we're wrong?
    ent, mi = entropy_norm(p_cal), mutual_information(Rt["need_mc"])
    rep["selective_prediction"] = {"entropy": risk_coverage(p_cal[mn], yn[mn], ent[mn]), "mc_dropout_MI": risk_coverage(p_cal[mn], yn[mn], mi[mn]),
                                   "random_acc": float((p_cal[mn].argmax(1) == yn[mn]).mean())}
    # --- does context matter? same trained model, context truncated at test time; + ambiguous-last-turn subgroup
    last_len = np.array([len(e.context[-1][1].split()) for e in test]); amb = last_len <= 4
    rep["context_ablation_need_f1"] = {}
    for k in (1, 2, collator.max_turns):
        Rk = predict(model, test, replace(collator, max_turns=k), device)
        rep["context_ablation_need_f1"][f"last_{k}_turns"] = {"all": _need_f1(Rk), "ambiguous_last_turn(<=4 words)": _need_f1(Rk, mask=amb)}
    # --- policy behaviour: argmax strategy head vs full policy (gating + hedging)
    sp, pol = softmax(Rt["strategy"]), {"argmax": [], "policy": []}
    hedged = []
    for i, e in enumerate(test):
        if not mn[i]: continue
        gold = NEEDS[yn[i]]
        d = select_strategy(p_cal[i], sp[i], e.turn_idx, e.context[-1][1], policy_cfg)
        a = STRATEGIES[int(sp[i].argmax())]
        pol["argmax"].append((gold, a, False)); pol["policy"].append((gold, d.strategy, d.hedged)); hedged.append(d.hedged)
    def summ(rows):
        nondir = [r for r in rows if r[0] in ("acknowledgement", "listening", "reflection", "celebration")]
        dirn = [r for r in rows if r[0] in ("advice", "problem_solving")]
        return {"premature_directive_rate": float(np.mean([r[1] in DIRECTIVE for r in nondir])) if nondir else None,
                "missed_help_rate": float(np.mean([r[1] not in DIRECTIVE and not r[2] for r in dirn])) if dirn else None,
                "mean_need_alignment": float(np.mean([COMPAT[NEED_I[r[0]], STRAT_I[r[1]]] if r[1] in STRAT_I else 0.5 for r in rows])),
                "hedge_rate": float(np.mean([r[2] for r in rows]))}
    rep["policy"] = {k: summ(v) for k, v in pol.items()}
    rep["_cache"] = {"temperature": T}
    return rep, Rt, p_cal
