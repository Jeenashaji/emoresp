"""End-to-end experiment:  python run.py --source synthetic   |   --source esconv --esconv_path ESConv.json
   Default paths point into ./data (see data/README.md). Combine sources with '+': --source esconv+empathetic+goemotions"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import numpy as np
from sklearn.metrics import f1_score
from emoresp.data import *
from emoresp.train import TrainConfig, train
from emoresp.evaluate import evaluate_all
from emoresp.calibration import softmax
from emoresp.quality import components, fit_quality, evaluate_quality, COMP
from emoresp.schema import *


def load(args):
    ex = []
    for s in args.source.split("+"):
        if s == "synthetic": ex += make_synthetic(args.n_synthetic, args.seed)
        elif s == "esconv": ex += load_esconv(args.esconv_path)          # <-- the only placeholder
        elif s == "empathetic": ex += load_empathetic(args.ed_path)      # <-- the only placeholder
        elif s == "goemotions": ex += load_goemotions(args.go_path)
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic"); ap.add_argument("--esconv_path", default="data/esconv/ESConv.json")
    ap.add_argument("--ed_path", default="data/empathetic_dialogues")      # folder with train/valid/test.csv (or one csv)
    ap.add_argument("--go_path", default="data/goemotions")                # folder with *.tsv + emotions.txt
    ap.add_argument("--n_synthetic", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder", default="bow", choices=["bow", "hf"]); ap.add_argument("--max_turns", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--device", default="cpu"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True, parents=True)

    tr, va, te = split_by_dialogue(load(a), a.seed)
    print(f"dialogues split -> train {len(tr)} / val {len(va)} / test {len(te)} examples")
    col = Collator(mode=a.encoder, max_turns=a.max_turns)
    cfg = TrainConfig(encoder=a.encoder, epochs=a.epochs, seed=a.seed)
    model, hist = train(cfg, tr, va, col, a.device)
    rep, Rt, p_need = evaluate_all(model, col, va, te, a.device)

    # --- Q = f(A,T,C,N,R): fit on half of the rated test dialogues, evaluate on the other half
    rated = [(i, e) for i, e in enumerate(te) if e.feedback is not None and e.response]
    if len(rated) > 40:
        from emoresp.calibration import softmax as sm
        pe = 1 / (1 + np.exp(-Rt["emotion"]))
        X = np.array([components(e.context, e.response, STRATEGIES[e.strategy], e.turn_idx, pe[i], p_need[i]) for i, e in rated])
        y = np.array([e.feedback for _, e in rated]); ids = sorted({e.dialogue_id for _, e in rated})
        half = set(ids[: len(ids) // 2]); fit = np.array([e.dialogue_id in half for _, e in rated])
        q = fit_quality(X[fit], y[fit])
        rep["quality_Q"] = {"learned_weights": dict(zip(COMP, q.w.detach().numpy().round(3).tolist())),
                            "heldout_spearman_vs_human": evaluate_quality(q, X[~fit], y[~fit])}
    rep.pop("_cache", None); rep["train_history"] = hist
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    print(json.dumps({k: v for k, v in rep.items() if k != "train_history"}, indent=2, default=float))


if __name__ == "__main__":
    main()
