import copy, random
from dataclasses import dataclass, asdict
import numpy as np, torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, average_precision_score
from .data import to_device
from .model import EmoRespModel, multitask_loss
from .inference import predict


@dataclass
class TrainConfig:
    encoder: str = "bow"
    hidden: int = 128
    dropout: float = 0.2
    lr: float = 2e-3
    weight_decay: float = 1e-4
    epochs: int = 12
    batch_size: int = 64
    patience: int = 4
    loss_w: tuple = (1.0, 1.0, 1.0)
    seed: int = 0
    hf_name: str = "distilroberta-base"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def train(cfg: TrainConfig, train_ex, val_ex, collator, device="cpu", log=print):
    set_seed(cfg.seed)
    model = EmoRespModel(cfg.encoder, cfg.hidden, cfg.dropout, cfg.hf_name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    dl = DataLoader(train_ex, batch_size=cfg.batch_size, shuffle=True, collate_fn=collator)
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(cfg.epochs):
        model.train(); tot = 0.0
        for b in dl:
            b = to_device(b, device); loss, parts = multitask_loss(model(b), b, cfg.loss_w)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(b["strat"])
        R = predict(model, val_ex, collator, device)
        m = R["need_mask"] > 0
        f1n = f1_score(R["need_t"][m].argmax(1), R["need"][m].argmax(1), average="macro", zero_division=0) if m.any() else 0
        ms = R["strat"] != -100
        f1s = f1_score(R["strat"][ms], R["strategy"][ms].argmax(1), average="macro", zero_division=0) if ms.any() else 0
        me = R["emo_mask"] > 0
        pos = R["emo"][me].sum(0) > 0
        mapv = average_precision_score(R["emo"][me][:, pos], R["emotion"][me][:, pos], average="macro") if me.any() else 0
        score = f1n + f1s + mapv                            # early-stop on val metrics of ALL heads, not loss
        hist.append(dict(epoch=ep, train_loss=tot / len(train_ex), val_need_f1=f1n, val_strategy_f1=f1s, val_emotion_mAP=mapv))
        log(f"epoch {ep:02d} loss {tot/len(train_ex):.4f} | val need-F1 {f1n:.3f} strategy-F1 {f1s:.3f} emotion-mAP {mapv:.3f}")
        if score > best: best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience: break
    model.load_state_dict(best_state)
    return model, hist
