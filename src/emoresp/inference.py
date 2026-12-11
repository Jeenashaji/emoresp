import numpy as np, torch
from torch.utils.data import DataLoader
from .data import to_device
from .calibration import softmax


def _enable_dropout(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout): m.train()


@torch.no_grad()
def predict(model, examples, collator, device="cpu", bs=256, mc_samples=0):
    """Returns logits + targets as numpy. With mc_samples>0 also MC-dropout need probabilities (T,n,N)."""
    model.to(device).eval()
    dl = DataLoader(examples, batch_size=bs, shuffle=False, collate_fn=collator)
    R = {k: [] for k in ["emotion", "need", "strategy", "emo", "emo_mask", "need_t", "need_mask", "strat", "fb"]}
    for b in dl:
        b = to_device(b, device); o = model(b)
        for k in ("emotion", "need", "strategy"): R[k].append(o[k].cpu().numpy())
        R["emo"].append(b["emo"].cpu().numpy()); R["emo_mask"].append(b["emo_mask"].cpu().numpy())
        R["need_t"].append(b["need"].cpu().numpy()); R["need_mask"].append(b["need_mask"].cpu().numpy())
        R["strat"].append(b["strat"].cpu().numpy()); R["fb"].append(b["fb"].cpu().numpy())
    R = {k: np.concatenate(v) for k, v in R.items()}
    if mc_samples:
        _enable_dropout(model); samples = []
        for _ in range(mc_samples):
            samples.append(np.concatenate([softmax(model(to_device(b, device))["need"].cpu().numpy())
                                           for b in DataLoader(examples, batch_size=bs, collate_fn=collator)]))
        R["need_mc"] = np.stack(samples); model.eval()
    return R
