"""Uncertainty modelling (layer: 'avoid assuming one obvious interpretation')."""
import numpy as np, torch


def softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True); e = np.exp(x); return e / e.sum(axis, keepdims=True)


def entropy_norm(p):
    """Normalised predictive entropy in [0,1]; 1 = maximally unsure which need applies."""
    p = np.clip(p, 1e-9, 1); return -(p * np.log(p)).sum(-1) / np.log(p.shape[-1])


def ece(probs, labels, n_bins=10):
    conf, pred = probs.max(-1), probs.argmax(-1); acc = (pred == labels).astype(float)
    bins, tot = np.linspace(0, 1, n_bins + 1), 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): tot += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(tot)


def brier(probs, labels):
    oh = np.eye(probs.shape[-1])[labels]; return float(((probs - oh) ** 2).sum(-1).mean())


def fit_temperature(logits, labels):
    """Post-hoc temperature scaling on the validation set (Guo et al., 2017)."""
    lg, y = torch.tensor(logits, dtype=torch.float32), torch.tensor(labels)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(lg / logT.exp(), y); loss.backward(); return loss
    opt.step(closure)
    return float(logT.exp().detach())


def mutual_information(mc_probs):
    """mc_probs: (T, n, K). Epistemic part of uncertainty = H[mean p] - mean H[p]."""
    m = mc_probs.mean(0); H = lambda p: -(np.clip(p, 1e-9, 1) * np.log(np.clip(p, 1e-9, 1))).sum(-1)
    return H(m) - H(mc_probs).mean(0)
