"""Layers 1-3 of the architecture: context encoder -> emotion head -> need head -> strategy head.

The strategy head is conditioned on the *probabilities* of emotion and need, mirroring the
pipeline "context -> emotion -> need -> strategy" while staying end-to-end trainable.
Dropout is kept in the heads so MC-dropout gives an epistemic-uncertainty estimate.
"""
import torch, torch.nn as nn
from .schema import E, N, S


class BowEncoder(nn.Module):
    """Hashed bag-of-n-grams per turn + speaker embedding, GRU over the turn sequence.
    Needs no downloads; used for smoke tests, ablations and CPU baselines."""
    def __init__(self, buckets=2 ** 15, dim=128, hidden=128, dropout=0.2):
        super().__init__()
        self.emb = nn.EmbeddingBag(buckets, dim, mode="mean", padding_idx=0)
        self.spk = nn.Embedding(3, dim, padding_idx=2)
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, batch):
        ids = batch["ids"]; B, K, L = ids.shape
        t = self.emb(ids.view(B * K, L)).view(B, K, -1) + self.spk(batch["spk"])
        out, _ = self.gru(self.drop(t))
        return out[:, -1]                       # state after the most recent turn


class HFEncoder(nn.Module):
    """Pretrained transformer over the flattened, left-truncated dialogue context. (Untested offline.)"""
    def __init__(self, name="distilroberta-base", hidden=128):
        super().__init__()
        from transformers import AutoModel
        self.lm = AutoModel.from_pretrained(name)
        self.proj = nn.Linear(self.lm.config.hidden_size, hidden)

    def forward(self, batch):
        h = self.lm(**batch["hf"]).last_hidden_state
        m = batch["hf"]["attention_mask"].unsqueeze(-1).float()
        return torch.tanh(self.proj((h * m).sum(1) / m.sum(1).clamp(min=1)))


class EmoRespModel(nn.Module):
    def __init__(self, encoder="bow", hidden=128, dropout=0.2, hf_name="distilroberta-base", buckets=2 ** 15):
        super().__init__()
        self.encoder = BowEncoder(buckets, hidden, hidden, dropout) if encoder == "bow" else HFEncoder(hf_name, hidden)
        self.drop = nn.Dropout(dropout)
        self.emotion_head = nn.Linear(hidden, E)                       # multi-label: emotions co-occur
        self.need_head = nn.Linear(hidden, N)                          # soft distribution over needs
        self.strategy_head = nn.Sequential(nn.Linear(hidden + N + E, hidden), nn.ReLU(),
                                           nn.Dropout(dropout), nn.Linear(hidden, S))

    def forward(self, batch):
        z = self.drop(self.encoder(batch))
        le, ln = self.emotion_head(z), self.need_head(z)
        ls = self.strategy_head(torch.cat([z, ln.softmax(-1), le.sigmoid()], -1))
        return {"emotion": le, "need": ln, "strategy": ls}


def multitask_loss(out, b, w=(1.0, 1.0, 1.0)):
    """Masked multi-task loss: unlabeled heads for a given example simply contribute nothing."""
    import torch.nn.functional as F
    le = (F.binary_cross_entropy_with_logits(out["emotion"], b["emo"], reduction="none").mean(-1) * b["emo_mask"]).sum() / b["emo_mask"].sum().clamp(min=1)
    ln = (F.kl_div(F.log_softmax(out["need"], -1), b["need"], reduction="none").sum(-1) * b["need_mask"]).sum() / b["need_mask"].sum().clamp(min=1)
    ls = F.cross_entropy(out["strategy"], b["strat"], ignore_index=-100) if (b["strat"] != -100).any() else out["strategy"].sum() * 0
    return w[0] * le + w[1] * ln + w[2] * ls, {"emotion": le.item(), "need": ln.item(), "strategy": float(ls.detach())}
