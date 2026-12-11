"""Data layer: loaders (the only dataset-specific part), synthetic generator, splits, collation."""
from __future__ import annotations
import json, random, re, zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from .schema import *

TOKEN_RE = re.compile(r"[a-z']+|[?!.]")


@dataclass
class Example:
    dialogue_id: str
    turn_idx: int                                # number of turns in context (position in dialogue)
    context: List[Tuple[str, str]]               # [(speaker, text)], speaker in {"user","bot"}; last is "user"
    emotion: Optional[List[float]] = None        # multi-hot over EMOTIONS (None = unlabeled -> masked)
    need: Optional[List[float]] = None           # soft distribution over NEEDS (proxy unless annotated)
    strategy: Optional[int] = None               # index into STRATEGIES: what the human supporter did
    response: Optional[str] = None               # the supporter's actual reply
    feedback: Optional[float] = None             # human rating of that reply scaled to [0,1]
    source: str = "unknown"


def multi_hot(names) -> List[float]:
    v = [0.0] * E
    for n in names:
        v[EMO_I[n]] = 1.0
    return v


def weak_need(strategy: str) -> List[float]:
    """Proxy need label from the supporter's strategy, smoothed with the compatibility prior."""
    oh = np.zeros(N); oh[NEED_I[STRATEGY_TO_NEED[strategy]]] = 1.0
    col = COMPAT[:, STRAT_I[strategy]]; col = col / col.sum()
    return list(0.7 * oh + 0.3 * col)


# ----------------------------------------------------------------------------- real-data loaders
def load_esconv(path: str) -> List[Example]:
    """ESConv JSON (list of dialogues). Field names are from memory of the public release:
    d['dialog'][i] = {speaker: 'usr'|'sys', content, annotation: {strategy | feedback}}, d['emotion_type'].
    Verify against the file you download; adjust the .get() keys if they differ."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: List[Example] = []
    for di, d in enumerate(raw):
        emo = ESCONV_EMOTION_MAP.get(str(d.get("emotion_type", "")).lower(), "neutral")
        turns, ctx = d["dialog"], []
        for i, t in enumerate(turns):
            spk = "user" if t.get("speaker") in ("usr", "seeker") else "bot"
            text = str(t["content"]).strip()
            if spk == "bot" and ctx and ctx[-1][0] == "user":
                ann = t.get("annotation") or {}
                strat = ESCONV_STRATEGY_MAP.get(ann.get("strategy"), "stay_present")
                fb = None
                if i + 1 < len(turns):                       # seeker rating of this supporter turn
                    f = (turns[i + 1].get("annotation") or {}).get("feedback")
                    try:
                        fb = (float(f) - 1.0) / 4.0
                    except (TypeError, ValueError):
                        fb = None
                out.append(Example(f"esconv-{di}", len(ctx), list(ctx), multi_hot([emo]),
                                   weak_need(strat), STRAT_I[strat], text, fb, "esconv"))
            ctx.append((spk, text))
    return out


def load_empathetic(csv_path: str) -> List[Example]:
    """EmpatheticDialogues train/valid/test.csv: conv_id, utterance_idx, context(emotion), speaker_idx, utterance."""
    import pandas as pd
    pth = Path(csv_path)   # a single csv, or a folder holding train/valid/test.csv (merged; we re-split by dialogue)
    files = sorted(pth.glob("*.csv")) if pth.is_dir() else [pth]
    df = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in files], ignore_index=True)
    out: List[Example] = []
    for cid, g in df.groupby("conv_id"):
        g = g.sort_values("utterance_idx")
        emo = ED_EMOTION_MAP.get(str(g.iloc[0]["context"]).lower(), "neutral")
        first_spk, ctx = g.iloc[0]["speaker_idx"], []
        for _, r in g.iterrows():
            spk = "user" if r["speaker_idx"] == first_spk else "bot"
            text = str(r["utterance"]).replace("_comma_", ",").strip()
            if spk == "bot" and ctx and ctx[-1][0] == "user":
                need = None                                   # unknown -> masked in the loss
                if emo in POSITIVE_EMOTIONS:
                    v = np.full(N, 0.06); v[NEED_I["celebration"]] = 0.70; need = list(v)
                out.append(Example(f"ed-{cid}", len(ctx), list(ctx), multi_hot([emo]), need,
                                   None, text, None, "empathetic"))
            ctx.append((spk, text))
    return out


def load_goemotions(path: str) -> List[Example]:
    """GoEmotions tsv(s): columns text, comma-separated emotion ids, comment_id (no header). `path` = a .tsv or the
    folder holding train/dev/test.tsv + emotions.txt. Single-turn: only the emotion head gets supervision."""
    pth = Path(path); folder = pth if pth.is_dir() else pth.parent
    names = (folder / "emotions.txt").read_text().split()
    files = sorted(folder.glob("*.tsv")) if pth.is_dir() else [pth]
    out: List[Example] = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 3: continue
            text, ids, cid = parts[0], parts[1], parts[2]
            emos = {GO_EMOTION_MAP[names[int(i)]] for i in ids.split(",") if i.strip().isdigit()}
            if emos:
                out.append(Example(f"go-{cid}", 1, [("user", text)], multi_hot(emos), None, None, None, None, "goemotions"))
    return out


# ----------------------------------------------------------------------------- synthetic data
SITUATIONS = {
    "sadness": ["My grandmother's flat is being cleared out this week.", "My best friend moved away and the city feels empty."],
    "longing": ["I found our old photos tonight.", "It's the first autumn without her and I keep expecting a message."],
    "frustration": ["My thesis chapter got sent back again.", "I've explained this to my landlord four times."],
    "uncertainty": ["I got two offers and can't tell which life I'm choosing.", "I don't know if I'm on the right path anymore."],
    "fear": ["My results come back tomorrow.", "I have to present in front of the whole department."],
    "anger": ["They took credit for my work in the meeting.", "He cancelled on me again."],
    "excitement": ["My paper was accepted this morning.", "I just got the keys to my first apartment."],
    "joy": ["My sister had her baby last night.", "I finally finished my first marathon."],
}
# The need is only revealed by a cue in the opener; the later user turn is deliberately ambiguous.
CUES = {
    "listening": ["I just need to get this out.", "I don't need answers, I just want to talk."],
    "advice": ["What would you do in my position?", "I'd honestly like some advice."],
    "reflection": ["I keep replaying what was said.", "I can't tell what I actually feel about it."],
    "problem_solving": ["How do I fix this?", "I need a plan for dealing with this."],
    "celebration": ["Guess what, I have to tell someone!", "I wanted to share the good news."],
    "acknowledgement": ["I just want somebody to notice how hard this has been.", "It's been a lot and nobody has said so."],
}
AMBIGUOUS = ["I don't know.", "It's just a lot right now.", "Anyway.", "Yeah.", "Maybe."]
RESPONSES = {
    "acknowledge": ["That sounds really heavy. I'm glad you told me.", "I can hear how much this matters to you."],
    "reflect": ["It sounds like part of you is still holding on to this.", "So it's less about the details and more about what it means to you."],
    "invite": ["I'm here. Would you like to tell me more about it?", "Take your time, I'm listening."],
    "stay_present": ["I'm here with you.", "No rush at all."],
    "suggest": ["You should talk to someone about it and make a plan.", "If you want, one thing that sometimes helps is writing it down. No pressure."],
    "problem_solve": ["Let's break it down. What are your options, and which can you act on this week?", "Step one: list what you can control. Step two: pick one deadline."],
    "celebrate": ["That's wonderful news! You've earned this.", "Congratulations, that's a real achievement!"],
}
BEST = {"acknowledgement": "acknowledge", "listening": "invite", "reflection": "reflect",
        "advice": "suggest", "problem_solving": "problem_solve", "celebration": "celebrate"}


def _sample_strategy(rng: random.Random, need: str) -> str:
    if rng.random() < 0.65:
        return BEST[need]
    w = COMPAT[NEED_I[need]] ** 2
    return rng.choices(STRATEGIES, weights=w)[0]


def _synthetic_feedback(rng, need, strategy, text) -> float:
    base = 0.8 * COMPAT[NEED_I[need], STRAT_I[strategy]] + 0.2 * rng.random()
    if re.search(r"\b(you should|you need to)\b", text.lower()) and need in ("acknowledgement", "listening", "reflection"):
        base -= 0.2
    return float(np.clip(base + rng.gauss(0, 0.05), 0, 1))


def make_synthetic(n_dialogues: int = 1500, seed: int = 0) -> List[Example]:
    rng, out = random.Random(seed), []
    for d in range(n_dialogues):
        pos = rng.random() < 0.25
        emo = rng.choice(["excitement", "joy"] if pos else ["sadness", "longing", "frustration", "uncertainty", "fear", "anger"])
        need = "celebration" if pos and rng.random() < 0.85 else rng.choice([n for n in NEEDS if n != "celebration"])
        emos = [emo] + (["uncertainty"] if emo != "uncertainty" and rng.random() < 0.3 else [])
        has_cue = rng.random() < 0.75               # 25% of openers carry no cue: need is genuinely ambiguous
        opener = f"{rng.choice(SITUATIONS[emo])} {rng.choice(CUES[need])}" if has_cue else rng.choice(SITUATIONS[emo])
        soft = np.full(N, 0.02); soft[NEED_I[need]] = 0.90
        if not has_cue and not pos:                  # annotators would disagree -> soft, high-entropy label
            soft = np.full(N, 0.13); soft[NEED_I["celebration"]] = 0.02; soft[NEED_I[need]] = 0.35
        soft = soft / soft.sum()
        ctx = [("user", opener)]
        for step in range(2):
            strat = _sample_strategy(rng, need)
            resp = rng.choice(RESPONSES[strat])
            out.append(Example(f"syn-{d}", len(ctx), list(ctx), multi_hot(emos), list(soft), STRAT_I[strat],
                               resp, _synthetic_feedback(rng, need, strat, resp), "synthetic"))
            if step == 0:
                ctx += [("bot", rng.choice(RESPONSES["acknowledge"])), ("user", rng.choice(AMBIGUOUS))]
    return out


# ----------------------------------------------------------------------------- splits & collation
def split_by_dialogue(examples: List[Example], seed: int = 0, fracs=(0.8, 0.1, 0.1)):
    """Split by DIALOGUE, never by turn: turns of one dialogue share emotion/topic and would leak."""
    ids = sorted({e.dialogue_id for e in examples})
    random.Random(seed).shuffle(ids)
    a, b = int(fracs[0] * len(ids)), int((fracs[0] + fracs[1]) * len(ids))
    part = {i: 0 for i in ids[:a]} | {i: 1 for i in ids[a:b]} | {i: 2 for i in ids[b:]}
    sp = ([], [], [])
    for e in examples:
        sp[part[e.dialogue_id]].append(e)
    return sp


def _hash(tok: str, buckets: int) -> int:
    return 1 + zlib.crc32(tok.encode()) % (buckets - 1)      # 0 reserved for padding


@dataclass
class Collator:
    mode: str = "bow"            # "bow" (no downloads, CPU) or "hf" (pretrained transformer)
    max_turns: int = 4           # context window in turns -- THE key ablation variable
    max_len: int = 96
    buckets: int = 2 ** 15
    hf_name: str = "distilroberta-base"
    _tok: object = None

    def _tokens(self, text: str) -> List[int]:
        w = TOKEN_RE.findall(text.lower())
        return [_hash(t, self.buckets) for t in w + [f"{a}_{b}" for a, b in zip(w, w[1:])]][: self.max_len]

    def __call__(self, batch: List[Example]) -> Dict[str, torch.Tensor]:
        B, K, L = len(batch), self.max_turns, self.max_len
        out: Dict = {}
        if self.mode == "bow":
            ids = torch.zeros(B, K, L, dtype=torch.long); spk = torch.full((B, K), 2, dtype=torch.long)
            for b, ex in enumerate(batch):
                ctx = ex.context[-K:]; off = K - len(ctx)
                for j, (s, t) in enumerate(ctx):
                    tk = self._tokens(t); ids[b, off + j, :len(tk)] = torch.tensor(tk, dtype=torch.long)
                    spk[b, off + j] = 0 if s == "user" else 1
            out.update(ids=ids, spk=spk)
        else:
            if self._tok is None:
                from transformers import AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(self.hf_name); self._tok.truncation_side = "left"
            texts = [" ".join(f"[{s.upper()}] {t}" for s, t in ex.context[-K:]) for ex in batch]
            out["hf"] = dict(self._tok(texts, truncation=True, max_length=256, padding=True, return_tensors="pt"))
        emo, emo_m = torch.zeros(B, E), torch.zeros(B)
        need, need_m = torch.zeros(B, N), torch.zeros(B)
        strat, fb = torch.full((B,), -100, dtype=torch.long), torch.full((B,), float("nan"))
        for b, ex in enumerate(batch):
            if ex.emotion is not None: emo[b] = torch.tensor(ex.emotion); emo_m[b] = 1
            if ex.need is not None: need[b] = torch.tensor(ex.need); need_m[b] = 1
            if ex.strategy is not None: strat[b] = ex.strategy
            if ex.feedback is not None: fb[b] = ex.feedback
        out.update(emo=emo, emo_mask=emo_m, need=need, need_mask=need_m, strat=strat, fb=fb)
        return out


def to_device(batch, device):
    return {k: (to_device(v, device) if isinstance(v, dict) else v.to(device)) for k, v in batch.items()}
