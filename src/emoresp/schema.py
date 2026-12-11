"""Label spaces, dataset label mappings, and the need/strategy compatibility prior.

Everything here is a *modelling decision*, not ground truth. Edit it, and report the
sensitivity of your results to these mappings in the thesis/paper.
"""
import numpy as np

EMOTIONS = ["sadness", "longing", "frustration", "uncertainty", "excitement",
            "fear", "anger", "joy", "neutral"]
NEEDS = ["acknowledgement", "listening", "reflection", "advice", "problem_solving", "celebration"]
STRATEGIES = ["acknowledge", "reflect", "invite", "stay_present", "suggest", "problem_solve", "celebrate"]
FALLBACK_STRATEGY = "acknowledge_invite"   # policy-only hedge; never a training label
DIRECTIVE = {"suggest", "problem_solve"}
POSITIVE_EMOTIONS = {"excitement", "joy"}

E, N, S = len(EMOTIONS), len(NEEDS), len(STRATEGIES)
EMO_I = {k: i for i, k in enumerate(EMOTIONS)}
NEED_I = {k: i for i, k in enumerate(NEEDS)}
STRAT_I = {k: i for i, k in enumerate(STRATEGIES)}

# COMPAT[need, strategy] in [0,1]: how well a response strategy serves a conversational need.
# This is a hand-specified PRIOR. Estimate it from human ratings once you have them (see quality.py).
#                  ack  refl inv  stay sugg prob celeb
COMPAT = np.array([
    [1.00, 0.60, 0.40, 0.60, 0.10, 0.05, 0.10],   # acknowledgement
    [0.60, 0.50, 0.70, 1.00, 0.05, 0.00, 0.10],   # listening
    [0.60, 1.00, 0.50, 0.40, 0.10, 0.05, 0.10],   # reflection
    [0.40, 0.30, 0.40, 0.10, 1.00, 0.50, 0.00],   # advice
    [0.20, 0.20, 0.30, 0.00, 0.60, 1.00, 0.00],   # problem_solving
    [0.40, 0.20, 0.20, 0.20, 0.00, 0.00, 1.00],   # celebration
])

# Which need a supporter's strategy *implies*. This is a PROXY label (see README, "Label validity").
STRATEGY_TO_NEED = {
    "acknowledge": "acknowledgement", "reflect": "reflection", "invite": "listening",
    "stay_present": "listening", "suggest": "advice", "problem_solve": "problem_solving",
    "celebrate": "celebration",
}

# ESConv (Liu et al., 2021) supporter strategy names -> our strategies. Verify against your download.
ESCONV_STRATEGY_MAP = {
    "Question": "invite",
    "Restatement or Paraphrasing": "reflect",
    "Reflection of feelings": "reflect",
    "Self-disclosure": "acknowledge",
    "Affirmation and Reassurance": "acknowledge",
    "Providing Suggestions": "suggest",
    "Information": "problem_solve",
    "Others": "stay_present",
}
ESCONV_EMOTION_MAP = {
    "anxiety": "fear", "nervousness": "uncertainty", "depression": "sadness", "sadness": "sadness",
    "anger": "anger", "fear": "fear", "disgust": "anger", "shame": "sadness", "guilt": "sadness",
    "jealousy": "frustration", "pain": "sadness",
}
# EmpatheticDialogues 32 emotions -> coarse space. Judgement calls; edit freely.
ED_EMOTION_MAP = {
    "sad": "sadness", "disappointed": "sadness", "devastated": "sadness", "guilty": "sadness",
    "ashamed": "sadness", "embarrassed": "sadness",
    "lonely": "longing", "nostalgic": "longing", "sentimental": "longing",
    "annoyed": "frustration", "jealous": "frustration",
    "anxious": "uncertainty", "apprehensive": "uncertainty", "surprised": "uncertainty",
    "excited": "excitement", "anticipating": "excitement", "hopeful": "excitement",
    "afraid": "fear", "terrified": "fear",
    "angry": "anger", "furious": "anger", "disgusted": "anger",
    "proud": "joy", "joyful": "joy", "grateful": "joy", "content": "joy",
    "impressed": "joy", "confident": "joy",
    "prepared": "neutral", "caring": "neutral", "trusting": "neutral", "faithful": "neutral",
}

# GoEmotions 27 (+neutral) -> coarse space. Judgement calls; edit freely.
GO_EMOTION_MAP = {
    "admiration": "joy", "amusement": "joy", "anger": "anger", "annoyance": "frustration", "approval": "neutral",
    "caring": "neutral", "confusion": "uncertainty", "curiosity": "uncertainty", "desire": "longing",
    "disappointment": "sadness", "disapproval": "frustration", "disgust": "anger", "embarrassment": "sadness",
    "excitement": "excitement", "fear": "fear", "gratitude": "joy", "grief": "sadness", "joy": "joy", "love": "joy",
    "nervousness": "fear", "optimism": "excitement", "pride": "joy", "realization": "neutral", "relief": "joy",
    "remorse": "sadness", "sadness": "sadness", "surprise": "uncertainty", "neutral": "neutral",
}
