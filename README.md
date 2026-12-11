# emoresp

**Context-aware emotional responsiveness in conversational AI: modelling human conversational needs beyond sentiment recognition.**

![status](https://img.shields.io/badge/status-research%20prototype-orange)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![pytorch](https://img.shields.io/badge/PyTorch-CPU%20friendly-ee4c2c)
![data](https://img.shields.io/badge/datasets-non--commercial%20licences-lightgrey)

`emoresp` is a research codebase for one question: **when someone says something emotional, how should a conversational system decide *what kind* of response they need, and when should it hold back?** It estimates the emotional state, infers the conversational need (acknowledgement, listening, reflection, advice, problem-solving or celebration), selects a response *strategy* while modelling its own uncertainty, scores response quality along five human-centred dimensions, and provides the schema and tooling to collect human feedback.

> **Scope note.** This repository **selects a response strategy**; it does **not** generate response text. Text realisation is a separate, future layer. `emoresp` is also **not a clinical or crisis tool**. See [Limitations and responsible use](#14-limitations-and-responsible-use).

---

## Table of contents

1. [Research question and motivation](#1-research-question-and-motivation)
2. [System architecture](#2-system-architecture)
3. [Datasets and label construction](#3-datasets-and-label-construction)
4. [The experiment pipeline](#4-the-experiment-pipeline)
5. [Model](#5-model)
6. [Uncertainty and calibration](#6-uncertainty-and-calibration)
7. [Response strategy policy](#7-response-strategy-policy)
8. [Response quality Q = f(A, T, C, N, R)](#8-response-quality-q--fa-t-c-n-r)
9. [Human feedback](#9-human-feedback)
10. [Evaluation](#10-evaluation)
11. [Quick start](#11-quick-start)
12. [Repository layout](#12-repository-layout)
13. [Configuration reference](#13-configuration-reference)
14. [Limitations and responsible use](#14-limitations-and-responsible-use)
15. [Roadmap](#15-roadmap)
16. [References and licences](#16-references-and-licences)

---

## 1. Research question and motivation

> **How can conversational AI infer the appropriate form of emotional engagement from conversational context and respond in ways that make people feel heard, without imposing interpretations or prematurely shifting into problem-solving?**

Traditional conversational systems behave as if every turn should increase understanding of the user's intent. Emotionally intelligent communication has a different objective:

$$\text{Response quality} \neq \text{Information gained}$$

Instead, response quality is modelled as a function of five factors:

$$Q = f(A, T, C, N, R)$$

| Symbol | Meaning |
|---|---|
| **A** | Emotional **a**cknowledgement |
| **T** | **T**iming and conversational appropriateness |
| **C** | **C**ontextual understanding |
| **N** | Alignment with the person's conversational **n**eed |
| **R** | **R**espect for the person's autonomy |

The project investigates five technical challenges:

1. **Contextual emotion recognition.** The meaning of an emotional statement depends on what preceded it.
2. **Conversational need prediction.** Does the person want acknowledgement, reflection, advice, or simply company?
3. **Response strategy selection.** Choose a response that fits the emotional moment.
4. **Uncertainty modelling.** Avoid assuming every emotional statement has one obvious interpretation.
5. **Human-centred evaluation.** Measure perceived empathy, feeling understood, naturalness and autonomy.

## 2. System architecture

### 2.1 Full architecture

```mermaid
flowchart TB
    subgraph SRC["Data sources"]
        direction LR
        ES["ESConv<br/>support dialogues<br/>strategies and seeker feedback"]
        ED["EmpatheticDialogues<br/>situation emotion labels"]
        GO["GoEmotions<br/>single-turn emotion labels"]
        SY["Synthetic generator<br/>pipeline checks only"]
    end

    subgraph DL["Data layer: schema.py and data.py"]
        direction TB
        EX["Example records<br/>context, emotion, need, strategy,<br/>response, feedback"]
        SP["Split by dialogue<br/>train, validation, test"]
        CO["Collator<br/>last K turns with speaker tags"]
        EX --> SP --> CO
    end

    subgraph L1["Layer 1: Conversational context"]
        ENC["Context encoder<br/>hashed n-gram GRU<br/>or pretrained transformer"]
    end

    subgraph L2["Layer 2: Emotional state estimation"]
        EH["Emotion head<br/>multi-label, 9 emotions"]
    end

    subgraph L3["Layer 3: Conversational need estimation"]
        NH["Need head<br/>distribution over 6 needs"]
    end

    subgraph UNC["Uncertainty modelling"]
        CAL["Temperature scaling<br/>normalised entropy<br/>MC-dropout epistemic estimate"]
    end

    subgraph L4["Layer 4: Response strategy selection"]
        direction TB
        SH["Strategy head<br/>conditioned on emotion and need"]
        POL["Policy<br/>need-alignment utility,<br/>directive gating, hedging"]
        DEC["Decision<br/>one of 7 strategies<br/>or acknowledge_invite"]
        SH --> POL --> DEC
    end

    RLZ["Response realiser<br/>text generation<br/>NOT IMPLEMENTED YET"]

    subgraph QL["Response quality Q = f(A,T,C,N,R)"]
        direction TB
        SCR["Component scorers<br/>A, T, C, N, R"]
        GEO["Weighted geometric mean<br/>learned non-negative weights"]
        SCR --> GEO
    end

    subgraph L5["Layer 5: Human feedback"]
        FB["Ratings: heard, appropriate,<br/>room to continue, autonomy,<br/>naturalness"]
    end

    subgraph EV["Evaluation harness: evaluate.py"]
        direction LR
        EV1["Task metrics<br/>vs majority baseline"]
        EV2["Calibration<br/>ECE, Brier, NLL"]
        EV3["Selective prediction<br/>risk-coverage"]
        EV4["Context ablation<br/>last 1, 2, K turns"]
        EV5["Policy behaviour<br/>premature advice vs missed help"]
    end

    ES --> EX
    ED --> EX
    GO --> EX
    SY --> EX
    CO --> ENC
    ENC --> EH
    ENC --> NH
    EH --> SH
    NH --> SH
    NH --> CAL
    CAL --> POL
    DEC -.-> RLZ
    EH --> SCR
    CAL --> SCR
    DEC -.-> SCR
    RLZ -.-> FB
    ES -.->|"seeker ratings"| FB
    FB --> GEO

    ENC -.-> EV1
    CAL -.-> EV2
    CAL -.-> EV3
    CO -.-> EV4
    DEC -.-> EV5

    classDef data fill:#e8f1ff,stroke:#3973ac,color:#172b4d
    classDef model fill:#eee7ff,stroke:#7955b3,color:#30204d
    classDef unc fill:#fdebea,stroke:#b34a43,color:#4d1f1b
    classDef policy fill:#fff0d9,stroke:#c18427,color:#533711
    classDef human fill:#e1f5e8,stroke:#38865b,color:#173b27
    classDef evalc fill:#f3f3f3,stroke:#777777,color:#222222
    classDef todo fill:#ffffff,stroke:#999999,stroke-dasharray:5 5,color:#555555
    class ES,ED,GO,SY,EX,SP,CO data
    class ENC,EH,NH,SH model
    class CAL unc
    class POL,DEC policy
    class SCR,GEO,FB human
    class EV1,EV2,EV3,EV4,EV5 evalc
    class RLZ todo
```

**Colour key:** blue = data, purple = learned model, red = uncertainty, orange = policy, green = quality and human feedback, grey = evaluation, dashed = not yet implemented. Dotted arrows are observation or planned links, not part of the training path.

### 2.2 Your five conceptual layers, mapped to code

| # | Conceptual layer | Question it answers | Implementation | File |
|---|---|---|---|---|
| 1 | Conversational context | What has the person said? What has been happening? | Last K turns with speaker tags, encoded by a GRU over per-turn n-gram embeddings (or a pretrained transformer) | `data.py`, `model.py` |
| 2 | Emotional state estimation | Sadness, longing, frustration, uncertainty, excitement...? | Multi-label head (emotions co-occur) | `model.py` |
| 3 | Conversational need estimation | Acknowledgement, listening, reflection, advice, problem-solving, celebration? | Soft distribution over 6 needs | `model.py` |
| 4 | Response strategy selection | Respond naturally, acknowledge first, invite rather than interrogate | Strategy head plus a rule-and-utility policy that gates advice and hedges when unsure | `model.py`, `policy.py` |
| 5 | Human feedback | Did the person feel heard? Was it appropriate? Did it leave room to continue? | Rating schema, logging, inter-rater agreement, composite target | `feedback.py` |
| ⊕ | Uncertainty | Is there one obvious interpretation? | Temperature scaling, normalised entropy, MC-dropout mutual information | `calibration.py` |
| ⊕ | Quality Q | Was it a *good* response? | Five component scorers combined by a learned weighted geometric mean | `quality.py` |

### 2.3 Design principles

1. **Emotions are multi-label.** A message can carry several feelings at once. Forcing one label is an interpretation imposed by the model.
2. **Needs are distributions, not labels.** The model should be able to say "I am not sure what this person needs."
3. **Uncertainty changes behaviour.** High need-entropy triggers a hedged response (`acknowledge_invite`) instead of a confident guess.
4. **Advice must be earned.** Directive strategies (`suggest`, `problem_solve`) are blocked unless the person asked or the evidence is strong *and* enough conversation has happened.
5. **Quality is not an average.** A geometric mean means a response that violates autonomy cannot be rescued by being warm.
6. **Never leak across turns.** Splits are by **dialogue**, not by turn.
7. **Measure the claim, then make it.** The evaluation harness is built before any performance claim.

## 3. Datasets and label construction

### 3.1 Sources

| Dataset | Used for | Size | Licence | Where to get it |
|---|---|---|---|---|
| **ESConv** (Liu et al., ACL 2021) | Strategy, proxy need, human-feedback signal | 1,300 conversations | CC BY-NC 4.0; academic research use only | `ESConv.json` from the thu-coai repository or its Hugging Face copy `thu-coai/esconv` |
| **EmpatheticDialogues** (Rashkin et al., ACL 2019) | Situation emotion labels | 76,673 / 12,030 / 10,943 utterance rows (train / valid / test) | CC BY-NC 4.0 | `empatheticdialogues.tar.gz` from dl.fbaipublicfiles.com/parlai/empatheticdialogues/ |
| **GoEmotions** (Demszky et al., ACL 2020) | Extra emotion supervision, single-turn | 43,410 / 5,426 / 5,427 comments | Apache 2.0 (repository) | `train.tsv`, `dev.tsv`, `test.tsv`, `emotions.txt` from `google-research/google-research` → `goemotions/data` |
| **Synthetic generator** | Pipeline checks and ablation sanity checks | configurable | n/a | built in |

Expected folder layout (see also [`data/README.md`](data/README.md)):

```text
data/
├── esconv/ESConv.json
├── empathetic_dialogues/   train.csv  valid.csv  test.csv
└── goemotions/             train.tsv  dev.tsv  test.tsv  emotions.txt
```

### 3.2 What each dataset supervises

| Dataset | Emotion head | Need head | Strategy head | Feedback signal | Context |
|---|---|---|---|---|---|
| ESConv | weak (dialogue-level label on every turn) | **proxy** from supporter strategy | yes | seeker rating 1-5 → [0, 1] | multi-turn |
| EmpatheticDialogues | weak (dialogue-level, 32 → 9) | only positive emotions → `celebration` | no | none | multi-turn |
| GoEmotions | yes (27 → 9, multi-label) | no | no | none | single comment |
| Synthetic | yes | yes | yes | yes (generated) | multi-turn |

Heads without a label for an example are **masked** in the loss, so datasets with partial labels can be mixed safely.

### 3.3 Label spaces

- **9 emotions:** sadness, longing, frustration, uncertainty, excitement, fear, anger, joy, neutral
- **6 needs:** acknowledgement, listening, reflection, advice, problem_solving, celebration
- **7 strategies:** acknowledge, reflect, invite, stay_present, suggest, problem_solve, celebrate
- **1 policy-only fallback:** `acknowledge_invite` (never a training label)

ESConv supporter strategies are mapped as follows (edit in `schema.py`):

| ESConv strategy | → emoresp strategy | → implied need (proxy) |
|---|---|---|
| Question | invite | listening |
| Restatement or Paraphrasing | reflect | reflection |
| Reflection of feelings | reflect | reflection |
| Self-disclosure | acknowledge | acknowledgement |
| Affirmation and Reassurance | acknowledge | acknowledgement |
| Providing Suggestions | suggest | advice |
| Information | problem_solve | problem_solving |
| Others | stay_present | listening |

The proxy need label is `0.7 × one-hot(implied need) + 0.3 × normalised column of the compatibility matrix`, so it is deliberately *soft*.

### 3.4 Label validity: read before trusting any number

1. **Need labels from ESConv are proxies**: they record what the *supporter did*, not what the *person wanted*. On ESConv the need and strategy targets are therefore strongly related, and the need head cannot be shown to measure what people actually need. The fix is a small annotation study (see [Roadmap](#15-roadmap)).
2. **Emotion labels are dialogue-level** in ESConv and EmpatheticDialogues, so turn-level emotion supervision is weak.
3. **The compatibility matrix `COMPAT[need, strategy]` is a hand-specified prior**, not an estimate. It should be re-estimated from human ratings.
4. **Mappings are judgement calls** (32 → 9 and 27 → 9 emotions, strategy → need). Report sensitivity to them.
5. **Synthetic results validate code, not science.** Synthetic ratings are generated mostly from the same compatibility prior, so comparisons involving Q on synthetic data are circular.

## 4. The experiment pipeline

`run.py` runs the whole experiment end to end:

```mermaid
flowchart LR
    A["Load sources<br/>load_esconv, load_empathetic,<br/>load_goemotions, make_synthetic"] --> B["Split by dialogue<br/>80 / 10 / 10<br/>no dialogue crosses splits"]
    B --> C["Collator<br/>last K turns, speaker tags,<br/>hashed n-grams"]
    C --> D["Train multitask model<br/>AdamW, early stopping on<br/>validation scores of all heads"]
    D --> E["Predict on validation<br/>and test<br/>plus MC-dropout samples"]
    E --> F["Fit temperature<br/>on validation need logits"]
    F --> G["Evaluate on test<br/>metrics, ablations, policy"]
    G --> H["Fit quality model Q<br/>on half the rated dialogues,<br/>score the other half"]
    H --> I["results/report.json"]
```

Key data-handling rules:

- **`Example`** is the single data contract. Everything downstream consumes `Example` objects, so only three loader functions are dataset-specific.
- **Splits are by dialogue** (`split_by_dialogue`). Turns of one dialogue share topic and emotion and would leak otherwise.
- **Context window** `max_turns` (default 4) is the key ablation variable.
- **Masked supervision:** each example carries only the labels its source provides.

## 5. Model

### 5.1 Network

```mermaid
flowchart LR
    T["Turn text<br/>repeated for each of the last K turns"] --> TK["Tokenise<br/>words and punctuation<br/>plus word bigrams"]
    TK --> HS["Hash into 32,768 buckets<br/>no vocabulary file"]
    HS --> EB["EmbeddingBag mean<br/>one vector per turn"]
    SP["Speaker embedding<br/>user, bot, padding"] --> AD(("+"))
    EB --> AD
    AD --> GRU["GRU over the turns<br/>oldest to newest"]
    GRU --> Z["z: context state<br/>after the latest turn"]

    Z --> EH["Emotion head<br/>linear then sigmoid<br/>p(emotion), 9 values"]
    Z --> NH["Need head<br/>linear then softmax<br/>p(need), 6 values"]
    EH --> CC["Concatenate<br/>z, p(need), p(emotion)"]
    NH --> CC
    Z --> CC
    CC --> SH["Strategy head<br/>MLP then softmax<br/>p(strategy), 7 values"]

    EH -.-> L1["Masked BCE loss"]
    NH -.-> L2["Masked KL loss<br/>against soft need target"]
    SH -.-> L3["Cross-entropy<br/>ignore unlabeled"]
```

- **Encoder `bow`** (default) needs no downloads and runs on CPU. It is a baseline-strength encoder, good for pipeline checks and ablations.
- **Encoder `hf`** flattens the context to `[USER] ... [BOT] ...`, left-truncates, mean-pools a pretrained transformer (default `distilroberta-base`) and projects to the hidden size. **This path has not been tested in this repository's development environment** (no model downloads were available); expect to debug it once.
- The **strategy head is conditioned on the emotion and need probabilities**, mirroring the conceptual pipeline *context → emotion → need → strategy* while staying end-to-end trainable.
- Dropout is kept in the heads so MC-dropout can estimate epistemic uncertainty.

### 5.2 Training

| Item | Setting |
|---|---|
| Loss | `L = w_e · BCE(emotion) + w_n · KL(need) + w_s · CE(strategy)`, weights default `(1, 1, 1)`, each term masked |
| Optimiser | AdamW, lr `2e-3`, weight decay `1e-4`, gradient clipping 1.0 |
| Early stopping | validation *need macro-F1 + strategy macro-F1 + emotion mAP*, patience 4 |
| Seeds | `random`, `numpy`, `torch` set from `--seed` |

## 6. Uncertainty and calibration

Implemented in `calibration.py`:

| Tool | Purpose |
|---|---|
| **Temperature scaling** (fitted on validation) | Makes need probabilities match observed accuracy |
| **ECE, Brier, NLL** | Calibration quality before and after scaling |
| **Normalised entropy** of the need distribution | 0 = certain, 1 = "no idea what they need"; drives hedging |
| **MC-dropout mutual information** | Epistemic uncertainty: the model itself is unsure, as opposed to the data being genuinely ambiguous |
| **Risk-coverage and AURC** | Does uncertainty tell us when we are wrong? Accuracy at 50, 70, 90 and 100% coverage |

The central claim to test: *entropy and mutual information should rank errors, so abstaining on the most uncertain examples increases accuracy on the rest.*

## 7. Response strategy policy

`policy.select_strategy` turns probabilities into a decision. It is where "respond naturally, acknowledge first, invite rather than interrogate" becomes concrete behaviour.

```mermaid
flowchart TD
    IN["Inputs<br/>need probabilities, strategy probabilities,<br/>turn index, last user message"] --> UT["Expected need alignment<br/>utility = need_p times COMPAT"]
    UT --> BL["Blend<br/>alpha times strategy head<br/>plus 1 minus alpha times utility"]
    IN --> ASK{"Directive allowed?"}
    ASK -->|"asked for advice and<br/>P advice + P problem >= 0.30"| OK["Allow suggest and problem_solve"]
    ASK -->|"P advice + P problem >= 0.60<br/>and turn index >= 3"| OK
    ASK -->|"otherwise"| NO["Mask suggest and problem_solve"]
    OK --> HE
    NO --> HE
    BL --> HE{"Normalised need entropy<br/>above 0.80?"}
    HE -->|"yes"| FB["acknowledge_invite<br/>hedged: acknowledge, then invite"]
    HE -->|"no"| AM["argmax of blended scores<br/>after masking"]
```

| Parameter | Default | Meaning |
|---|---|---|
| `alpha` | 0.5 | Weight of the learned strategy head versus the need-alignment utility |
| `tau_entropy` | 0.80 | Normalised entropy above which the policy hedges |
| `directive_p` | 0.60 | `P(advice) + P(problem_solving)` required to allow unprompted directive moves |
| `min_turn_directive` | 3 | Minimum context turns before unprompted directive moves |

"Asked for advice" is detected with a small regular expression (for example *what should I do*, *any advice*, *how do I*). It is a heuristic and an obvious place to improve.

**Policy evaluation reports the trade-off explicitly:** `premature_directive_rate` (advice given when the person needed something else) against `missed_help_rate` (advice withheld when they needed it), plus `hedge_rate`.

### Worked example (illustrative, not model output)

| Turn | Speaker | Text |
|---|---|---|
| 1 | user | "Rough week at work. I just need to get this out." |
| 2 | bot | "I'm here with you." |
| 3 | user | "I don't know." |

The last message alone ("I don't know.") is unreadable: it could mean uncertainty, withdrawal or a request for help. With context, the model should place most need-mass on *listening*; the policy then excludes `suggest` and `problem_solve` (not asked, too early) and prefers `stay_present` or `invite`. If the context were also uninformative, need entropy would be high and the policy would return `acknowledge_invite`.

## 8. Response quality Q = f(A, T, C, N, R)

Quality is made **measurable and learnable**.

```mermaid
flowchart LR
    CTX["Context, response text,<br/>strategy, turn index"] --> A["A: acknowledgement"]
    CTX --> T["T: timing"]
    CTX --> C["C: context use"]
    CTX --> N["N: need alignment"]
    CTX --> R["R: autonomy"]
    PE["Predicted emotion<br/>probabilities"] --> A
    PN["Predicted need<br/>probabilities"] --> N
    PN --> R
    A --> GM["Weighted geometric mean<br/>Q = exp of sum w_i log x_i divided by sum w_i<br/>w_i learned, non-negative"]
    T --> GM
    C --> GM
    N --> GM
    R --> GM
    GM --> SC["Affine map onto the rating scale<br/>scale and bias, used for fitting only"]
    HR["Human ratings<br/>heard, appropriate, room, autonomy"] --> FIT["Fit weights<br/>mean squared error"]
    SC --> FIT
    FIT -.->|"updates"| GM
    GM --> SP["Held-out Spearman<br/>vs human ratings<br/>vs each component alone<br/>vs arithmetic mean"]
```

The aggregator:

$$Q = \prod_{i \in \{A,T,C,N,R\}} x_i^{\,w_i / \sum_j w_j}, \qquad w_i = \operatorname{softplus}(\theta_i) \ge 0$$

A **geometric** mean is deliberate: if any component approaches zero (say R after an unsolicited "you should"), Q approaches zero. Warmth cannot compensate for a violation of autonomy.

| Component | Current scorer (heuristic) | Known weakness |
|---|---|---|
| **A** acknowledgement | Affect and presence markers in the response, scaled by the strongest predicted emotion | Keyword-based; misses nuanced acknowledgement |
| **T** timing | Penalises directive moves in early turns, directive moves before any bot turn, and overly long responses | Turn count is a crude proxy for "ready for advice" |
| **C** contextual understanding | Content-word overlap with the user's last message | **Placeholder.** Replace with embedding or NLI coherence |
| **N** need alignment | `p(need) · COMPAT[:, strategy]` | Depends on the hand-set compatibility prior |
| **R** autonomy | Penalises *unsolicited* directive phrasing, imposed interpretations ("you clearly feel...") and stacked questions; small bonus for softeners ("if you want") | Phrase lists are English-only and incomplete |

**Autonomy is not "never advise".** Directive language is penalised in proportion to how *unsolicited* it is, using the predicted need and an advice-request detector. Advice the person asked for is not a violation.

The `fit_quality` / `evaluate_quality` routines compare the learned Q with each component alone and with a plain arithmetic mean, so the claim "composition helps" is tested, not assumed.

## 9. Human feedback

`feedback.py` defines the instrument for the fifth layer.

| Field | Prompt shown to a rater (1-5) |
|---|---|
| `heard` | "I felt heard." |
| `appropriate` | "The response suited the moment." |
| `room_to_continue` | "I felt free to carry on, or to stop." |
| `autonomy` | "It didn't push me or tell me what I feel." |
| `naturalness` | "It sounded natural." (recorded, not part of the composite target) |

- `to_target` converts ratings to a composite in [0, 1] (mean of the first four, rescaled). **The composite weights are a design choice to justify and ablate.**
- `agreement` computes the mean pairwise **quadratic-weighted Cohen's kappa** across raters on shared items. If agreement is low, "felt heard" is too subjective to be a stable target and the thesis should say so.
- ESConv already includes seeker ratings of supporter turns; `load_esconv` maps them to [0, 1] so they can feed the Q fit.

```mermaid
sequenceDiagram
    autonumber
    participant U as Person
    participant S as emoresp
    participant R as Response realiser (future)
    participant L as Feedback log
    participant Q as Quality model

    U->>S: Message with context
    S->>S: Estimate emotion, need, uncertainty
    S->>S: Policy selects strategy or hedges
    S->>R: Strategy decision
    R->>U: Response text
    U->>L: Ratings: heard, appropriate, room, autonomy
    L->>Q: Ratings with component scores
    Q-->>S: Refit weights, re-estimate COMPAT (planned)
```

## 10. Evaluation

Everything is computed on the **held-out test dialogues**; the temperature and early stopping use validation only.

| Group | Metric | What it tells you |
|---|---|---|
| Emotion | macro-F1 at threshold 0.5, mean average precision | Multi-label emotion quality |
| Need | macro-F1 **vs majority-class baseline**, NLL | Does the model beat "always predict the common need"? |
| Strategy | macro-F1, accuracy | Predicting the supporter's strategy (noisy by nature) |
| Calibration | ECE before and after temperature scaling, Brier | Are probabilities honest? |
| Selective prediction | Accuracy at 50/70/90/100% coverage by entropy and by MC-dropout MI, AURC | Does uncertainty flag errors? |
| **Context ablation** | Need macro-F1 using the last 1, 2 and K turns, overall and on **short last turns (4 words or fewer)** | The direct test of "meaning depends on what preceded it" |
| Policy | Premature-directive rate, missed-help rate, hedge rate, mean need alignment: raw argmax versus full policy | Does gating and hedging reduce harm, and at what cost? |
| Quality Q | Held-out Spearman with human ratings vs single components and arithmetic mean (when ≥ 40 rated examples exist) | Does the five-factor composition track human judgement? |

All results are written to `results/report.json`, including per-epoch training history.

**Baselines currently implemented:** majority class, and last-turn-only context (via the context ablation). **Not yet implemented:** a sentiment-only baseline (emotion polarity mapped to need) and a pretrained-transformer comparison on real data.

**Recommended reporting practice:** repeat with several seeds and report mean ± spread; report ESConv-only results separately from merged-data runs; never present synthetic results as evidence about people.

## 11. Quick start

### 11.1 Install

Python 3.10 or newer.

**Windows (PowerShell)**
```powershell
cd emoresp
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
pip install torch numpy scipy scikit-learn pandas pytest
```

**Linux / macOS**
```bash
cd emoresp
python -m venv .venv
source .venv/bin/activate
pip install torch numpy scipy scikit-learn pandas pytest
```

Only for `--encoder hf`: `pip install transformers`.

### 11.2 Verify the code (no data needed)

```bash
python -m pytest tests                          # expect: 7 passed
python run.py --source synthetic --epochs 20    # writes results/report.json
```

### 11.3 Place and verify the datasets

Put the files as shown in [section 3.1](#31-sources), then:

```bash
python check_data.py
```

It prints the number of examples per dataset and one parsed example. Expected: a few thousand ESConv examples with a strategy and (for some) a feedback value; tens of thousands of EmpatheticDialogues examples and about 54k GoEmotions examples with `strategy: None`. If a loader fails, print one raw row and adjust the field names at the top of that loader in `src/emoresp/data.py`; the loaders were written from the public dataset documentation and tested on small fixtures, not on every file variant.

### 11.4 Run experiments

```bash
python run.py --source esconv                      --epochs 10 --out results_esconv
python run.py --source esconv+empathetic           --epochs 10 --out results_esconv_ed
python run.py --source esconv+empathetic+goemotions --epochs 5  --out results_all
```

Start with ESConv alone so that any problem is clearly the data or the code, not a mixture. GoEmotions is large and single-turn: in merged runs it dominates the emotion numbers, so report sources separately or subsample it. Need and strategy metrics always come from ESConv rows only.

### 11.5 Command-line options

| Flag | Default | Meaning |
|---|---|---|
| `--source` | `synthetic` | `synthetic`, `esconv`, `empathetic`, `goemotions`, or any combination with `+` |
| `--esconv_path` | `data/esconv/ESConv.json` | ESConv file |
| `--ed_path` | `data/empathetic_dialogues` | Folder of `*.csv` or a single CSV |
| `--go_path` | `data/goemotions` | Folder with `*.tsv` and `emotions.txt` |
| `--encoder` | `bow` | `bow` or `hf` |
| `--max_turns` | 4 | Context window in turns |
| `--epochs` | 12 | Maximum epochs |
| `--seed` | 0 | Seed for training and splitting |
| `--n_synthetic` | 2000 | Dialogues generated for the synthetic source |
| `--device` | `cpu` | Torch device |
| `--out` | `results` | Output folder |

### 11.6 Troubleshooting

| Symptom | Likely cause |
|---|---|
| `FileNotFoundError` | A dataset file is in the wrong folder or named differently |
| `KeyError: 'dialog'` (or similar) | ESConv field names differ from the loader's assumptions |
| Error mentioning `emotions.txt` | Add that file next to the GoEmotions TSVs |
| pandas `ParserError` | EmpatheticDialogues CSVs have known quirks; the loader skips bad lines, but check the file |
| Out of memory | Lower `--epochs`, drop GoEmotions from `--source` |
| `RuntimeWarning` about classes with no positives | Harmless; a rare emotion is absent from a small split |

## 12. Repository layout

```text
emoresp/
├── README.md
├── requirements.txt
├── run.py                       # end-to-end experiment
├── check_data.py                # verify that dataset files load
├── data/
│   ├── README.md                # exact files to download and where to put them
│   ├── esconv/
│   ├── empathetic_dialogues/
│   └── goemotions/
├── src/emoresp/
│   ├── schema.py                # label spaces, label mappings, COMPAT prior
│   ├── data.py                  # Example, loaders, synthetic generator, split, Collator
│   ├── model.py                 # encoders, multitask heads, masked loss
│   ├── train.py                 # TrainConfig and training loop with early stopping
│   ├── inference.py             # prediction and MC-dropout sampling
│   ├── calibration.py           # temperature scaling, ECE, Brier, entropy, mutual information
│   ├── policy.py                # strategy selection: utility, gating, hedging
│   ├── quality.py               # components A,T,C,N,R and the geometric-mean aggregator
│   ├── feedback.py              # rating schema, logging, agreement, composite target
│   └── evaluate.py              # metrics, context ablation, policy behaviour
├── tests/
│   ├── test_smoke.py            # leakage, context, policy and autonomy behaviour
│   └── test_loaders.py          # loader parsing on small fixtures
└── results_synthetic/report.json
```

## 13. Configuration reference

| Object | Where | Fields |
|---|---|---|
| `TrainConfig` | `train.py` | `encoder`, `hidden`, `dropout`, `lr`, `weight_decay`, `epochs`, `batch_size`, `patience`, `loss_w`, `seed`, `hf_name` |
| `Collator` | `data.py` | `mode`, `max_turns`, `max_len`, `buckets`, `hf_name` |
| `PolicyConfig` | `policy.py` | `alpha`, `tau_entropy`, `directive_p`, `min_turn_directive` |
| `COMPAT`, label maps | `schema.py` | need-to-strategy compatibility prior, dataset label mappings |

Behavioural assumptions live in `schema.py` on purpose, so they are visible and editable rather than buried in code.

## 14. Limitations and responsible use

- **Not a clinical or crisis tool.** ESConv-style data involves personal distress. Any real deployment would need crisis detection and escalation, human oversight and ethics review. `emoresp` provides none of these.
- **Strategy selection only.** No response text is generated yet.
- **Need labels are proxies** (see [3.4](#34-label-validity-read-before-trusting-any-number)) until a dedicated annotation study exists.
- **The default encoder is weak by modern standards.** It is meant for pipeline checks and ablations; use `--encoder hf` for real comparisons.
- **The `hf` encoder is untested here.**
- **Heuristic scorers** for A, T, C and R, and the advice-request regex, are placeholders for better measures.
- **English only.**
- **Synthetic results are not evidence about people.**
- **Dataset licences are non-commercial** (ESConv, EmpatheticDialogues). The repository is intended for academic research.
- **Possible demographic and cultural bias.** The datasets come from crowdworkers and Reddit; "appropriate emotional engagement" differs across cultures and individuals.

## 15. Roadmap

- [ ] Run and report ESConv-only results with several seeds
- [ ] Annotation study for real **need** labels (about 500 turns, three raters, multi-select with an "unsure" option); report kappa
- [ ] Re-estimate `COMPAT` from human ratings instead of the hand-set prior
- [ ] Replace component C with an embedding or NLI coherence scorer
- [ ] Sentiment-only baseline and a pretrained-transformer comparison
- [ ] Response realiser: generate text conditioned on the selected strategy
- [ ] Human evaluation study with the rating schema in `feedback.py`
- [ ] Sensitivity analysis over the label mappings
- [ ] Safety layer: crisis detection and escalation before any user-facing use

## 16. References and licences

- Liu, S., Zheng, C., Demasi, O., Sabour, S., Li, Y., Yu, Z., Jiang, Y., Huang, M. (2021). *Towards Emotional Support Dialog Systems.* ACL. (ESConv)
- Rashkin, H., Smith, E. M., Li, M., Boureau, Y-L. (2019). *Towards Empathetic Open-domain Conversation Models: a New Benchmark and Dataset.* ACL. (EmpatheticDialogues)
- Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., Ravi, S. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions.* ACL.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML. (temperature scaling)
- Gal, Y., Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation.* ICML. (MC-dropout)

Check each dataset's licence before use or redistribution. The code's own licence is to be decided before any public release.
