# data/  (put the downloads here; nothing is downloaded automatically)

    data/
      esconv/ESConv.json                      <- ESConv   (REQUIRED, main dataset)
      empathetic_dialogues/train.csv          <- EmpatheticDialogues (recommended)
                           valid.csv
                           test.csv
      goemotions/train.tsv                    <- GoEmotions (optional)
                 dev.tsv
                 test.tsv
                 emotions.txt

## 1. ESConv  (main)
Repo: https://github.com/thu-coai/Emotional-Support-Conversation
File to take: **ESConv.json** (repo root, ~1,300 dialogues). Copy it to `data/esconv/ESConv.json`.
Gives: per-turn supporter strategy + seeker feedback -> strategy head, proxy need labels, human-feedback signal.
Licence: check the repo (research use; I recall CC BY-NC).

## 2. EmpatheticDialogues  (emotion supervision)
Download: https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz
Unpack; take **train.csv, valid.csv, test.csv** from the `empatheticdialogues/` folder into `data/empathetic_dialogues/`.
(We re-split by dialogue ourselves, so all three files are loaded and merged.)
Gives: a situation-level emotion label (32 -> 9 coarse emotions via `schema.ED_EMOTION_MAP`).

## 3. GoEmotions  (optional: extra emotion supervision, single-turn Reddit comments)
Repo: https://github.com/google-research/google-research/tree/master/goemotions
Files to take from its `data/` folder: **train.tsv, dev.tsv, test.tsv, emotions.txt** -> `data/goemotions/`.
Gives: 27 emotion labels -> 9 (via `schema.GO_EMOTION_MAP`). No dialogue context, no responses: only the emotion head learns from it.
Note: it is large (~58k comments) and will dominate a merged dataset; use it for emotion pretraining or subsample.

Verify licences before use; I wrote the loaders from memory of these formats, so if a loader errors, print one raw row
and adjust the column/key names at the top of the loader in `src/emoresp/data.py`.
