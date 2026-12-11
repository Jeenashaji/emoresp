import sys, json; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from emoresp.data import load_esconv, load_empathetic, load_goemotions
from emoresp.schema import *


def test_esconv(tmp_path):
    d = [{"emotion_type": "anxiety", "dialog": [
        {"speaker": "usr", "content": "I'm scared about exams.", "annotation": {}},
        {"speaker": "sys", "content": "That sounds stressful.", "annotation": {"strategy": "Affirmation and Reassurance"}},
        {"speaker": "usr", "content": "Yes.", "annotation": {"feedback": "5"}}]}]
    f = tmp_path / "ESConv.json"; f.write_text(json.dumps(d))
    ex = load_esconv(str(f)); assert len(ex) == 1
    assert ex[0].strategy == STRAT_I["acknowledge"] and ex[0].feedback == 1.0 and ex[0].emotion[EMO_I["fear"]] == 1


def test_empathetic_folder(tmp_path):
    (tmp_path / "train.csv").write_text("conv_id,utterance_idx,context,prompt,speaker_idx,utterance,selfeval,tags\n"
        "c1,1,lonely,p,1,I miss home_comma_ a lot,5,\nc1,2,lonely,p,2,I'm sorry to hear that.,5,\n")
    ex = load_empathetic(str(tmp_path)); assert len(ex) == 1
    assert ex[0].emotion[EMO_I["longing"]] == 1 and ex[0].context[0][1] == "I miss home, a lot"


def test_goemotions(tmp_path):
    (tmp_path / "emotions.txt").write_text("admiration\namusement\nanger\n")
    (tmp_path / "train.tsv").write_text("I am furious\t2\tabc\nWow lovely\t0,1\tdef\n")
    ex = load_goemotions(str(tmp_path)); assert len(ex) == 2
    assert ex[0].emotion[EMO_I["anger"]] == 1 and ex[1].emotion[EMO_I["joy"]] == 1
