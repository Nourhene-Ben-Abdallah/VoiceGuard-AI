import numpy as np
import pandas as pd

from vishing_detection.text.classify import full_metrics, make_tfidf, top_features, trunc
from vishing_detection.data.robocalls import per_campaign_rate, unique_transcripts
from vishing_detection.evaluation.real_world import compare_heads, robocall_summary
from vishing_detection.evaluation.robustness import call_metrics, call_scores


def test_trunc_keeps_first_25_words():
    t = " ".join(f"w{i}" for i in range(40))
    assert trunc(t).split()[-1] == "w24" and len(trunc(t).split()) == 25
    assert trunc("court") == "court"


def test_tfidf_and_top_features():
    X = ["please call back thank you"] * 6 + ["you must pay immediately euros"] * 6
    y = [0] * 6 + [1] * 6
    m = make_tfidf().fit(X, y)
    leg, fr = top_features(m, k=3)
    legit_words = set("please call back thank you".split()) | {"call back", "back thank", "thank you", "please call"}
    fraud_words = set("you must pay immediately euros".split()) | {"must pay", "pay immediately", "immediately euros", "you must"}
    assert set(leg[:5]) <= legit_words | {"you"}
    assert set(fr[:5]) <= fraud_words | {"you"}
    assert not (set(leg[:3]) & {"must", "pay", "immediately", "euros"})
    assert not (set(fr[:3]) & {"please", "call", "back", "thank"})


def test_full_metrics_perfect_and_confusion():
    r = full_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert r["accuracy"] == 1.0 and (r["tn"], r["tp"], r["fp"], r["fn"]) == (2, 2, 0, 0) and r["roc_auc"] == 1.0
    r = full_metrics([0, 0, 1, 1], [0.6, 0.2, 0.4, 0.9])
    assert (r["fp"], r["fn"]) == (1, 1)


def _robo():
    return pd.DataFrame({"norm": ["a", "a", "b", "c"], "campaign": ["x", "x", "y", "y"],
                         "p": [0.9, 0.9, 0.1, 0.8], "q": [0.9, 0.9, 0.9, 0.9]})


def test_unique_and_campaign_rate():
    u = unique_transcripts(_robo())
    assert len(u) == 3
    assert per_campaign_rate(u, "p").to_dict() == {"x": 1.0, "y": 0.5}


def test_robocall_summary_columns():
    s = robocall_summary(_robo(), {"M": "p"}, n_boot=100)
    assert s.loc[0, "taux"] == 0.75 and s.loc[0, "n_campagnes"] == 2


def test_compare_heads_one_directional():
    d = pd.DataFrame({"ref": [0.9] * 20, "aug": [0.9] * 10 + [0.1] * 10})
    r = compare_heads(d, "ref", "aug")
    assert (r["b_A_seul"], r["c_B_seul"]) == (10, 0) and r["p_value"] < 0.01


def test_call_scores_and_metrics():
    class H:
        def predict_proba(self, X):
            p = X[:, 0]
            return np.c_[1 - p, p]
    ids = ["a", "a", "b", "b", "c", "c", "d", "d"]
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    X = np.array([[0.1], [0.3], [0.9], [0.7], [0.8], [0.9], [0.2], [0.4]])
    calls = call_scores(H(), X, ids, labels)
    m = call_metrics(calls)
    assert m["faux_positifs_legit"] == 0.5 and m["detection_fraude"] == 0.5
