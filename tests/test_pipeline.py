"""Tests d'intégration des étapes sur un mini-jeu synthétique, avec un faux extracteur à la place de XLS-R (sans GPU)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

pytest.importorskip("librosa")
pytest.importorskip("pyarrow")

from vishing_detection.audio import degradations as A
from vishing_detection.audio.calibration import (CAL_FEATS, choose_best, filter_grid, grid_distance,
                                                 scaled_variants)
from vishing_detection.audio.conditions import NB05_CONDITIONS, build_conditions
from vishing_detection.audio.embeddings import embed_items
from vishing_detection.audio.indicators import FEATS
from vishing_detection.audio.segment import segment_bounds
from vishing_detection.pipeline import new_stages as NS

SR = 16000


# ------------------------------------------------------------ faux extracteur
def fake_wave_embedding(y):
    S = np.abs(np.fft.rfft(y[:SR])) ** 2 + 1e-12
    f = np.fft.rfftfreq(len(y[:SR]), 1 / SR)
    tot = S.sum()
    return np.array([np.log(np.mean(y**2) + 1e-9), S[f > 4000].sum() / tot, S[f < 1000].sum() / tot,
                     np.abs(y).max(), np.mean(np.abs(np.diff(y))), np.std(y), S[(f > 300) & (f < 3400)].sum() / tot,
                     np.mean(np.sign(y[1:]) != np.sign(y[:-1]))], dtype=np.float32)


class FakeXLSR:
    def __init__(self, *a, **k):
        pass

    def embed_items(self, items, transform=None, log_every=0):
        return embed_items(fake_wave_embedding, items, transform, 0)

    def close(self):
        pass


# ------------------------------------------------------------ mini-jeu de données
def _wave(label, dur, rng):
    t = np.arange(int(dur * SR)) / SR
    y = 0.3 * np.sin(2 * np.pi * 300 * t) * (1 + 0.5 * np.sin(2 * np.pi * 2 * t))
    if label == 1:                                       # « fraude » : plus de hautes fréquences
        y = y + 0.15 * np.sin(2 * np.pi * 5000 * t) + 0.02 * rng.standard_normal(len(t))
    return y.astype(np.float32)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("vishing")
    rng = np.random.default_rng(0)
    audio = root / "audio"
    audio.mkdir()
    calls, segs = [], []
    for label in (0, 1):
        for split, n in (("train", 12), ("validation", 4), ("test", 8)):
            for i in range(n):
                sid = f"L{label}_{split}_{i}"
                sf.write(audio / f"{sid}.wav", _wave(label, 11, rng), SR)
                calls.append({"sample_id": sid, "label": label, "language": "en" if i % 2 else "fr", "split": split,
                              "duration_sec": 11.0, "audio_path": f"/autre/machine/{sid}.wav"})
                for k, (s, e) in enumerate([(0.0, 10.0), (1.0, 11.0)]):
                    segs.append({"segment_id": f"{sid}_{k}", "sample_id": sid, "label": label, "split": split,
                                 "audio_path": f"/autre/machine/{sid}.wav", "start_sec": s, "end_sec": e})
    man, seg = pd.DataFrame(calls), pd.DataFrame(segs)
    d = root / "d"
    d.mkdir()
    man.to_parquet(d / "manifest.parquet")
    seg.to_parquet(d / "segments.parquet")
    from vishing_detection.pipeline.common import attach_audio_paths
    sa = attach_audio_paths(seg, audio)
    E = embed_items(fake_wave_embedding, [(r.abs_path, r.start_sec, r.end_sec, "x") for r in sa.itertuples()], None, 0)
    pd.DataFrame({"segment_id": seg.segment_id, "embedding": list(E)}).to_parquet(d / "embeddings.parquet")

    p = {
        "seed": 42,
        "paths": dict(manifest=str(d / "manifest.parquet"), segments=str(d / "segments.parquet"),
                      embeddings=str(d / "embeddings.parquet"), audio_root=str(audio), models_dir=str(root / "models"),
                      features_dir=str(root / "features"), metrics_dir=str(root / "metrics"),
                      robocall_audio_dir=str(root / "robo"), transcripts="", transcripts_noisy=""),
        "text": {"trunc_words": 25, "max_len": 256, "batch_size": 64},
        "robocalls": {"threshold": 0.5, "n_boot": 100},
        "robocalls_audio_full": dict(languages=["en", "zh"], n_files=None, suffixes=None, window=10, hop=5,
                                     max_segments=12, min_tail=None, use_augmented_head=False),
        "robocalls_audio_sample": dict(languages=["en"], n_files=None, suffixes=["_normalized.wav", "_left.wav"],
                                       window=10, hop=10, max_segments=4, min_tail=3, use_augmented_head=True),
        "augment": {"n_copies": 2},
        "robustness": {"n_per_class": 6, "threshold": 0.5, "babble_pool": 6, "mulaw_normalize": False},
        "narrowband": {"n_per_class": 6, "n_calibration_calls": 4, "wider": 1.25, "narrower": 0.8},
    }
    return {"p": p, "root": root}


@pytest.fixture(autouse=True)
def _fake_xlsr(monkeypatch):
    monkeypatch.setattr(NS, "XLSR", FakeXLSR)


# ------------------------------------------------------------ logique pure
def test_segment_bounds_notebook04_protocol():
    assert segment_bounds(25, 10, 5) == [(0.0, 10.0), (5.0, 15.0), (10.0, 20.0), (15.0, 25.0)]
    assert segment_bounds(7, 10, 5) == [(0.0, 7.0)]                    # plus court qu'une fenêtre
    assert len(segment_bounds(600, 10, 5, max_segments=12)) == 12


def test_segment_bounds_notebook08_protocol():
    assert segment_bounds(25, 10, 10, 4, min_tail=3) == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)]
    assert segment_bounds(12, 10, 10, 4, min_tail=3) == [(0.0, 10.0)]  # reste de 2 s ignoré
    assert segment_bounds(9, 10, 10, 4, min_tail=3) == [(0.0, 9.0)]
    assert segment_bounds(2, 10, 10, 4, min_tail=3) == []              # trop court : ignoré
    assert len(segment_bounds(300, 10, 10, 4, min_tail=3)) == 4


def test_calibration_grid_and_choice():
    grid = filter_grid()
    assert len(grid) == 40 and len({(g["hp"], g["lp"], g["order"]) for g in grid}) == 40
    target, scale = {"hf_ratio_db": -47.0, "tel_band_ratio": 0.49}, {"hf_ratio_db": 5.0, "tel_band_ratio": 0.1}
    rows = [{**g, "hf_ratio_db": -40.0 - i * 0.2, "tel_band_ratio": 0.3 + i * 0.005} for i, g in enumerate(grid)]
    for r in rows:
        r["distance"] = grid_distance(r, target, scale)
    best = choose_best(rows)
    assert best["distance"] == min(r["distance"] for r in rows)
    v = scaled_variants(best)
    assert v["plus_large"]["lp"] >= v["calibre"]["lp"] >= v["plus_etroit"]["lp"]
    assert set(CAL_FEATS) == {"hf_ratio_db", "tel_band_ratio"}


def test_build_conditions_all_valid():
    rng = A.rng_for("t")
    y = (0.3 * np.sin(2 * np.pi * 300 * np.arange(SR * 2) / SR)).astype(np.float32)
    pool = [y, y * 0.5, y * 0.8, y * 0.3, y]
    conds = build_conditions(pool, mulaw_normalize=False)
    assert conds["propre"] is None and set(NB05_CONDITIONS) <= set(conds)
    for name, fn in conds.items():
        if fn is not None:
            out = fn(y, A.rng_for(name))
            assert len(out) == len(y) and np.isfinite(out).all(), name


# ------------------------------------------------------------ intégration, dans l'ordre du pipeline
def test_augment_then_train_heads(env):
    p = env["p"]
    NS.stage_augment_train(p)
    aug = pd.read_parquet(Path(p["paths"]["features_dir"]) / "train_aug_embeddings.parquet")
    assert len(aug) == 2 * 48 and set(aug.recipe) <= set(A.RECIPES) and aug["copy"].nunique() == 2
    NS.stage_train_audio_augmented(p)
    m = json.loads((Path(p["paths"]["metrics_dir"]) / "metrics_audio_heads.json").read_text())
    assert m["reference"]["auc_test"] > 0.9 and m["n_train_aug"] == len(aug)
    assert (Path(p["paths"]["models_dir"]) / "head_audio_augmentee.joblib").exists()


def test_eval_robustness_outputs(env):
    p = env["p"]
    NS.stage_eval_robustness(p)
    mdir = Path(p["paths"]["metrics_dir"])
    j = json.loads((mdir / "metrics_channel_robustness.json").read_text())
    assert j["n_calls"] == 12 and list(j["results"]) == NB05_CONDITIONS
    assert {"detection_fraude", "faux_positifs_legit", "accuracy", "auc"} <= set(j["results"]["propre"])
    t = pd.read_csv(mdir / "07_resultats_robustesse.csv")
    assert set(t.tete) == {"reference", "augmentee"} and t.condition.nunique() == 9 and len(t) == 18
    mc = json.loads((mdir / "robustness_mcnemar.json").read_text())
    assert set(mc) == set(t.condition) and all(0 <= v["p_value"] <= 1 for v in mc.values())


def test_audit_acoustic_outputs(env):
    p = env["p"]
    NS.stage_audit_acoustic(p)
    mdir = Path(p["paths"]["metrics_dir"])
    f = pd.read_parquet(Path(p["paths"]["features_dir"]) / "06_indicateurs_segments.parquet")
    assert len(f) == 48 and f.sample_id.is_unique
    auc = pd.read_csv(mdir / "06_auc_indicateurs_bruit.csv")
    assert {"indicateur", "auc_signe", "auc_oriente"} <= set(auc.columns) and (auc.auc_oriente >= 0.5).all()
    m = json.loads((mdir / "metrics_audit.json").read_text())
    assert {"indicateurs", "duree", "indicateurs_plus_duree"} <= set(m)


def _robo_meta(root):
    rng = np.random.default_rng(1)
    d = root / "robo_src"
    d.mkdir(exist_ok=True)
    spec = [("a_normalized.wav", 25, "en", "x", "cmp1"), ("b_normalized.wav", 2, "en", "y", "cmp1"),
            ("c_left.wav", 12, "en", "x", "cmp2"),            # même transcription que a : doublon
            ("d_normalized.wav", 9, "en", "z", "cmp2"), ("e_normalized.wav", 11, "zh", "w", "cmp3"),
            ("f_other.wav", 11, "en", "v", "cmp3")]            # suffixe non retenu par le protocole 08
    rows, paths = [], {}
    for fn, dur, lang, norm, camp in spec:
        sf.write(d / fn, _wave(1, dur, rng), SR)
        paths[fn] = str(d / fn)
        rows.append({"file_name": fn, "language": lang, "norm": norm, "campaign": camp, "text": norm, "transcript": norm})
    return pd.DataFrame(rows), paths


def test_robocalls_audio_sample_alignment(env, monkeypatch):
    """Protocole du notebook 08 : les indicateurs doivent rester alignés sur les bons fichiers quand un fichier est ignoré."""
    p, root = env["p"], env["root"]
    meta, paths = _robo_meta(root)
    monkeypatch.setattr(NS, "load_metadata", lambda **kw: meta.copy())
    monkeypatch.setattr(NS, "download_audio", lambda m, dst: m.assign(wav=m.file_name.map(paths)))
    p["robocalls_audio_sample"]["n_files"] = None
    NS.stage_eval_robocalls_audio_sample(p)

    feats, mdir = Path(p["paths"]["features_dir"]), Path(p["paths"]["metrics_dir"])
    ind = pd.read_parquet(feats / "robocall_indicators_sample.parquet")
    # b (2 s) n'a aucune fenêtre ; f_other est exclu par le suffixe ; e est en mandarin
    assert list(ind.file_name) == ["a_normalized.wav", "c_left.wav", "d_normalized.wav"]
    assert ind[FEATS].notna().all().all() and len(ind) == 3
    sc = pd.read_csv(mdir / "scores_robocalls_audio_sample.csv")
    assert list(sc.file_name) == ["a_normalized.wav", "c_left.wav", "d_normalized.wav"]
    assert list(sc["unique"]) == [True, False, True] and {"p_reference", "p_augmentee"} <= set(sc.columns)
    j = json.loads((mdir / "metrics_robocall_audio_sample.json").read_text())
    assert j["counts"]["segments"] == 3 + 1 + 1 and j["counts"]["en_uniques"] == 2
    assert "mcnemar_ref_vs_aug_uniques" in j
    z = np.load(feats / "robocall_embeddings_sample.npz")
    assert z["embeddings"].shape == (5, 8) and list(z["seg_index"]) == [0, 1, 2, 0, 0]


def test_robocalls_audio_full_protocol(env, monkeypatch):
    p, root = env["p"], env["root"]
    meta, paths = _robo_meta(root)
    monkeypatch.setattr(NS, "load_metadata", lambda **kw: meta.copy())
    monkeypatch.setattr(NS, "download_audio", lambda m, dst: m.assign(wav=m.file_name.map(paths)))
    NS.stage_eval_robocalls_audio(p)
    j = json.loads((Path(p["paths"]["metrics_dir"]) / "metrics_robocall_audio_full.json").read_text())
    assert j["counts"]["fichiers"] == 6 and "mandarin" in j
    assert all("Audio augmentée" not in r["modele"] for r in j["tous_en"])    # tête augmentée désactivée dans ce protocole


def test_eval_narrowband_outputs(env):
    p = env["p"]
    NS.stage_eval_narrowband(p)
    mdir = Path(p["paths"]["metrics_dir"])
    j = json.loads((mdir / "metrics_calibrated_narrowband.json").read_text())
    assert set(j["variantes"]) == {"calibre", "plus_large", "plus_etroit"} and "avertissement" in j
    cond = {r["condition"] for r in j["resultats"]}
    assert cond == {"propre", "calibre", "plus_large", "plus_etroit"}
    grid = pd.read_csv(mdir / "calibration_grid.csv")
    assert len(grid) == 40 and grid.distance.is_monotonic_increasing


def test_cli_registry():
    from vishing_detection.pipeline.run_new_stage import STAGES, main
    assert len(STAGES) == 11
    with pytest.raises(SystemExit):
        main(["etape_inconnue"])


def test_audio_paths_prefer_manifest_then_fallback(tmp_path):
    from vishing_detection.pipeline.common import attach_audio_paths
    (tmp_path / "sub").mkdir()
    sf.write(tmp_path / "sub" / "x.wav", np.zeros(1600, dtype=np.float32), SR)
    df = pd.DataFrame({"audio_path": [str(tmp_path / "sub" / "x.wav"), "/ailleurs/x.wav"]})
    out = attach_audio_paths(df, tmp_path)                              # 1er : chemin valide ; 2e : résolu par nom
    assert out.abs_path.map(lambda p: Path(p).name).tolist() == ["x.wav", "x.wav"]
    with pytest.raises(FileNotFoundError):
        attach_audio_paths(pd.DataFrame({"audio_path": ["/introuvable/y.wav"]}), None)   # audio_root facultatif


def test_robocall_meta_reads_local_file(tmp_path):
    csv = tmp_path / "metadata.csv"
    pd.DataFrame({"file_name": ["a.wav"], "language": ["en"], "case_details": ["c1"],
                  "transcript": ["Hello  World"]}).to_csv(csv, index=False)
    p = {"external": {"root": str(tmp_path), "metadata": "metadata.csv"}, "text": {"trunc_words": 25}}
    m = NS._robocall_meta(p)
    assert m.norm.iloc[0] == "hello world" and m.campaign.iloc[0] == "c1"
