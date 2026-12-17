import pandas as pd
import pytest

import analyzeRCT
from conftest import ROOT
from analyzerct.models import dkt

SPEC = "id,discrete_score,skill_id/problem_id,user_xid"


def _run(files, out, *flags, schema=None):
    argv = [str(files / "remnant.csv"), SPEC, str(files / "rct_students.csv"), str(files / "rct_data.csv"),
            *flags, "--out", str(out), "--schema", str(schema or out.parent / f"{out.name}_schema.yaml")]
    analyzeRCT.main(argv)


def test_stops_until_unsure_columns_are_filled_in(files, tmp_path):
    rct = pd.read_csv(files / "rct_data.csv").rename(columns={"condition": "strategy"})
    rct["strategy"] = rct["strategy"].map({0: "[]", 1: "[TS1]"})
    rct.to_csv(tmp_path / "rct_data.csv", index=False)
    for f in ["remnant.csv", "rct_students.csv"]:
        (tmp_path / f).write_bytes((files / f).read_bytes())
    schema = tmp_path / "schema.yaml"
    with pytest.raises(SystemExit, match="rct_data.treatment"):
        _run(tmp_path, tmp_path / "out", "--Prior5", schema=schema)
    assert schema.exists() and not (tmp_path / "out").exists()

    schema.write_text(schema.read_text().replace("  treatment: ", "  treatment: strategy != '[]'", 1))
    _run(tmp_path, tmp_path / "out", "--Prior5", schema=schema)
    pred = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert pred["treatment"].mean() == pytest.approx(rct["strategy"].ne("[]").mean())


def test_every_model_end_to_end(files, tmp_path, monkeypatch):
    monkeypatch.setattr(dkt, "EPOCHS", 3)
    out = tmp_path / "out"
    flags = ["--Prior5", "--BKT", "--DKT", "--DKT-P", "--IRT"]
    _run(files, out, *flags)
    for f in ["schema.yaml", "predictions.csv", "effects.csv", "summary.md", "models/bkt_params.csv",
              "models/dkt_models.pt", "models/irt_params.csv"]:
        assert (out / f).exists(), f
    pred = pd.read_csv(out / "predictions.csv")
    for c in ["prior5", "bkt", "dkt", "dkt_p", "irt"]:
        assert pred[c].notna().mean() > 0.9 and pred[c].dropna().between(0, 1).all(), c
    eff = pd.read_csv(out / "effects.csv")
    assert set(eff["control"]) == {"Unadjusted", "Prior5", "BKT", "DKT", "DKT-P", "IRT"}
    assert "| DKT-P |" in (out / "summary.md").read_text()

    # a second run into the same folder reuses the trained models
    before = (out / "models" / "dkt_models.pt").stat().st_mtime
    _run(files, out, "--DKT", "--DKT-P")
    assert (out / "models" / "dkt_models.pt").stat().st_mtime == before


def test_dkt_grid_search_and_retraining(files, tmp_path):
    out = tmp_path / "out"
    cfg = tmp_path / "dkt.yaml"
    cfg.write_text("DKT:\n  hidden_dim: [8, 16]\n  num_layers: [1, 2]\ntraining:\n  epochs: 2\n")
    _run(files, out, "--DKT", "--dkt-config", str(cfg))
    g = pd.read_csv(out / "models" / "dkt_grid.csv")
    assert len(g) == 4 and set(g["num_layers"]) == {1, 2}

    # same settings: the saved model is reused
    before = (out / "models" / "dkt_models.pt").stat().st_mtime
    _run(files, out, "--DKT", "--dkt-config", str(cfg))
    assert (out / "models" / "dkt_models.pt").stat().st_mtime == before

    # changed settings: retrained, and the grid file shows only the new run
    cfg.write_text("DKT:\n  hidden_dim: 8\ntraining:\n  epochs: 1\n")
    _run(files, out, "--DKT", "--dkt-config", str(cfg))
    assert len(pd.read_csv(out / "models" / "dkt_grid.csv")) == 1


def test_dkt_config_rejects_unknown_settings(tmp_path):
    cfg = tmp_path / "dkt.yaml"
    cfg.write_text("DKT:\n  hiden_dim: 8\n")
    with pytest.raises(SystemExit, match="hiden_dim"):
        dkt.config(cfg)
    assert dkt.config(ROOT / "dkt.yaml") == dkt.config()   # the example file is the defaults


def test_cold_start(files, tmp_path):
    out = tmp_path / "out"
    _run(files, out, "--Prior5", "--BKT", "--cold-start")
    pred = pd.read_csv(out / "predictions.csv")
    assert pred["target_opportunity"].notna().mean() > 0.9 and (pred["target_opportunity"] >= 0).all()
    cs = pd.read_csv(out / "cold_start.csv")
    assert {"earlier attempts", "events", "BKT AUC", "Prior5 AUC"} <= set(cs.columns)
    assert "## Cold start" in (out / "summary.md").read_text()


def test_model_config_linear_with_a_covariate(files, tmp_path):
    out = tmp_path / "out"
    cfg = tmp_path / "model.yaml"
    cfg.write_text("family: linear\nformula: outcome ~ treatment * control + prior_5_across\n")
    _run(files, out, "--Prior5", "--BKT", "--model-config", str(cfg))
    eff = pd.read_csv(out / "effects.csv")
    assert set(eff["control"]) == {"Unadjusted", "Prior5", "BKT"} and set(eff["family"]) == {"linear"}
    assert "treatment OR" not in eff and "interaction coef" in eff
    text = (out / "summary.md").read_text()
    assert "outcome ~ treatment * control + prior_5_across" in text and "odds ratio" not in text

    # a continuous outcome is kept as is
    rct = pd.read_csv(files / "rct_data.csv")
    rct["next_problem_across"] = rct["prior_5_across"] * 10
    for f in ["remnant.csv", "rct_students.csv"]:
        (tmp_path / f).write_bytes((files / f).read_bytes())
    rct.to_csv(tmp_path / "rct_data.csv", index=False)
    cfg.write_text("family: linear\n")
    _run(tmp_path, tmp_path / "out2", "--Prior5", "--model-config", str(cfg), schema=out.parent / "out_schema.yaml")
    assert "effect (units)" in pd.read_csv(tmp_path / "out2" / "effects.csv")
    assert "outcome units" in (tmp_path / "out2" / "summary.md").read_text()
