import numpy as np
import pandas as pd
import pytest

from analyzerct import effects, regression
from conftest import ROOT


def _clusters(n):
    return {"student": np.arange(n) // 4, "class": np.arange(n) // 100, "problem": np.arange(n) % 50}


@pytest.mark.parametrize("family", ["logistic", "linear"])
def test_unadjusted_effect_is_the_raw_difference(family):
    rng = np.random.default_rng(1)
    t = rng.integers(0, 2, 4000)
    y = (rng.random(4000) < 0.5 + 0.1 * t).astype(float)
    res, _ = effects.analyze(pd.DataFrame({"outcome": y, "treatment": t}), "outcome ~ treatment", _clusters(4000),
                             family)
    raw = effects.raw_difference(y, t)
    assert np.allclose(res["effect (pp)"], raw["effect (pp)"])
    model = res.set_index("se_type").loc["model"]
    assert abs(model["SE (pp)"] - raw["SE (pp)"]) < 0.05
    assert ("treatment OR" in res) == (family == "logistic")


def test_a_good_control_narrows_the_ci():
    rng = np.random.default_rng(2)
    n = 4000
    t, x = rng.integers(0, 2, n), rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.3 * t + 2 * x)))).astype(float)
    d = pd.DataFrame({"outcome": y, "treatment": t, "control": x})
    c = {"student": np.arange(n), "class": np.arange(n), "problem": np.arange(n)}
    without, _ = effects.analyze(d, "outcome ~ treatment", c, se_types=["model"])
    with_x, fit = effects.analyze(d, "outcome ~ treatment * control", c, se_types=["model"])
    assert with_x["pp ± (half-width)"].iloc[0] < without["pp ± (half-width)"].iloc[0]
    assert fit["AUC (fixed effects)"] > 0.8
    assert "interaction OR" in with_x


def test_linear_on_a_continuous_outcome_recovers_the_effect():
    rng = np.random.default_rng(3)
    n = 4000
    t, x = rng.integers(0, 2, n), rng.normal(size=n)
    y = 2.5 * t + 3 * x + rng.normal(size=n)
    d = pd.DataFrame({"outcome": y, "treatment": t, "control": x, "z": rng.normal(size=n)})
    res, fit = effects.analyze(d, "outcome ~ treatment * control + z", _clusters(n), "linear")
    r = res.set_index("se_type").loc["student"]
    assert r["units lo"] < 2.5 < r["units hi"] and "AUC (fixed effects)" not in fit and fit["R2"] > 0.8


def test_model_config():
    assert regression.config(ROOT / "model.yaml") == regression.config()   # the example file is the defaults
    assert regression.without_control("outcome ~ treatment * control + z") == "outcome ~ treatment + z"
    assert regression.without_control("outcome ~ treatment:control + treatment - 1") == "outcome ~ treatment - 1"
    assert regression.extra_columns({"formula": "outcome ~ treatment * control + prior_5_across + C(class_id)"}) == \
        ["class_id", "prior_5_across"]


@pytest.mark.parametrize("text, match", [("family: probit", "family"), ("formual: x", "formual"),
                                         ("formula: y ~ treatment", "left side"),
                                         ("formula: outcome ~ control", "treatment")])
def test_model_config_rejects_bad_settings(tmp_path, text, match):
    cfg = tmp_path / "model.yaml"
    cfg.write_text(text)
    with pytest.raises(SystemExit, match=match):
        regression.config(cfg)
