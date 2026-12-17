"""The treatment-effect model, from a YAML file (--model-config): family, formula and which variables to center.

The formula is R-style (formulaic). Its names are
  outcome, treatment   the trial's outcome and 0/1 condition (schema.yaml says which columns)
  control              each knowledge-tracing model's prediction in turn; the Unadjusted row drops every term with it
  user, problem, prior5   the schema's rct_data columns (`class` is a Python keyword: use the column's own name)
  any other name       a column of rct_data, carried through as is
"""
from pathlib import Path

DEFAULT = {"family": "logistic", "formula": "outcome ~ treatment * control", "center": ["control"]}
FAMILIES = ("logistic", "linear")
PROVIDED = {"outcome", "treatment", "control", "user", "problem", "class", "prior5"}


def config(path=None):
    cfg = dict(DEFAULT)
    if path is not None:
        import yaml
        user = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(user) - set(DEFAULT)
        if unknown:
            raise SystemExit(f"{path}: unknown setting(s) {sorted(unknown)}; expected {list(DEFAULT)}")
        cfg.update(user)
    if cfg["family"] not in FAMILIES:
        raise SystemExit(f"model family must be one of {FAMILIES}, got {cfg['family']!r}")
    if isinstance(cfg["center"], str):
        cfg["center"] = [cfg["center"]]
    cfg["center"] = list(cfg["center"] or [])
    f = _formula(cfg["formula"])
    if [str(t) for t in f.lhs] != ["outcome"]:
        raise SystemExit(f"the formula's left side must be `outcome`, got {cfg['formula']!r}")
    if "treatment" not in [str(t) for t in f.rhs]:
        raise SystemExit(f"the formula must have a plain `treatment` term, got {cfg['formula']!r}")
    return cfg


def _formula(text):
    from formulaic import Formula
    try:
        return Formula(text)
    except Exception as e:   # formulaic raises several parser errors
        raise SystemExit(f"cannot read the formula {text!r}: {e}")


def extra_columns(cfg):
    """rct_data columns the formula uses beyond the ones the tool provides."""
    return sorted(_formula(cfg["formula"]).required_variables - PROVIDED)


def uses_control(cfg):
    return "control" in _formula(cfg["formula"]).required_variables


def without_control(formula):
    """The formula with every term that involves `control` dropped (the Unadjusted model)."""
    f = _formula(formula)
    terms = [t for t in f.rhs if "control" not in {str(x) for x in t.factors}]
    names = [str(t) for t in terms]
    rhs = " + ".join(n for n in names if n != "1") or "1"
    if "1" not in names:
        rhs += " - 1"
    return f"outcome ~ {rhs}"
