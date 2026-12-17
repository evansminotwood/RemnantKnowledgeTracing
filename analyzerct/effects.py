"""Treatment-effect models for the RCT: any R-style formula with a `treatment` term, logistic or linear.

For each model it reports
* for logistic, the treatment odds ratio (at the centered variables' means), with its CI,
* the treatment effect by g-computation (predict every event as treated and as control, average the difference),
  with a delta-method CI: in percentage points for a 0/1 outcome, in the outcome's own units otherwise,
* fit: AUC of the linear predictor (0/1 outcome) and R²: latent-scale var(eta) / (var(eta) + pi^2 / 3) for
  logistic (Nakagawa's marginal R² without random effects), the usual 1 - SSR/SST for linear,
under several standard-error types, so their CIs can be compared directly:
  model           inverse information (logistic) or sigma² (X'X)^-1 (linear); assumes independent events
  hc0             heteroskedasticity-robust sandwich
  student/class/problem   cluster-robust sandwich, one-way (CR1: G/(G-1) * (n-1)/(n-k) correction)
  student+problem two-way cluster-robust (Cameron-Gelbach-Miller): V_student + V_problem - V_student×problem
"""
import numpy as np
import pandas as pd

SE_TYPES = ["model", "hc0", "student", "class", "problem", "student+problem"]
Z = 1.959963984540054


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fit_logistic(X, y, tol=1e-10, max_iter=100):
    """Newton / IRLS maximum likelihood. Returns coefficients and the bread (X'WX)^-1."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = _sigmoid(X @ beta)
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    p = _sigmoid(X @ beta)
    return beta, np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))


def _meat(scores, groups):
    codes = pd.factorize(groups)[0]
    U = np.zeros((codes.max() + 1, scores.shape[1]))
    np.add.at(U, codes, scores)
    return U.T @ U, codes.max() + 1


def fit_linear(X, y):
    """Ordinary least squares. Returns coefficients and the bread (X'X)^-1."""
    bread = np.linalg.inv(X.T @ X)
    return bread @ (X.T @ y), bread


def _mean(family, eta):
    return _sigmoid(eta) if family == "logistic" else eta


def vcov(kind, X, y, beta, bread, clusters, family="logistic"):
    n, k = X.shape
    resid = y - _mean(family, X @ beta)
    scores = X * resid[:, None]
    if kind == "model":
        return bread if family == "logistic" else bread * (resid @ resid) / (n - k)
    if kind == "hc0":
        return bread @ (scores.T @ scores) @ bread

    def one_way(g):
        M, G = _meat(scores, g)
        return (G / (G - 1)) * ((n - 1) / (n - k)) * (bread @ M @ bread)

    if kind in ("student", "class", "problem"):
        return one_way(clusters[kind])
    if kind == "student+problem":
        both = pd.Series(clusters["student"]).astype(str) + "|" + pd.Series(clusters["problem"]).astype(str)
        V = one_way(clusters["student"]) + one_way(clusters["problem"]) - one_way(both.to_numpy())
        w, Q = np.linalg.eigh((V + V.T) / 2)   # the difference can be slightly non-PSD
        return (Q * np.clip(w, 0, None)) @ Q.T
    raise ValueError(kind)


def is_binary(y):
    return set(np.unique(y)) <= {0, 1}


def unit(y):
    """'pp' (percentage points) for a 0/1 outcome, else 'units' (the outcome's own)."""
    return "pp" if is_binary(y) else "units"


def analyze(data, formula, clusters, family="logistic", center=("control",), se_types=SE_TYPES):
    """Fit one model on `data` (a column per formula variable, no missing values) and return a long table (one row
    per SE type) plus fit statistics."""
    from formulaic import model_matrix
    from sklearn.metrics import roc_auc_score
    data = data.copy()
    for c in center:
        if c in data:
            data[c] = data[c] - data[c].mean()   # the treatment OR is at the centered variables' means
    mm = model_matrix(formula, data, na_action="raise")
    X, y = mm.rhs.to_numpy(dtype=float), mm.lhs.to_numpy(dtype=float).ravel()
    names = list(mm.rhs.columns)
    i_t = names.index("treatment")
    i_int = names.index("treatment:control") if "treatment:control" in names else None
    beta, bread = (fit_logistic if family == "logistic" else fit_linear)(X, y)
    eta = X @ beta
    u, scale = unit(y), (100 if is_binary(y) else 1)
    fitstats = {"n": len(y), "family": family, "formula": formula}
    if is_binary(y):
        fitstats["AUC (fixed effects)"] = roc_auc_score(y, eta)
    if family == "logistic":
        fitstats["R2"] = np.var(eta) / (np.var(eta) + np.pi ** 2 / 3)
        fitstats["log-likelihood"] = float(np.sum(y * eta - np.log1p(np.exp(eta))))
    else:
        fitstats["R2"] = 1 - np.sum((y - eta) ** 2) / np.sum((y - y.mean()) ** 2)

    # g-computation: everyone treated vs everyone control
    X1 = mm.rhs.model_spec.get_model_matrix(data.assign(treatment=1)).to_numpy(dtype=float)
    X0 = mm.rhs.model_spec.get_model_matrix(data.assign(treatment=0)).to_numpy(dtype=float)
    m1, m0 = _mean(family, X1 @ beta), _mean(family, X0 @ beta)
    rd = np.mean(m1 - m0)
    if family == "logistic":
        grad = (X1 * (m1 * (1 - m1))[:, None]).mean(0) - (X0 * (m0 * (1 - m0))[:, None]).mean(0)
    else:
        grad = (X1 - X0).mean(0)

    rows = []
    for kind in se_types:
        V = vcov(kind, X, y, beta, bread, clusters, family)
        se_rd = float(np.sqrt(grad @ V @ grad))
        row = {"se_type": kind,
               f"effect ({u})": scale * rd, f"SE ({u})": scale * se_rd,
               f"{u} lo": scale * (rd - Z * se_rd), f"{u} hi": scale * (rd + Z * se_rd),
               f"{u} ± (half-width)": scale * Z * se_rd, f"{u} CI width": scale * 2 * Z * se_rd,
               f"{u} p": 2 * (1 - _norm_cdf(abs(rd / se_rd)))}
        if family == "logistic":
            se_b = np.sqrt(V[i_t, i_t])
            row |= {"treatment OR": np.exp(beta[i_t]), "OR lo": np.exp(beta[i_t] - Z * se_b),
                    "OR hi": np.exp(beta[i_t] + Z * se_b),
                    "OR CI width": np.exp(beta[i_t] + Z * se_b) - np.exp(beta[i_t] - Z * se_b),
                    "OR p": 2 * (1 - _norm_cdf(abs(beta[i_t] / se_b)))}
        if i_int is not None:
            se_i = np.sqrt(V[i_int, i_int])
            b, f = beta[i_int], (np.exp if family == "logistic" else (lambda v: v))
            label = "interaction OR" if family == "logistic" else "interaction coef"
            row |= {label: f(b), "int lo": f(b - Z * se_i), "int hi": f(b + Z * se_i),
                    "int p": 2 * (1 - _norm_cdf(abs(b / se_i)))}
        rows.append(row)
    return pd.DataFrame(rows), fitstats


def _norm_cdf(z):
    from math import erf, sqrt
    return 0.5 * (1 + erf(z / sqrt(2)))


def raw_difference(y, t):
    """Difference in means with the textbook SE, as a reference point for every CI above."""
    u, scale = unit(y), (100 if is_binary(y) else 1)
    m1, m0 = y[t == 1].mean(), y[t == 0].mean()
    n1, n0 = (t == 1).sum(), (t == 0).sum()
    se = np.sqrt(y[t == 1].var() / n1 + y[t == 0].var() / n0)
    return {f"effect ({u})": scale * (m1 - m0), f"SE ({u})": scale * se, f"{u} lo": scale * (m1 - m0 - Z * se),
            f"{u} hi": scale * (m1 - m0 + Z * se), f"{u} ± (half-width)": scale * Z * se,
            f"{u} CI width": scale * 2 * Z * se,
            "treated mean": m1, "control mean": m0, "n treated": int(n1), "n control": int(n0)}
