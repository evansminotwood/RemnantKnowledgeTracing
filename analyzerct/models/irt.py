"""Item response theory (2PL): P(correct | student s, problem i) = sigmoid(a_i * (theta_s - b_i)).

Fit: theta ~ N(0, 1), light ridge penalties on b and log(a), full-batch Adam on the remnant. Problems seen fewer than
MIN_COUNT times share one "unknown problem" parameter set (problem_id -1), like the DKT-P problem vocabulary.

Predict: for each target log, the student's ability is the MAP estimate of theta from their previous HISTORY scored
logs with the item parameters held fixed (Newton's method), and the prediction is sigmoid(a * (theta - b)) for the
target problem. Only logs before the target are used. Students with no earlier log get theta = 0 (the prior mean).

Parameters are saved as irt_params.csv (problem_id, b, a, n_train), the same table analyze_rct writes.
"""
import numpy as np
import pandas as pd
import torch

from .. import log
from . import positions

FILE = "irt_params.csv"
MIN_COUNT = 10    # rarer problems share the "unknown problem" parameters
EPOCHS = 300
LR = 0.05
L2_B, L2_LOGA = 0.01, 1.0
HISTORY = 200     # earlier logs used to estimate a student's ability
NEWTON_ITERS = 15


def fit(remnant, device="cpu", seed=0):
    torch.manual_seed(seed)
    counts = remnant["problem_id"].value_counts()
    vocab = {p: i + 1 for i, p in enumerate(sorted(counts[counts >= MIN_COUNT].index))}
    items = torch.tensor(remnant["problem_id"].map(vocab).fillna(0).astype(int).to_numpy(), device=device)
    user_codes, users = pd.factorize(remnant["user_id"])
    u = torch.tensor(user_codes, device=device)
    y = torch.tensor(remnant["correct"].to_numpy(), dtype=torch.float32, device=device)
    n_items, n = len(vocab) + 1, len(remnant)
    log(f"[IRT] fitting 2PL on {n:,} logs | {len(users):,} students | {n_items - 1:,} problems (+1 pooled unknown)")

    theta = torch.zeros(len(users), device=device, requires_grad=True)
    b = torch.zeros(n_items, device=device, requires_grad=True)
    log_a = torch.zeros(n_items, device=device, requires_grad=True)
    opt = torch.optim.Adam([theta, b, log_a], lr=LR)
    bce = torch.nn.BCEWithLogitsLoss(reduction="sum")
    for epoch in range(1, EPOCHS + 1):
        opt.zero_grad()
        logits = torch.exp(log_a[items]) * (theta[u] - b[items])
        loss = (bce(logits, y) + 0.5 * (theta ** 2).sum() + 0.5 * L2_B * (b ** 2).sum()
                + 0.5 * L2_LOGA * (log_a ** 2).sum()) / n
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % 50 == 0 or epoch == EPOCHS:
            log(f"[IRT] epoch {epoch}/{EPOCHS} loss {loss.item():.4f}")
    with torch.no_grad():
        m, s = theta.mean(), theta.std()
        b_out = (b - m) / s
        a_out = torch.exp(log_a) * s
        n_unknown = int(counts[counts < MIN_COUNT].sum())
        if n_unknown == 0 and vocab:
            b_out[0], a_out[0] = b_out[1:].median(), a_out[1:].median()
    return pd.DataFrame({"problem_id": [-1] + list(vocab), "b": b.detach().cpu().numpy(),
                         "a": torch.exp(log_a).detach().cpu().numpy(),
                         "n_train": [int(counts[counts < MIN_COUNT].sum())] + [int(counts[p]) for p in vocab]})


def save(table, path):
    table.to_csv(path, index=False)


def load(path):
    return pd.read_csv(path)


def _item_arrays(table, problem_ids):
    t = table.set_index("problem_id")
    unknown = t.loc[-1]
    ids = pd.Series(problem_ids)
    return ids.map(t["a"]).fillna(unknown["a"]).to_numpy(), ids.map(t["b"]).fillna(unknown["b"]).to_numpy()


def forward(df, target_pos, table, chunk=20000):
    """P(correct) for each target row of df (sorted by user, order), from the student's previous HISTORY rows."""
    a_all, b_all = _item_arrays(table, df["problem_id"].to_numpy())
    y_all = df["correct"].to_numpy().astype(float)
    start = pd.Series(np.arange(len(df))).groupby(df["user_id"].to_numpy()).transform("min").to_numpy()
    theta = np.zeros(len(target_pos))
    for c in range(0, len(target_pos), chunk):
        te = target_pos[c:c + chunk]
        idx = te[:, None] - HISTORY + np.arange(HISTORY)[None, :]
        mask = idx >= start[te][:, None]
        idx = np.where(mask, idx, 0)
        A, B, Y = a_all[idx] * mask, b_all[idx], y_all[idx]
        th = np.zeros(len(te))
        for _ in range(NEWTON_ITERS):
            p = 1 / (1 + np.exp(-np.clip(A * (th[:, None] - B), -30, 30)))
            grad = (A * (Y - p) * mask).sum(1) - th
            hess = -(A ** 2 * p * (1 - p) * mask).sum(1) - 1
            th = np.clip(th - grad / hess, -6, 6)
        theta[c:c + chunk] = th
    return 1 / (1 + np.exp(-np.clip(a_all[target_pos] * (theta - b_all[target_pos]), -30, 30)))


def predict(history, target_ids, table):
    pos = positions(history, target_ids)
    rows = np.flatnonzero(pos >= 0)
    out = np.full(len(pos), np.nan)
    out[rows] = forward(history, pos[rows], table)
    return out
