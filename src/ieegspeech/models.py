"""Three decoders and the cross-validation loop.

Every decoder is a function `fit(Xtr, ytr, Xva, yva, Xte, seed)` that returns the predicted
probability of speech for each test window and a small training record. Windows have the shape
(windows, bands, channels, times).
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1, 10)


def scale_by_train(Xtr, *others):
    """z-score every band and channel with the mean and SD of the training windows only."""
    mu = Xtr.mean(axis=(0, 3), keepdims=True)
    sd = Xtr.std(axis=(0, 3), keepdims=True) + 1e-6
    return [(X - mu) / sd for X in (Xtr, *others)]


# ------------------------------------------------------------------ logistic regression


def fit_logreg(Xtr, ytr, Xva, yva, Xte, seed=0, c_grid=C_GRID):
    """L2 logistic regression on the mean of each envelope over the window.

    The penalty is chosen by the log loss on the validation blocks.
    """
    Ftr, Fva, Fte = (X.mean(axis=-1).reshape(len(X), -1) for X in (Xtr, Xva, Xte))
    scaler = StandardScaler().fit(Ftr)
    Ftr, Fva, Fte = scaler.transform(Ftr), scaler.transform(Fva), scaler.transform(Fte)
    best = None
    for c in c_grid:
        model = LogisticRegression(C=c, max_iter=5000).fit(Ftr, ytr)
        loss = log_loss(yva, model.predict_proba(Fva)[:, 1], labels=[0, 1])
        if best is None or loss < best[0]:
            best = (loss, c, model)
    _, c, model = best
    return model.predict_proba(Fte)[:, 1], {"C": c}


# ------------------------------------------------------------------ networks


class CNN(nn.Module):
    """A small 1D CNN on the envelope time courses.

    The first convolution mixes all bands and channels into a few spatial filters. Two temporal
    convolutions look at how those filters change over the window, and average pooling gives one
    number per feature map.
    """

    def __init__(self, n_in, n_spatial=8, n_feat=16, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_in, n_spatial, kernel_size=1),
            nn.BatchNorm1d(n_spatial),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Conv1d(n_spatial, n_spatial, kernel_size=7, padding=3),
            nn.BatchNorm1d(n_spatial),
            nn.ELU(),
            nn.AvgPool1d(4),
            nn.Conv1d(n_spatial, n_feat, kernel_size=5, padding=2),
            nn.BatchNorm1d(n_feat),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(n_feat, 1),
        )

    def forward(self, x):  # (batch, bands * channels, times)
        return self.net(x).squeeze(-1)


class LSTM(nn.Module):
    """An LSTM that reads the envelopes step by step and averages its outputs over time."""

    def __init__(self, n_in, n_proj=32, n_hidden=32, dropout=0.5):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_in, n_proj), nn.ELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(n_proj, n_hidden, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_hidden, 1))

    def forward(self, x):  # (batch, bands * channels, times)
        h, _ = self.lstm(self.proj(x.transpose(1, 2)))
        return self.out(h.mean(dim=1)).squeeze(-1)


NETWORKS = {"cnn": CNN, "lstm": LSTM}


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def _tensor(X):
    return torch.as_tensor(X.reshape(len(X), -1, X.shape[-1]), dtype=torch.float32)


def _augment(x, drop=0.1, noise=0.1):
    """Drop whole input rows (one band of one channel) and add a little noise."""
    keep = (torch.rand(x.shape[0], x.shape[1], 1) > drop).float()
    return x * keep / (1 - drop) + noise * torch.randn_like(x)


def predict_net(model, X):
    """Probability of speech for windows X from a trained network."""
    model.eval()
    x = _tensor(X)
    if len(x) == 1:  # on ARM processors PyTorch cannot run an LSTM on a single window
        x = x.repeat(2, 1, 1)
    with torch.no_grad():
        return torch.sigmoid(model(x)).numpy()[: len(X)]


def fit_net(
    Xtr,
    ytr,
    Xva,
    yva,
    Xte,
    seed=0,
    arch="cnn",
    lr=3e-4,
    weight_decay=1e-2,
    batch=64,
    max_epochs=80,
    patience=12,
    size=(),
    keep_model=False,
):
    """Train a network until the validation loss stops improving, then predict the test windows.

    The weights of the epoch with the lowest validation loss are used. `size` replaces the default
    layer sizes of the network.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xtr, xva = _tensor(Xtr), _tensor(Xva)
    ttr = torch.as_tensor(ytr, dtype=torch.float32)
    tva = torch.as_tensor(yva, dtype=torch.float32)
    model = NETWORKS[arch](xtr.shape[1], *size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    record = {"train_loss": [], "val_loss": []}
    best, best_state, wait = np.inf, None, 0
    for _ in range(max_epochs):
        model.train()
        order = rng.permutation(len(xtr))
        total = 0.0
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            optimizer.zero_grad()
            loss = loss_fn(model(_augment(xtr[idx])), ttr[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(xva), tva).item()
        record["train_loss"].append(total / len(xtr))
        record["val_loss"].append(val)
        if val < best - 1e-4:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    record["best_epoch"] = int(np.argmin(record["val_loss"]))
    if keep_model:
        record["model"] = model
    return predict_net(model, Xte), record


# The settings of each decoder. The learning rates and sizes were chosen by validation loss.
DECODERS = {
    "logreg": (fit_logreg, {}),
    "cnn": (fit_net, {"arch": "cnn", "lr": 3e-4}),
    "lstm": (fit_net, {"arch": "lstm", "lr": 1e-3}),
}


# ------------------------------------------------------------------ evaluation


def fit_fold(X, y, groups, fold, decoder="logreg", seed=0):
    """Train on the training blocks of one fold and predict its test windows."""
    fit, settings = DECODERS[decoder]
    tr, va, te = (np.isin(groups, fold[part]) for part in ("train", "val", "test"))
    Xtr, Xva, Xte = scale_by_train(X[tr], X[va], X[te])
    return fit(Xtr, y[tr], Xva, y[va], Xte, seed=seed, **settings)


def join_folds(y, groups, folds, fitted):
    """Put the test predictions of all folds together, one per window."""
    p = np.full(len(y), np.nan)
    for fold, (p_test, _) in zip(folds, fitted, strict=True):
        p[np.isin(groups, fold["test"])] = p_test
    return p, [record for _, record in fitted]


def cross_validate(X, y, groups, folds, decoder="logreg", seed=0):
    """Predict every window once, with a model that never saw the group (block) it belongs to.

    Returns the probability of speech per window and one training record per fold.
    """
    fitted = [fit_fold(X, y, groups, fold, decoder, seed) for fold in folds]
    return join_folds(y, groups, folds, fitted)


def scores(y, p):
    """Balanced accuracy at a threshold of 0.5, and the area under the ROC curve."""
    return {"bal_acc": balanced_accuracy_score(y, p >= 0.5), "auc": roc_auc_score(y, p)}


def blocks_correct(p, groups, block_labels):
    """Number of blocks on the right side of 0.5 after averaging the windows of each block."""
    return sum((p[groups == b].mean() >= 0.5) == bool(lab) for b, lab in enumerate(block_labels))


def auc_within_groups(y, p, groups):
    """Mean AUC computed separately inside each group that has both classes.

    Each fold has its own model with its own bias. Pooling predictions of different models mixes
    these biases and can push the AUC below 0.5 when there is no signal. Inside one block all
    predictions come from the same model.
    """
    values = [
        roc_auc_score(y[groups == g], p[groups == g])
        for g in np.unique(groups)
        if len(np.unique(y[groups == g])) == 2
    ]
    return float(np.mean(values))


# ------------------------------------------------------------------ null distributions


def block_relabelings(n_blocks=13, n_speech=6):
    """Every way to call `n_speech` of the blocks speech, as a (relabelings, blocks) 0/1 array."""
    from itertools import combinations

    combos = list(combinations(range(n_blocks), n_speech))
    return np.array([np.isin(np.arange(n_blocks), c).astype(int) for c in combos])


def rotate_within_groups(values, groups, rng):
    """Rotate values in time inside each group by a random amount of at least a tenth of its length.

    This keeps the time course of the labels or signals but breaks the link between the two.
    """
    out = values.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        tenth = len(idx) // 10
        out[idx] = np.roll(values[idx], rng.integers(tenth, len(idx) - tenth), axis=0)
    return out


def permutation_p(observed, null):
    """One-sided p-value of an observed score, counting the observed score as one of the draws."""
    null = np.asarray(null)
    return (1 + np.sum(null >= observed)) / (1 + len(null))


def fdr(p, q=0.05):
    """Benjamini-Hochberg. True where a p-value passes a false discovery rate of q."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    out = np.zeros(len(p), bool)
    if passed.any():
        out[order[: np.max(np.where(passed)[0]) + 1]] = True
    return out
