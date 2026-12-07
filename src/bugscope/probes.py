"""Shared architecture-independent statistical probes and multi-run aggregators."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier


def vec_diff_metrics(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Compute L2, relative L2, max-abs, signed real-part cosine, and magnitude cosine similarity.

    For real arrays: `cos_sim` is signed cosine in `[-1, 1]` and `abs_cos_sim = |cos_sim|`.
    For complex arrays:
      - `cos_sim = Re(<a, b>) / (||a|| ||b||)` in `[-1, 1]` (phase-sensitive; detects sign flips & pi/2 shifts).
      - `abs_cos_sim = |<a, b>| / (||a|| ||b||)` in `[0, 1]` (global-phase-invariant magnitude alignment).
    """
    va = np.asarray(a).ravel()
    vb = np.asarray(b).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    l2 = float(np.linalg.norm(va - vb))
    rel_l2 = float(l2 / max(na, nb, 1e-12))
    max_abs = float(np.max(np.abs(va - vb))) if va.size > 0 else 0.0
    if na > 1e-12 and nb > 1e-12:
        if np.iscomplexobj(va) or np.iscomplexobj(vb):
            ip = np.vdot(va, vb)
            cos = float(ip.real / (na * nb))
            abs_cos = float(abs(ip) / (na * nb))
        else:
            cos = float(np.dot(va, vb) / (na * nb))
            abs_cos = abs(cos)
    else:
        cos = 1.0 if (na <= 1e-12 and nb <= 1e-12) else 0.0
        abs_cos = abs(cos)
    return {
        "l2_diff": l2,
        "rel_l2_diff": rel_l2,
        "max_abs_diff": max_abs,
        "cos_sim": float(np.clip(cos, -1.0, 1.0)),
        "abs_cos_sim": float(np.clip(abs_cos, 0.0, 1.0)),
    }


def flatten_real_features(arr: np.ndarray) -> np.ndarray:
    """Convert `(B, ...)` real or complex tensor into 2D float64 matrix `(B, F)` (B==0 safe)."""
    a = np.asarray(arr)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    elif a.ndim == 1:
        a = a.reshape(len(a), 1)
    B = int(a.shape[0])
    feat_dim = int(np.prod(a.shape[1:]))
    if np.iscomplexobj(a):
        return np.concatenate(
            [a.real.reshape(B, feat_dim), a.imag.reshape(B, feat_dim)],
            axis=1,
        ).astype(np.float64)
    return a.reshape(B, feat_dim).astype(np.float64)


def effective_svd_rank(X: np.ndarray, energy_threshold: float = 0.90) -> Dict[str, float]:
    """Compute singular-value rank90, participation ratio, and top-1 energy fraction.

    For complex arrays, eigendecomposes the exact complex Hermitian covariance / Gram matrix
    (`Z_c @ Z_c^H` or `Z_c^H @ Z_c`) so a complex rank-1 quadrature signal yields exact `rank90 == 1.0`.
    """
    a = np.asarray(X)
    if a.ndim == 0:
        return {"rank90": 0.0, "participation_ratio": 0.0, "top1_energy_frac": 0.0}
    if a.ndim == 1:
        a = a.reshape(len(a), 1)
    B = a.shape[0]
    if B < 2:
        return {"rank90": 0.0, "participation_ratio": 0.0, "top1_energy_frac": 0.0}
    if np.iscomplexobj(a):
        M = a.reshape(B, -1).astype(np.complex128, copy=False)
        if M.shape[1] == 0:
            return {"rank90": 0.0, "participation_ratio": 0.0, "top1_energy_frac": 0.0}
        Mc = M - M.mean(axis=0, keepdims=True)
        if Mc.shape[1] > Mc.shape[0]:
            G = Mc @ np.conj(Mc.T)
        else:
            G = np.conj(Mc.T) @ Mc
        eigvals = np.maximum(np.linalg.eigvalsh(G).real[::-1], 0.0)
    else:
        M = a.reshape(B, -1).astype(np.float64, copy=False)
        if M.shape[1] == 0:
            return {"rank90": 0.0, "participation_ratio": 0.0, "top1_energy_frac": 0.0}
        Mc = M - M.mean(axis=0, keepdims=True)
        if Mc.shape[1] > Mc.shape[0]:
            G = Mc @ Mc.T
        else:
            G = Mc.T @ Mc
        eigvals = np.maximum(np.linalg.eigvalsh(G)[::-1], 0.0)

    tot = float(np.sum(eigvals))
    if tot <= 1e-30:
        return {"rank90": 0.0, "participation_ratio": 0.0, "top1_energy_frac": 0.0}
    p = eigvals / tot
    cdf = np.cumsum(p)
    thr = float(np.clip(energy_threshold, 0.0, 1.0))
    idx = int(np.searchsorted(cdf, thr, side="left"))
    rank_k = float(min(len(cdf), idx + 1))
    # Scale-invariant participation ratio from normalized spectrum p (guaranteed >= 1.0)
    pr = float(1.0 / float(np.sum(p ** 2)))
    return {"rank90": rank_k, "participation_ratio": pr, "top1_energy_frac": float(p[0])}


def pairwise_distance_preservation(X_in: np.ndarray, X_out: np.ndarray, max_samples: int = 128) -> float:
    """Spearman correlation between pairwise Euclidean distances in X_in and X_out (O(n^2) memory via pdist)."""
    A = flatten_real_features(X_in)
    B = flatten_real_features(X_out)
    n = min(len(A), len(B), max_samples)
    if n < 4:
        return float("nan")
    idx = np.linspace(0, min(len(A), len(B)) - 1, n, dtype=np.int64)
    va = pdist(A[idx], metric="euclidean")
    vb = pdist(B[idx], metric="euclidean")
    if np.std(va) < 1e-12 or np.std(vb) < 1e-12:
        return 0.0
    rho, _ = spearmanr(va, vb)
    return float(rho) if np.isfinite(rho) else 0.0


def _safe_row_unit_normalize(X: np.ndarray) -> np.ndarray:
    """Peak-scaled row-wise L2 unit normalization (overflow/underflow-safe across [1e-300, 1e300])."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return arr.copy()
    row_peak = np.max(np.abs(arr), axis=1, keepdims=True)
    nz_row = row_peak > 0.0
    safe_peak = np.where(nz_row, row_peak, 1.0)
    scaled = np.where(nz_row, arr / safe_peak, 0.0)
    row_norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    nz_norm = row_norm > 0.0
    safe_norm = np.where(nz_norm, row_norm, 1.0)
    return np.where(nz_norm, scaled / safe_norm, 0.0)


def standardize_features_train_only(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    *,
    min_global_rel_std: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Train-only per-column peak-scaled standardization with constant/dust column masking.

    Peak-scales each column `j` by its own `col_peak_j = max(|X_tr[:, j]|)` strictly on `x_tr`,
    drops columns where `col_peak_j == 0`, `sd_j <= 1e-12 * col_peak_j`, or
    `sd_j <= min_global_rel_std * global_peak`, and returns `(z_tr, z_te, diagnostics)`.
    """
    m_rel = float(min_global_rel_std)
    if not (math.isfinite(m_rel) and m_rel >= 0.0):
        raise ValueError(f"min_global_rel_std must be finite and >= 0, got {min_global_rel_std}")
    Xtr = flatten_real_features(x_tr)
    Xte = flatten_real_features(x_te)
    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError(f"Feature dim mismatch between train ({Xtr.shape[1]}) and test ({Xte.shape[1]})")
    D = int(Xtr.shape[1])
    if D == 0 or Xtr.shape[0] == 0:
        empty_mask = np.zeros(D, dtype=bool)
        return (
            np.zeros((Xtr.shape[0], 0), dtype=np.float64),
            np.zeros((Xte.shape[0], 0), dtype=np.float64),
            {
                "active_mask": empty_mask,
                "n_active_features": 0,
                "n_dropped_features": D,
            },
        )
    col_peak = np.max(np.abs(Xtr), axis=0)
    global_peak = float(np.max(col_peak))
    if global_peak == 0.0:
        empty_mask = np.zeros(D, dtype=bool)
        return (
            np.zeros((Xtr.shape[0], 0), dtype=np.float64),
            np.zeros((Xte.shape[0], 0), dtype=np.float64),
            {
                "active_mask": empty_mask,
                "n_active_features": 0,
                "n_dropped_features": D,
            },
        )
    nz_col = col_peak > 0.0
    safe_peak = np.where(nz_col, col_peak, 1.0)
    Xtr_u = np.where(nz_col[None, :], Xtr / safe_peak[None, :], 0.0)
    mu_u = np.mean(Xtr_u, axis=0)
    xc_u = Xtr_u - mu_u[None, :]
    sd_u = np.sqrt(np.mean(xc_u * xc_u, axis=0))
    if m_rel == 0.0:
        active_mask = nz_col & (sd_u > 1e-12)
    else:
        with np.errstate(under="ignore"):
            rel_global_sd = (col_peak / global_peak) * sd_u
        active_mask = nz_col & (sd_u > 1e-12) & (rel_global_sd > m_rel)
    n_act = int(np.sum(active_mask))
    if n_act == 0:
        return (
            np.zeros((Xtr.shape[0], 0), dtype=np.float64),
            np.zeros((Xte.shape[0], 0), dtype=np.float64),
            {
                "active_mask": active_mask,
                "n_active_features": 0,
                "n_dropped_features": D,
            },
        )
    act_peak = col_peak[active_mask]
    act_mu = mu_u[active_mask]
    act_sd = sd_u[active_mask]
    z_tr = (Xtr_u[:, active_mask] - act_mu[None, :]) / act_sd[None, :]
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        z_te = ((Xte[:, active_mask] / act_peak[None, :]) - act_mu[None, :]) / act_sd[None, :]
    return (
        z_tr,
        z_te,
        {
            "active_mask": active_mask,
            "n_active_features": n_act,
            "n_dropped_features": int(D - n_act),
        },
    )


def plain_cen_accuracy(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    classes: Optional[Sequence[Any]] = None,
) -> float:
    """Centered class-centroid cosine classifier (zero hyperparameter tuning, scale-safe)."""
    Xtr = flatten_real_features(x_tr)
    Xte = flatten_real_features(x_te)
    y_tr_a = np.asarray(y_tr)
    y_te_a = np.asarray(y_te)
    cls = list(classes) if classes is not None else sorted(set(y_tr_a.tolist()), key=str)
    if not cls or Xtr.shape[1] == 0 or len(Xtr) == 0 or len(Xte) == 0:
        return 0.0
    if not (bool(np.all(np.isfinite(Xtr))) and bool(np.all(np.isfinite(Xte)))):
        return float("nan")
    tr_peak = float(np.max(np.abs(Xtr)))
    if tr_peak == 0.0:
        # All training samples identically zero -> degenerate equal prototypes
        preds = np.full(len(Xte), cls[0], dtype=object)
        y_te_obj = y_te_a.astype(object)
        cls_set = set(cls)
        mask_eval = np.array([v in cls_set for v in y_te_obj], dtype=bool)
        return float(np.mean(preds[mask_eval] == y_te_obj[mask_eval])) if np.any(mask_eval) else 0.0

    Xtr_s = Xtr / tr_peak
    mask_tr = np.isin(y_tr_a, cls)
    mu_s = Xtr_s[mask_tr].mean(axis=0, keepdims=True) if np.any(mask_tr) else Xtr_s.mean(axis=0, keepdims=True)
    xc_tr_s = Xtr_s - mu_s
    protos_raw = np.zeros((len(cls), Xtr.shape[1]), dtype=np.float64)
    for ci, c in enumerate(cls):
        m = (y_tr_a == c)
        if np.any(m):
            protos_raw[ci] = xc_tr_s[m].mean(axis=0)
    P_mat = _safe_row_unit_normalize(protos_raw)

    # Center test samples in overflow-safe units before row-wise unit normalization
    te_peak = float(np.max(np.abs(Xte)))
    comb_peak = max(tr_peak, te_peak)
    scale_ratio = tr_peak / comb_peak  # in (0, 1]
    xc_te_s = (Xte / comb_peak) - (mu_s * scale_ratio)
    xc_te_u = _safe_row_unit_normalize(xc_te_s)

    sims = xc_te_u @ P_mat.T
    best_idx = np.argmax(sims, axis=1)
    # Use object array to avoid truncating variable-length string labels to y_te_a.dtype
    preds = np.empty(len(best_idx), dtype=object)
    for i, bi in enumerate(best_idx):
        preds[i] = cls[int(bi)]
    y_te_obj = y_te_a.astype(object)
    cls_set = set(cls)
    mask_eval = np.array([v in cls_set for v in y_te_obj], dtype=bool)
    return float(np.mean(preds[mask_eval] == y_te_obj[mask_eval])) if np.any(mask_eval) else 0.0


def probe_linear_and_knn(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    ridge_alpha: float = 10.0,
    *,
    min_global_rel_std: float = 1e-12,
) -> Dict[str, Any]:
    """Read-only Plain CEN, train-only peak-scaled standardized RidgeClassifier, and scale-safe cosine 1-NN."""
    alpha_f = float(ridge_alpha)
    if not (math.isfinite(alpha_f) and alpha_f > 0.0):
        raise ValueError(f"ridge_alpha must be finite and > 0, got {ridge_alpha}")
    m_rel = float(min_global_rel_std)
    if not (math.isfinite(m_rel) and m_rel >= 0.0):
        raise ValueError(f"min_global_rel_std must be finite and >= 0, got {min_global_rel_std}")
    Xtr = flatten_real_features(x_tr)
    Xte = flatten_real_features(x_te)
    if Xtr.shape[1] == 0 or Xte.shape[1] == 0 or len(Xtr) == 0 or len(Xte) == 0:
        return {
            "plain_cen": 0.0,
            "ridge_clf": 0.0,
            "knn1_cos": 0.0,
            "n_active_features": 0,
            "n_dropped_features": int(Xtr.shape[1]),
            "knn_excluded_zero_norm_train": 0,
            "knn_excluded_zero_norm_test": 0,
        }
    if not (bool(np.all(np.isfinite(Xtr))) and bool(np.all(np.isfinite(Xte)))):
        return {
            "plain_cen": float("nan"),
            "ridge_clf": float("nan"),
            "knn1_cos": float("nan"),
            "n_active_features": 0,
            "n_dropped_features": int(Xtr.shape[1]),
            "knn_excluded_zero_norm_train": 0,
            "knn_excluded_zero_norm_test": 0,
        }
    uniq = set(np.asarray(y_tr).tolist())
    if len(uniq) < 2:
        return {
            "plain_cen": 0.0,
            "ridge_clf": 0.0,
            "knn1_cos": 0.0,
            "n_active_features": 0,
            "n_dropped_features": int(Xtr.shape[1]),
            "knn_excluded_zero_norm_train": 0,
            "knn_excluded_zero_norm_test": 0,
        }
    cen = plain_cen_accuracy(Xtr, y_tr, Xte, y_te)
    z_tr, z_te, std_info = standardize_features_train_only(Xtr, Xte, min_global_rel_std=m_rel)
    if std_info["n_active_features"] == 0:
        # All features are constant/dust on train -> predict train majority class cleanly
        vals, cnts = np.unique(np.asarray(y_tr), return_counts=True)
        maj = vals[int(np.argmax(cnts))]
        ridge_acc = float(np.mean(np.asarray(y_te) == maj))
    elif not (bool(np.all(np.isfinite(z_tr))) and bool(np.all(np.isfinite(z_te)))):
        ridge_acc = float("nan")
    else:
        ridge = RidgeClassifier(alpha=alpha_f).fit(z_tr, y_tr)
        ridge_acc = float(ridge.score(z_te, y_te))

    u_tr = _safe_row_unit_normalize(Xtr)
    u_te = _safe_row_unit_normalize(Xte)
    # A zero-norm row carries no direction, so cosine distance is undefined for it and sklearn's
    # tie-break would hand it the lowest-index training label. Exclude zero-norm rows from the
    # fit and never ask sklearn to classify them, but keep the full test-set denominator so
    # zero-norm test rows count as incorrect (preventing survivorship bias on partially-dead stages).
    tr_alive = np.linalg.norm(np.atleast_2d(u_tr), axis=1) > 0.0
    te_alive = np.linalg.norm(np.atleast_2d(u_te), axis=1) > 0.0
    y_te_arr = np.asarray(y_te)
    if not np.any(tr_alive) or not np.any(te_alive) or y_te_arr.size == 0:
        knn_acc = 0.0
    else:
        knn = KNeighborsClassifier(n_neighbors=1, metric="cosine").fit(u_tr[tr_alive], np.asarray(y_tr)[tr_alive])
        n_correct = int(np.sum(knn.predict(u_te[te_alive]) == y_te_arr[te_alive]))
        knn_acc = float(n_correct / int(y_te_arr.size))
    return {
        "plain_cen": cen,
        "ridge_clf": ridge_acc,
        "knn1_cos": knn_acc,
        "n_active_features": int(std_info["n_active_features"]),
        "n_dropped_features": int(std_info["n_dropped_features"]),
        "knn_excluded_zero_norm_train": int(np.count_nonzero(~tr_alive)),
        "knn_excluded_zero_norm_test": int(np.count_nonzero(~te_alive)),
    }


def validate_disjoint_split_indices(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_samples: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate 1D integer train/test index arrays in `[0, n_samples)` with zero overlap."""
    tr_raw = np.asarray(train_idx)
    te_raw = np.asarray(test_idx)
    for name, arr in (("train_idx", tr_raw), ("test_idx", te_raw)):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape={arr.shape}")
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name} must have integer dtype (not bool/float), got dtype={arr.dtype}")
        if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) >= int(n_samples)):
            raise ValueError(f"{name} indices out of bounds [0, {n_samples})")
    tr = tr_raw.astype(np.int64, copy=False)
    te = te_raw.astype(np.int64, copy=False)
    if np.intersect1d(tr, te).size > 0:
        raise ValueError("train_idx and test_idx must be strictly disjoint")
    return tr, te


def ridge_regression_r2(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    ridge_alpha: float = 10.0,
    standardize: bool = True,
    min_global_rel_std: float = 1e-12,
    return_diagnostics: bool = False,
) -> Any:
    """Fit multi-output Ridge regression strictly on train split and return held-out R^2.

    When `standardize=True` (default), applies train-only per-column peak-scaled standardization
    (`standardize_features_train_only`) so `ridge_alpha` imposes scale-invariant shrinkage across
    populations and amplitude scales. Peak-scales `Y_tr`/`Y_te` strictly by `max(|Y_tr|)` during
    fitting and scores held-out R^2 in overflow/underflow-safe normalized units.
    """
    alpha_f = float(ridge_alpha)
    if not (math.isfinite(alpha_f) and alpha_f > 0.0):
        raise ValueError(f"ridge_alpha must be finite and > 0, got {ridge_alpha}")
    m_rel = float(min_global_rel_std)
    if not (math.isfinite(m_rel) and m_rel >= 0.0):
        raise ValueError(f"min_global_rel_std must be finite and >= 0, got {min_global_rel_std}")

    X_tr = flatten_real_features(x_tr)
    X_te = flatten_real_features(x_te)
    Y_tr = np.asarray(y_tr, dtype=np.float64)
    Y_te = np.asarray(y_te, dtype=np.float64)
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]
    elif Y_tr.ndim != 2:
        raise ValueError(f"y_tr must be 1D or 2D, got ndim={Y_tr.ndim}")
    if Y_te.ndim == 1:
        Y_te = Y_te[:, None]
    elif Y_te.ndim != 2:
        raise ValueError(f"y_te must be 1D or 2D, got ndim={Y_te.ndim}")
    if X_tr.shape[0] != Y_tr.shape[0] or X_te.shape[0] != Y_te.shape[0]:
        raise ValueError("Sample counts of X and Y must match in train and test splits")
    if X_tr.shape[1] != X_te.shape[1] or Y_tr.shape[1] != Y_te.shape[1]:
        raise ValueError("Feature/target dimensions must match between train and test splits")

    D = int(X_tr.shape[1])

    def _pack(r2_val: float, n_act: int, n_drop: int) -> Any:
        if return_diagnostics:
            return {
                "r2": float(r2_val),
                "n_active_features": int(n_act),
                "n_dropped_features": int(n_drop),
                "standardized": bool(standardize),
            }
        return float(r2_val)

    if not (
        bool(np.all(np.isfinite(X_tr)))
        and bool(np.all(np.isfinite(X_te)))
        and bool(np.all(np.isfinite(Y_tr)))
        and bool(np.all(np.isfinite(Y_te)))
    ):
        return _pack(float("nan"), 0, D)
    if X_tr.shape[0] < 2 or X_te.shape[0] < 2 or D == 0 or Y_tr.shape[1] == 0:
        return _pack(0.0, 0, D)

    # Peak-scale Y strictly by train peak (zero test leakage)
    peak_y_tr = float(np.max(np.abs(Y_tr)))
    n_act = D
    n_drop = 0

    if peak_y_tr == 0.0:
        # All training targets identically zero -> optimal constant prediction is 0
        eval_peak = float(np.max(np.abs(Y_te)))
        if eval_peak == 0.0:
            return _pack(0.0, 0, D)
        Y_te_n = Y_te / eval_peak
        Y_te_c = Y_te_n - np.mean(Y_te_n, axis=0, keepdims=True)
        ss_tot = float(np.sum(Y_te_c * Y_te_c))
        if ss_tot <= 1e-24:
            return _pack(0.0, 0, D)
        ss_res = float(np.sum(Y_te_n * Y_te_n))
        return _pack(float(1.0 - ss_res / ss_tot), 0, D)

    Ys_tr_raw = Y_tr / peak_y_tr
    mu_ys = np.mean(Ys_tr_raw, axis=0, keepdims=True)
    Ys_tr_c = Ys_tr_raw - mu_ys

    if standardize:
        Zs_tr, Zs_te, std_info = standardize_features_train_only(X_tr, X_te, min_global_rel_std=m_rel)
        n_act = int(std_info["n_active_features"])
        n_drop = int(std_info["n_dropped_features"])
        if n_act == 0:
            Y_hat_s = np.broadcast_to(mu_ys, Y_te.shape).copy()
        elif not (bool(np.all(np.isfinite(Zs_tr))) and bool(np.all(np.isfinite(Zs_te)))):
            return _pack(float("nan"), n_act, n_drop)
        else:
            n_tr, d = Zs_tr.shape
            try:
                if n_tr >= d:
                    gram = Zs_tr.T @ Zs_tr + alpha_f * np.eye(d, dtype=np.float64)
                    W_s = np.linalg.solve(gram, Zs_tr.T @ Ys_tr_c)
                    Y_hat_s = Zs_te @ W_s + mu_ys
                else:
                    k_tr = Zs_tr @ Zs_tr.T + alpha_f * np.eye(n_tr, dtype=np.float64)
                    dual = np.linalg.solve(k_tr, Ys_tr_c)
                    Y_hat_s = (Zs_te @ Zs_tr.T) @ dual + mu_ys
            except np.linalg.LinAlgError:
                return _pack(float("nan"), n_act, n_drop)
    else:
        peak_x_tr = float(np.max(np.abs(X_tr)))
        if peak_x_tr == 0.0:
            n_act, n_drop = 0, D
            Y_hat_s = np.broadcast_to(mu_ys, Y_te.shape).copy()
        else:
            Xs_tr_raw = X_tr / peak_x_tr
            mu_xs = np.mean(Xs_tr_raw, axis=0, keepdims=True)
            Xs_tr = Xs_tr_raw - mu_xs
            with np.errstate(over="ignore", under="ignore"):
                alpha_s = (alpha_f / peak_x_tr) / peak_x_tr
            if not math.isfinite(alpha_s) or alpha_s <= 0.0:
                alpha_s = 1e-15 if alpha_s <= 0.0 else 1e300
            n_tr, d = Xs_tr.shape
            try:
                if n_tr >= d:
                    gram = Xs_tr.T @ Xs_tr + alpha_s * np.eye(d, dtype=np.float64)
                    W_s = np.linalg.solve(gram, Xs_tr.T @ Ys_tr_c)
                    Xs_te = (X_te / peak_x_tr) - mu_xs
                    Y_hat_s = Xs_te @ W_s + mu_ys
                else:
                    k_tr = Xs_tr @ Xs_tr.T + alpha_s * np.eye(n_tr, dtype=np.float64)
                    dual = np.linalg.solve(k_tr, Ys_tr_c)
                    Xs_te = (X_te / peak_x_tr) - mu_xs
                    Y_hat_s = (Xs_te @ Xs_tr.T) @ dual + mu_ys
            except np.linalg.LinAlgError:
                return _pack(float("nan"), n_act, n_drop)

    if not bool(np.all(np.isfinite(Y_hat_s))):
        return _pack(float("nan"), n_act, n_drop)

    # Test constancy of Y_te strictly in Y_te's own peak-scaled units (so prediction blowup
    # can NEVER mask catastrophic negative R^2 as 0.0), then score R^2 overflow/underflow-safely.
    te_peak = float(np.max(np.abs(Y_te)))
    if te_peak == 0.0:
        return _pack(0.0, n_act, n_drop)
    Y_te_u = Y_te / te_peak
    Y_te_uc = Y_te_u - np.mean(Y_te_u, axis=0, keepdims=True)
    ss_tot_u = float(np.sum(Y_te_uc * Y_te_uc))
    if ss_tot_u <= 1e-24:
        return _pack(0.0, n_act, n_drop)

    hat_peak_s = float(np.max(np.abs(Y_hat_s)))
    if hat_peak_s == 0.0:
        ss_res_u = float(np.sum(Y_te_u * Y_te_u))
        return _pack(float(1.0 - ss_res_u / ss_tot_u), n_act, n_drop)

    m_te, e_te = math.frexp(te_peak)
    m_py, e_py = math.frexp(peak_y_tr)
    m_hs, e_hs = math.frexp(hat_peak_s)
    exp_diff = (e_py + e_hs) - e_te
    if exp_diff > 500:
        # Prediction scale exceeds Y_te by > 2^500 -> R^2 overflows -DBL_MAX
        return _pack(float("nan"), n_act, n_drop)
    if exp_diff < -60:
        # Prediction scale is negligible (< 2^-60) compared to Y_te
        ss_res_u = float(np.sum(Y_te_u * Y_te_u))
        return _pack(float(1.0 - ss_res_u / ss_tot_u), n_act, n_drop)

    hat_over_te = math.ldexp((m_py * m_hs) / m_te, exp_diff)
    common_ratio = max(1.0, hat_over_te)
    y_te_c = Y_te_u / common_ratio
    y_hat_c = (Y_hat_s / hat_peak_s) * (hat_over_te / common_ratio)
    norm_res_c = float(np.linalg.norm(y_te_c - y_hat_c))
    denom = math.sqrt(ss_tot_u)
    with np.errstate(over="ignore"):
        rel_err = (norm_res_c / denom) * common_ratio
        r2_val = float(1.0 - rel_err * rel_err)
    if not math.isfinite(r2_val):
        return _pack(float("nan"), n_act, n_drop)
    return _pack(r2_val, n_act, n_drop)


def variance_explained_eta2(values: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Compute per-feature ANOVA eta-squared (SS_between / SS_total) for categorical `factors`."""
    V = np.asarray(values, dtype=np.float64)
    if V.ndim == 1:
        V = V[:, None]
    B, K = V.shape
    if B < 2 or K == 0:
        return np.zeros(K, dtype=np.float64)
    grand = V.mean(axis=0, keepdims=True)
    ss_tot = np.sum((V - grand) ** 2, axis=0)
    ss_bet = np.zeros(K, dtype=np.float64)
    fac = np.asarray(factors)
    for g in np.unique(fac):
        m = (fac == g)
        n_g = int(np.sum(m))
        if n_g > 0:
            mu_g = V[m].mean(axis=0)
            ss_bet += n_g * ((mu_g - grand[0]) ** 2)
    return np.where(ss_tot > 1e-15, np.clip(ss_bet / np.maximum(ss_tot, 1e-15), 0.0, 1.0), 0.0)


def variance_explained_omega2(
    values: np.ndarray,
    factors: np.ndarray,
    *,
    clip_zero: bool = False,
) -> np.ndarray:
    """Compute per-feature df-adjusted ANOVA omega-squared (unbiased across differing factor cardinalities).

    omega^2 = (SS_between - (L - 1) * MS_within) / (SS_total + MS_within)
    where L = number of unique factor levels and MS_within = (SS_total - SS_between) / (B - L).
    Defaults to `clip_zero=False` so population means remain genuinely zero-mean unbiased under H0
    across any factor cardinality L and sample size B (clipping per-feature at 0 before averaging
    would reintroduce a half-normal sqrt((C-1)/(G-1)) positive bias).
    """
    V = np.asarray(values, dtype=np.float64)
    if V.ndim == 1:
        V = V[:, None]
    B, K = V.shape
    if B < 3 or K == 0:
        return np.zeros(K, dtype=np.float64)
    fac = np.asarray(factors)
    uniq = np.unique(fac)
    L = int(len(uniq))
    if L < 2 or B <= L:
        return np.zeros(K, dtype=np.float64)
    grand = V.mean(axis=0, keepdims=True)
    ss_tot = np.sum((V - grand) ** 2, axis=0)
    ss_bet = np.zeros(K, dtype=np.float64)
    for g in uniq:
        m = (fac == g)
        n_g = int(np.sum(m))
        if n_g > 0:
            mu_g = V[m].mean(axis=0)
            ss_bet += n_g * ((mu_g - grand[0]) ** 2)
    ss_win = np.maximum(ss_tot - ss_bet, 0.0)
    ms_win = ss_win / float(B - L)
    num = ss_bet - float(L - 1) * ms_win
    den = ss_tot + ms_win
    raw = np.where(den > 1e-15, np.minimum(num / np.maximum(den, 1e-15), 1.0), 0.0)
    return np.maximum(raw, 0.0) if clip_zero else raw


def pairwise_unit_cosine_stats(templates: np.ndarray) -> Dict[str, float]:
    """Compute off-diagonal pairwise |cos| crowding statistics across M unit templates."""
    arr = np.asarray(templates)
    M = arr.shape[0]
    if M < 2:
        return {"mean_abs_cos": 0.0, "p50_abs_cos": 0.0, "p90_abs_cos": 0.0, "max_abs_cos": 0.0, "frac_gt_0p8": 0.0}
    flat = arr.reshape(M, -1)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    valid = (norms[:, 0] > 1e-12)
    if int(np.sum(valid)) < 2:
        return {"mean_abs_cos": 0.0, "p50_abs_cos": 0.0, "p90_abs_cos": 0.0, "max_abs_cos": 0.0, "frac_gt_0p8": 0.0}
    U = flat[valid] / norms[valid]
    if np.iscomplexobj(U):
        C = np.abs(U @ np.conj(U.T))
    else:
        C = np.abs(U @ U.T)
    iu = np.triu_indices(C.shape[0], k=1)
    vals = C[iu]
    return {
        "mean_abs_cos": float(np.mean(vals)),
        "p50_abs_cos": float(np.median(vals)),
        "p90_abs_cos": float(np.quantile(vals, 0.90)),
        "max_abs_cos": float(np.max(vals)),
        "frac_gt_0p8": float(np.mean(vals > 0.8)),
    }


def gini_coefficient(x: np.ndarray) -> float:
    """Compute Gini concentration coefficient of non-negative magnitudes (complex-safe)."""
    v = np.abs(np.asarray(x)).astype(np.float64).ravel()
    if v.size == 0:
        return 0.0
    s = float(np.sum(v))
    if s <= 1e-15:
        return 0.0
    vs = np.sort(v)
    n = vs.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * vs) / (n * s)) - (n + 1.0) / n)


def _aggregate_numeric_leaves(vals: Sequence[Any]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n_total = int(arr.size)
    finite = arr[np.isfinite(arr)]
    n_fin = int(finite.size)
    n_nan = n_total - n_fin
    if n_fin == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "n": 0,
            "n_total": n_total,
            "n_nan": n_nan,
        }
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)) if n_fin > 1 else float("nan"),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "n": n_fin,
        "n_total": n_total,
        "n_nan": n_nan,
    }


def aggregate_scalar_runs(runs: Sequence[Any]) -> Any:
    """Recursively aggregate numeric metrics across multiple runs/seeds/speakers.

    Handles nested dicts AND equal-length lists of dicts (preserving trajectory steps,
    encoder layer summaries, and packet atlases across runs).
    """
    if not runs:
        return {}
    first = runs[0]
    if isinstance(first, dict):
        out: Dict[str, Any] = {}
        common_keys = [k for k in first.keys() if all(isinstance(r, dict) and k in r for r in runs)]
        for k in common_keys:
            if k.startswith("_"):
                continue
            vals = [r[k] for r in runs]
            if all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in vals):
                out[k] = _aggregate_numeric_leaves(vals)
            elif all(isinstance(v, dict) for v in vals):
                sub = aggregate_scalar_runs(vals)
                if sub:
                    out[k] = sub
            elif all(isinstance(v, list) for v in vals):
                lens = {len(v) for v in vals}
                if len(lens) == 1 and len(vals[0]) > 0:
                    if all(all(isinstance(x, dict) for x in v) for v in vals):
                        agg_list = []
                        for i in range(len(vals[0])):
                            elem_runs = [v[i] for v in vals]
                            agg_elem = aggregate_scalar_runs(elem_runs)
                            # Preserve identical string/identifier keys (e.g. stage, label)
                            for ek, ev in elem_runs[0].items():
                                if isinstance(ev, str) and all(er.get(ek) == ev for er in elem_runs):
                                    agg_elem[ek] = ev
                            if agg_elem:
                                agg_list.append(agg_elem)
                        if agg_list:
                            out[k] = agg_list
                    elif all(
                        all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) for x in v)
                        for v in vals
                    ):
                        out[k] = [_aggregate_numeric_leaves([v[i] for v in vals]) for i in range(len(vals[0]))]
        return out
    return {}
