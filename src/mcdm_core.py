"""
Pure NumPy/SciPy mathematical implementations of Objective Weighting,
Multi-Criteria Ranking, Normalization Operators, and Rank-Similarity Metrics
from original peer-reviewed equations (zero black-box MCDM dependencies).
"""
import numpy as np
from scipy.stats import spearmanr, kendalltau


def winsorize_matrix(X: np.ndarray, q_low: float = 0.01, q_high: float = 0.99) -> np.ndarray:
    """Column-wise quantile winsorization to control extreme financial ratio outliers."""
    X = np.asarray(X, dtype=float)
    lo = np.quantile(X, q_low, axis=0)
    hi = np.quantile(X, q_high, axis=0)
    return np.clip(X, lo, hi)


def to_strictly_positive(X: np.ndarray, eps: float = 0.01) -> np.ndarray:
    """
    Strictly positive affine rescaling into [eps, 1 + eps] per criterion.
    Ensures well-defined logarithms (Entropy, MEREC) and cost ratios (MARCOS)
    without singularity at 0 while preserving exact affine order per column.
    """
    X = np.asarray(X, dtype=float)
    xmin = np.min(X, axis=0)
    xmax = np.max(X, axis=0)
    span = np.where((xmax - xmin) > 1e-15, xmax - xmin, 1.0)
    return (X - xmin) / span + eps


def normalize_directional_minmax(X: np.ndarray, types: list[str]) -> np.ndarray:
    """Directional Min-Max normalization into [0, 1] (higher always better)."""
    X = np.asarray(X, dtype=float)
    xmin = np.min(X, axis=0)
    xmax = np.max(X, axis=0)
    span = np.where((xmax - xmin) > 1e-15, xmax - xmin, 1.0)
    R = np.zeros_like(X, dtype=float)
    for j, t in enumerate(types):
        if t == "benefit":
            R[:, j] = (X[:, j] - xmin[j]) / span[j]
        else:
            R[:, j] = (xmax[j] - X[:, j]) / span[j]
    return R


def normalize_vector(X: np.ndarray) -> np.ndarray:
    """Euclidean L2 vector normalization r_ij = x_ij / sqrt(sum_i x_ij^2)."""
    X = np.asarray(X, dtype=float)
    norms = np.sqrt(np.sum(X ** 2, axis=0))
    norms = np.where(norms > 1e-15, norms, 1.0)
    return X / norms


def normalize_linear_ratio(X_pos: np.ndarray, types: list[str]) -> np.ndarray:
    """Directional linear ratio normalization (MARCOS-style): x/max (benefit), min/x (cost)."""
    X_pos = np.asarray(X_pos, dtype=float)
    R = np.zeros_like(X_pos, dtype=float)
    for j, t in enumerate(types):
        if t == "benefit":
            mx = np.max(X_pos[:, j])
            R[:, j] = X_pos[:, j] / max(mx, 1e-15)
        else:
            mn = np.min(X_pos[:, j])
            R[:, j] = mn / np.maximum(X_pos[:, j], 1e-15)
    return R


# ==============================================================================
# OBJECTIVE WEIGHTING METHODS (all return simplex vector w in Delta^{n-1})
# ==============================================================================

def weights_entropy(X_pos: np.ndarray) -> np.ndarray:
    """Shannon Entropy objective weights (Shannon, 1948)."""
    m, n = X_pos.shape
    col_sums = np.sum(X_pos, axis=0)
    P = X_pos / np.maximum(col_sums, 1e-15)
    P_safe = np.maximum(P, 1e-15)
    e = -np.sum(P * np.log(P_safe), axis=0) / np.log(m)
    d = np.maximum(1.0 - e, 0.0)
    if np.sum(d) <= 1e-15:
        return np.full(n, 1.0 / n)
    return d / np.sum(d)


def weights_critic(X: np.ndarray, types: list[str]) -> np.ndarray:
    """CRITIC objective weights (Diakoulaki, Mavrotas, & Papayannakis, 1995)."""
    R = normalize_directional_minmax(X, types)
    sigma = np.std(R, axis=0, ddof=1)
    corr = np.corrcoef(R, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    conflict = np.sum(1.0 - corr, axis=1)
    C = sigma * conflict
    if np.sum(C) <= 1e-15:
        return np.full(X.shape[1], 1.0 / X.shape[1])
    return C / np.sum(C)


def weights_merec(X_pos: np.ndarray, types: list[str]) -> np.ndarray:
    """MEREC objective weights (Keshavarz-Ghorabaee et al., 2021)."""
    m, n = X_pos.shape
    N_mat = np.zeros_like(X_pos, dtype=float)
    for j, t in enumerate(types):
        if t == "benefit":
            N_mat[:, j] = np.min(X_pos[:, j]) / np.maximum(X_pos[:, j], 1e-15)
        else:
            N_mat[:, j] = X_pos[:, j] / np.maximum(np.max(X_pos[:, j]), 1e-15)
    abs_ln = np.abs(np.log(np.maximum(N_mat, 1e-15)))
    total_abs_ln = np.sum(abs_ln, axis=1)  # shape (m,)
    S_all = np.log(1.0 + total_abs_ln / n)  # shape (m,)

    E = np.zeros(n, dtype=float)
    for j in range(n):
        S_rem = np.log(1.0 + (total_abs_ln - abs_ln[:, j]) / n)
        E[j] = np.sum(np.abs(S_rem - S_all))
    if np.sum(E) <= 1e-15:
        return np.full(n, 1.0 / n)
    return E / np.sum(E)


def weights_hybrid_geometric(w_list: list[np.ndarray]) -> np.ndarray:
    """
    Multiplicative Geometric Consensus (KL-divergence barycenter on Delta^{n-1}):
      w_j^* = (prod_t w_j^(t))^(1/T) / sum_k (prod_t w_k^(t))^(1/T)
    """
    W = np.vstack(w_list)
    geo = np.exp(np.mean(np.log(np.maximum(W, 1e-15)), axis=0))
    return geo / np.sum(geo)


def weights_hybrid_linear(w_list: list[np.ndarray]) -> np.ndarray:
    """Arithmetic Centroid (Euclidean L2 barycenter on Delta^{n-1})."""
    W = np.vstack(w_list)
    lin = np.mean(W, axis=0)
    return lin / np.sum(lin)


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.maximum(p, 1e-15)
    q = np.maximum(q, 1e-15)
    return float(np.sum(p * np.log(p / q)))


# ==============================================================================
# MULTI-CRITERIA RANKING METHODS (higher score = better financial health)
# ==============================================================================

def rank_moora(X_pos: np.ndarray, w: np.ndarray, types: list[str], norm: str = "vector") -> np.ndarray:
    """MOORA Ratio System (Brauers & Zavadskas, 2006) with optional normalization override."""
    if norm == "vector":
        R = normalize_vector(X_pos)
        b_idx = [j for j, t in enumerate(types) if t == "benefit"]
        c_idx = [j for j, t in enumerate(types) if t == "cost"]
        return np.sum(R[:, b_idx] * w[b_idx], axis=1) - np.sum(R[:, c_idx] * w[c_idx], axis=1)
    elif norm == "minmax":
        R = normalize_directional_minmax(X_pos, types)
        return np.sum(R * w, axis=1)
    elif norm == "linear_ratio":
        R = normalize_linear_ratio(X_pos, types)
        return np.sum(R * w, axis=1)
    raise ValueError(f"Unknown norm: {norm}")


def rank_mabac(X_pos: np.ndarray, w: np.ndarray, types: list[str], norm: str = "minmax") -> np.ndarray:
    """MABAC (Pamucar & Cirovic, 2015) with canonical Min-Max or alternative normalization."""
    if norm == "minmax":
        R = normalize_directional_minmax(X_pos, types)
    elif norm == "vector":
        # Directional vector normalization: benefit stays r_ij, cost becomes max_j - r_ij
        Rv = normalize_vector(X_pos)
        R = np.zeros_like(Rv)
        for j, t in enumerate(types):
            R[:, j] = Rv[:, j] if t == "benefit" else (np.max(Rv[:, j]) - Rv[:, j])
    elif norm == "linear_ratio":
        R = normalize_linear_ratio(X_pos, types)
    else:
        raise ValueError(f"Unknown norm: {norm}")

    V = (R + 1.0) * w  # shape (m, n), strictly positive
    # Border Approximation Area (geometric mean across m alternatives, log-space for numerical stability)
    G = np.exp(np.mean(np.log(np.maximum(V, 1e-15)), axis=0))
    Q = V - G
    return np.sum(Q, axis=1)


def rank_marcos(X_pos: np.ndarray, w: np.ndarray, types: list[str], norm: str = "linear_ratio") -> np.ndarray:
    """MARCOS (Stevic et al., 2020) with canonical Linear Ratio or alternative normalization."""
    m, n = X_pos.shape
    ai = np.array([np.max(X_pos[:, j]) if types[j] == "benefit" else np.min(X_pos[:, j]) for j in range(n)])
    aai = np.array([np.min(X_pos[:, j]) if types[j] == "benefit" else np.max(X_pos[:, j]) for j in range(n)])
    X_ext = np.vstack([aai, X_pos, ai])  # row 0 = AAI, rows 1..m = alts, row m+1 = AI

    if norm == "linear_ratio":
        N = np.zeros_like(X_ext, dtype=float)
        for j, t in enumerate(types):
            if t == "benefit":
                N[:, j] = X_ext[:, j] / max(ai[j], 1e-15)
            else:
                N[:, j] = ai[j] / np.maximum(X_ext[:, j], 1e-15)
    elif norm == "minmax":
        # Add small positive offset so S_aai > 0 for K_i^- = S_i / S_aai
        N = normalize_directional_minmax(X_ext, types) + 0.01
    elif norm == "vector":
        Rv = normalize_vector(X_ext)
        N = np.zeros_like(Rv)
        for j, t in enumerate(types):
            if t == "benefit":
                N[:, j] = Rv[:, j] / max(np.max(Rv[:, j]), 1e-15)
            else:
                N[:, j] = np.min(Rv[:, j]) / np.maximum(Rv[:, j], 1e-15)
    else:
        raise ValueError(f"Unknown norm: {norm}")

    S = np.sum(N * w, axis=1)
    S_aai = max(float(S[0]), 1e-15)
    S_ai = max(float(S[-1]), 1e-15)
    S_alt = S[1:-1]

    K_minus = S_alt / S_aai
    K_plus = S_alt / S_ai
    denom_k = np.maximum(K_plus + K_minus, 1e-15)
    f_K_minus = K_plus / denom_k
    f_K_plus = K_minus / denom_k

    f_K = (K_plus + K_minus) / (
        1.0
        + (1.0 - f_K_plus) / np.maximum(f_K_plus, 1e-15)
        + (1.0 - f_K_minus) / np.maximum(f_K_minus, 1e-15)
    )
    return f_K


def rank_topsis(X_pos: np.ndarray, w: np.ndarray, types: list[str], norm: str = "vector") -> np.ndarray:
    """TOPSIS (Hwang & Yoon, 1981) with canonical Vector or alternative normalization."""
    if norm == "vector":
        R = normalize_vector(X_pos)
        V = R * w
        pis = np.array([np.max(V[:, j]) if types[j] == "benefit" else np.min(V[:, j]) for j in range(X_pos.shape[1])])
        nis = np.array([np.min(V[:, j]) if types[j] == "benefit" else np.max(V[:, j]) for j in range(X_pos.shape[1])])
    elif norm == "minmax":
        R = normalize_directional_minmax(X_pos, types)
        V = R * w
        pis = np.max(V, axis=0)
        nis = np.min(V, axis=0)
    elif norm == "linear_ratio":
        R = normalize_linear_ratio(X_pos, types)
        V = R * w
        pis = np.max(V, axis=0)
        nis = np.min(V, axis=0)
    else:
        raise ValueError(f"Unknown norm: {norm}")

    d_plus = np.sqrt(np.sum((V - pis) ** 2, axis=1))
    d_minus = np.sqrt(np.sum((V - nis) ** 2, axis=1))
    return d_minus / np.maximum(d_plus + d_minus, 1e-15)


# ==============================================================================
# RANKING & SIMILARITY METRICS
# ==============================================================================

def scores_to_ranks(scores: np.ndarray) -> np.ndarray:
    """Convert descending scores to 1-based integer ranks (1 = best / highest score)."""
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    return ranks


def ws_coefficient(ranks_x: np.ndarray, ranks_y: np.ndarray) -> float:
    """
    Salabun & Urbaniak (2020) asymmetric Weighted Similarity Coefficient (WS).
    Emphasizes agreement at top of the ranking (exponentially decaying weight 2^{-R_x}).
    """
    rx = np.asarray(ranks_x, dtype=float)
    ry = np.asarray(ranks_y, dtype=float)
    m = len(rx)
    denom = np.maximum(np.abs(1.0 - rx), np.abs(m - rx))
    # For large m, 2^{-rx} underflows cleanly to 0 for rx > 1074
    weights = np.power(2.0, -rx)
    term = weights * np.abs(rx - ry) / np.maximum(denom, 1.0)
    return float(1.0 - np.sum(term))


def compare_rankings(scores_x: np.ndarray, scores_y: np.ndarray) -> dict:
    rx = scores_to_ranks(scores_x)
    ry = scores_to_ranks(scores_y)
    rho = float(spearmanr(rx, ry).statistic)
    tau = float(kendalltau(rx, ry).statistic)
    ws_xy = ws_coefficient(rx, ry)
    ws_yx = ws_coefficient(ry, rx)
    return {
        "spearman": rho,
        "kendall": tau,
        "ws_xy": ws_xy,
        "ws_sym": 0.5 * (ws_xy + ws_yx),
    }
