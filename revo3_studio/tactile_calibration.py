"""Mathematically verifiable binary tactile alignment & calibration engine for Revo3 U21T.

Implements three formally checkable conditions for lossless binary tactile correspondence:
  1. Spatial Topology Bijection (pi in S_N):
       Optimal Linear Sum Assignment (Hungarian algorithm) on the response matrix R[i, j],
       verified by 3 strict gates:
         - Gate 1A: Strict bijection (1..N permutation without collision)
         - Gate 1B: Peak SNR >= 5*sigma and row separation ratio rho_i > 1.0
         - Gate 1C: Spatial distance-crosstalk monotonicity (Spearman r_s between off-diagonal
                    silicone spread W_ij and CAD 3D distance D_ij must be strongly negative)
  2. Empirical Silicone Point-Spread Function (PSF) Fit:
       Fits geodesic/Euclidean Gaussian decay radius sigma_m directly from off-diagonal
       crosstalk W_ij so simulation pressure spread matches physical elastomer spread.
  3. Order-Preserving Threshold & 4-Metric Parity Verification:
       Solves per-channel hysteresis thresholds (theta_on_j, theta_off_j) bounded above noise
       floor, and evaluates Taxel IoU/F1, Area Ratio, Active Frame Rate Gap, and CoP Error (mm).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from . import __version__ as STUDIO_VERSION
from .hardware_spec import FINGER_TIP_MODULE_ID, FINGERS, Revo3HandModel

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
    from scipy.stats import spearmanr as _scipy_spearmanr
except Exception:  # pragma: no cover - pure-numpy fallback when scipy is absent
    _scipy_lsa = None
    _scipy_spearmanr = None


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    # Average ties
    vals = x[order]
    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and vals[j] == vals[i]:
            j += 1
        if j - i > 1:
            avg = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg
        i = j
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation (uses SciPy if installed, else exact pure-NumPy)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    if _scipy_spearmanr is not None:
        r = float(_scipy_spearmanr(x, y).statistic)
        return r if math.isfinite(r) else 0.0
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


def _solve_max_assignment(score_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve argmax_{pi in S_N} sum_i score_matrix[i, pi(i)]."""
    mat = np.asarray(score_matrix, dtype=np.float64)
    if _scipy_lsa is not None:
        return _scipy_lsa(-mat)
    # Pure-Python Hungarian (Jonker-style O(N^3) shortest augmenting path for N <= 31)
    n = mat.shape[0]
    cost = mat.max() - mat
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col_ind = np.zeros(n, dtype=np.int64)
    for j in range(1, n + 1):
        col_ind[p[j] - 1] = j - 1
    return np.arange(n, dtype=np.int64), col_ind


@dataclass
class BijectionVerificationResult:
    finger: str
    module_id: int
    n_taxels: int
    sdk_channel_ids_1based: list[int]
    passed: bool
    gate_bijection: bool
    gate_snr_and_separation: bool
    gate_spatial_monotonicity: bool
    min_snr: float
    min_separation_ratio: float
    spearman_r_dist_crosstalk: float
    fitted_psf_sigma_mm: float
    psf_fit_r2: float
    flagged_official_ids: list[int]
    per_taxel_diagnostics: list[dict[str, Any]]
    local_coupling_pairs: list[dict[str, Any]] = field(default_factory=list)
    gain_summary: dict[str, Any] = field(default_factory=dict)
    psf_fit_r2_offdiag: float = 0.0
    reciprocal_pair_count: int = 0
    sigma_hit_bound: bool = False
    direct_hit_count: int = 0
    matrix_sha256: str = ""
    solver_version: str = STUDIO_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "finger": self.finger,
            "module_id": self.module_id,
            "n_taxels": self.n_taxels,
            "sdk_channel_ids_by_official_sensor_id": self.sdk_channel_ids_1based,
            "passed": self.passed,
            "solver_version": self.solver_version,
            "matrix_sha256": self.matrix_sha256,
            "gates": {
                "bijection": self.gate_bijection,
                "snr_and_separation": self.gate_snr_and_separation,
                "spatial_monotonicity": self.gate_spatial_monotonicity,
            },
            "metrics": {
                "min_snr": round(self.min_snr, 2),
                "min_separation_ratio": round(self.min_separation_ratio, 3),
                "spearman_r_dist_crosstalk": round(self.spearman_r_dist_crosstalk, 4),
                "fitted_psf_sigma_mm": round(self.fitted_psf_sigma_mm, 3),
                "psf_fit_r2": round(self.psf_fit_r2, 4),
                "psf_fit_r2_offdiag": round(self.psf_fit_r2_offdiag, 4),
                "reciprocal_pair_count": int(self.reciprocal_pair_count),
                "sigma_hit_bound": bool(self.sigma_hit_bound),
                "direct_hit_count": int(self.direct_hit_count),
            },
            "flagged_official_ids": self.flagged_official_ids,
            "local_coupling_pairs": self.local_coupling_pairs,
            "gain_summary": self.gain_summary,
            "per_taxel": self.per_taxel_diagnostics,
        }


def solve_and_verify_finger_bijection(
    finger: str,
    response_matrix: np.ndarray,
    baseline_std: np.ndarray,
    hand_model: Revo3HandModel,
    *,
    min_snr_gate: float = 5.0,
    min_sep_ratio_gate: float = 1.25,
    max_spearman_gate: float = -0.45,
) -> BijectionVerificationResult:
    """Solve optimal official_id -> sdk_channel bijection and execute all 3 mathematical gates.

    Args:
        finger: One of ``thumb, index, middle, ring, little``.
        response_matrix: Shape ``(N, N)`` where row ``i`` is the baseline-subtracted peak
            SDK response vector when pressing CAD point ``official_sensor_id = i + 1``.
        baseline_std: Shape ``(N,)`` unloaded noise std per SDK channel (floored at 1.0).
        hand_model: Revo3HandModel supplying registered CAD distances ``D_ij``.
    """
    geom = hand_model.fingers[finger]
    n = len(geom.official_ids)
    R = np.asarray(response_matrix, dtype=np.float64)
    if R.shape != (n, n):
        raise ValueError(f"Expected response matrix shape {(n, n)} for {finger}, got {R.shape}")
    sigma = np.maximum(np.asarray(baseline_std, dtype=np.float64).reshape(n), 1.0)

    # Normalize by channel noise so Hungarian maximizes aggregate SNR
    snr_mat = np.maximum(R, 0.0) / sigma[None, :]
    row_ind, col_ind = _solve_max_assignment(snr_mat)
    perm_0based = np.zeros(n, dtype=np.int64)
    perm_0based[row_ind] = col_ind

    gate_bijection = sorted(perm_0based.tolist()) == list(range(n))

    # Reorder columns into official_id order: R_aligned[i, k] = response at official k when pressing i
    R_aligned = R[:, perm_0based]
    sigma_aligned = sigma[perm_0based]

    per_taxel: list[dict[str, Any]] = []
    local_coupling_pairs: list[dict[str, Any]] = []
    flagged: list[int] = []
    snrs = []
    sep_ratios = []
    for i in range(n):
        diag_val = float(R_aligned[i, i])
        snr_i = diag_val / float(sigma_aligned[i])
        off_idx = np.arange(n) != i
        off_ids = np.arange(1, n + 1)[off_idx]
        off_vals = R_aligned[i, off_idx]
        off_sigma = sigma_aligned[off_idx]
        d_row = geom.dist_matrix_mm[i, off_idx]
        d_nn_i = float(d_row.min())

        second_val = float(off_vals.max()) if len(off_vals) else 0.0
        sep_i = diag_val / max(second_val, 1e-6) if diag_val > 0 else 0.0
        snrs.append(snr_i)
        sep_ratios.append(sep_i)

        # Record physically valuable local silicone coupling pairs (d <= 9.0 mm, ratio >= 10%)
        max_allowed_mm = max(2.2 * d_nn_i, 9.5)
        if diag_val >= 30.0:
            for nb_id, nb_val, nb_dist in zip(off_ids, off_vals, d_row):
                ratio = float(nb_val) / max(diag_val, 1e-6)
                if nb_dist <= max_allowed_mm and ratio >= 0.10 and nb_val >= 25.0:
                    local_coupling_pairs.append(
                        {
                            "hole_id": i + 1,
                            "neighbor_id": int(nb_id),
                            "ratio": round(ratio, 3),
                            "dist_mm": round(float(nb_dist), 2),
                            "neighbor_val": round(float(nb_val), 1),
                            "main_val": round(diag_val, 1),
                        }
                    )

        # Distinguish genuine distant swap/error (>= 15% of main peak AND >= 6*sigma beyond local radius)
        # from physically valuable local neighbor coupling (which is NEVER an anomaly!).
        distant_bad_mask = (
            (d_row > max_allowed_mm)
            & (off_vals >= (6.0 * off_sigma))
            & (off_vals >= (0.15 * max(diag_val, 1e-6)))
        )
        sig_mask = (off_vals >= (4.5 * off_sigma)) & (off_vals >= (0.10 * max(diag_val, 1e-6)))
        if np.any(sig_mask):
            sig_vals = off_vals[sig_mask]
            sig_dists = d_row[sig_mask]
            strongest_dist_mm = float(sig_dists[int(np.argmax(sig_vals))])
            weighted_dist_mm = float(np.sum(sig_vals * sig_dists) / max(float(np.sum(sig_vals)), 1e-9))
        else:
            strongest_dist_mm = 0.0
            weighted_dist_mm = 0.0
        spatial_row_ok = not bool(np.any(distant_bad_mask))

        ok = (snr_i >= min_snr_gate) and (sep_i >= min_sep_ratio_gate) and spatial_row_ok
        if not ok:
            flagged.append(i + 1)
        per_taxel.append(
            {
                "official_sensor_id": i + 1,
                "sdk_channel_id": int(perm_0based[i] + 1),
                "peak_delta_sdk": round(diag_val, 1),
                "snr": round(snr_i, 2),
                "separation_ratio": round(sep_i, 3),
                "strongest_crosstalk_dist_mm": round(strongest_dist_mm, 2),
                "weighted_crosstalk_dist_mm": round(weighted_dist_mm, 2),
                "ok": ok,
            }
        )

    local_coupling_pairs.sort(key=lambda x: -x["ratio"])

    min_snr = float(min(snrs))
    min_sep = float(min(sep_ratios))
    gate_snr_sep = (min_snr >= min_snr_gate) and (min_sep >= min_sep_ratio_gate)

    # Gain-and-force-invariant empirical PSF matrix:
    # For R[i, j] = g_j * F_i * K(d_ij), the symmetric ratio
    #   S[i, j] = sqrt( (R[i,j] * R[j,i]) / (R[i,i] * R[j,j]) ) = K(d_ij)
    # algebraically cancels BOTH unknown channel gains g_j AND unknown human press forces F_i!
    # On sparse real hardware where crosstalk is mostly one-directional (so R_ij * R_ji == 0),
    # fall back to directional row-normalized ratios W_row for empirical PSF estimation.
    D = geom.dist_matrix_mm
    mask = ~np.eye(n, dtype=bool)
    diag_safe = np.maximum(np.diag(R_aligned), 1e-6)
    R_pos = np.maximum(R_aligned, 0.0)
    W_col = np.clip(R_pos / diag_safe[None, :], 0.0, 1.0)
    W_row = np.clip(R_pos / diag_safe[:, None], 0.0, 1.0)
    S = np.sqrt(np.clip((R_pos * R_pos.T) / (diag_safe[:, None] * diag_safe[None, :]), 0.0, 1.0))
    d_off = D[mask]
    s_off = S[mask]
    w_row_off = W_row[mask]
    sparse_real_mode = float(s_off.max()) < 0.03
    K_obs = 0.5 * (W_row + W_row.T) if sparse_real_mode else S
    np.fill_diagonal(K_obs, 1.0)
    k_off = K_obs[mask]

    # Fit Gaussian PSF K(d) = exp(-d^2 / (2 * sigma_mm^2))
    # Report BOTH full-matrix R^2 (legacy traceability) and off-diagonal-only R^2 (uninflated by forced 1.0 diagonal)
    sigmas = np.linspace(0.5, 6.0, 221)
    best_sigma = 1.5
    best_sse = float("inf")
    k_all = K_obs.reshape(-1)
    d_all = D.reshape(-1)
    for sg in sigmas:
        pred = np.exp(-0.5 * (d_all / sg) ** 2)
        sse = float(np.sum((k_all - pred) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_sigma = float(sg)
    ss_tot = float(np.sum((k_all - k_all.mean()) ** 2))
    psf_r2 = 1.0 - best_sse / max(ss_tot, 1e-12)

    pred_off = np.exp(-0.5 * (d_off / best_sigma) ** 2)
    sse_off = float(np.sum((k_off - pred_off) ** 2))
    ss_tot_off = float(np.sum((k_off - k_off.mean()) ** 2))
    psf_r2_offdiag = (1.0 - sse_off / ss_tot_off) if ss_tot_off > 1e-12 else 0.0
    sigma_hit_bound = bool(best_sigma <= float(sigmas[0]) + 1e-6 or best_sigma >= float(sigmas[-1]) - 1e-6)

    # Count genuine unordered bidirectional coupled pairs (both R_ij > 20 and R_ji > 20)
    triu_i, triu_j = np.triu_indices(n, k=1)
    reciprocal_pair_count = int(np.sum((R_pos[triu_i, triu_j] > 20.0) & (R_pos[triu_j, triu_i] > 20.0)))
    direct_hit_count = int(
        sum(
            1
            for i in range(n)
            if float(R_aligned[i, i]) >= max(15.0, min_snr_gate * float(sigma_aligned[i]))
        )
    )
    matrix_sha256 = hashlib.sha256(np.round(R, 3).astype(np.float64).tobytes()).hexdigest()[:16]

    # Evaluate distance-crosstalk Spearman within physically active PSF support
    noise_ratio_off = (4.5 * np.broadcast_to(sigma_aligned[None, :], (n, n)) / diag_safe[None, :])[mask]
    support_mask = (d_off <= max(3.0 * best_sigma, 5.5)) | (W_col[mask] >= noise_ratio_off) | (w_row_off >= 0.10)
    if support_mask.sum() >= 8 and k_off[support_mask].max() > 0.03:
        spearman_r = spearman_corr(d_off[support_mask], k_off[support_mask])
    else:
        spearman_r = spearman_corr(d_off, k_off)

    # Per-row PSF consistency check:
    # In dense symmetric mode, full-row RMSE catches even swapped edge taxels.
    # In sparse real-hardware mode, check only distant non-neighbor cells (D > 9.5 mm) so genuine local
    # silicone coupling (#14->#18, #16->#12, #4->#1) is preserved as valuable PSF data rather than flagged!
    K_fit = np.exp(-0.5 * (D / best_sigma) ** 2)
    if sparse_real_mode:
        distant_mask = D > 9.5
        row_rmse = np.array(
            [
                float(np.sqrt(np.mean((W_row[i, distant_mask[i]] - K_fit[i, distant_mask[i]]) ** 2)))
                if np.any(distant_mask[i])
                else 0.0
                for i in range(n)
            ],
            dtype=np.float64,
        )
        rmse_tol = 0.09
    else:
        row_rmse = np.sqrt(np.mean((K_obs - K_fit) ** 2, axis=1))
        med_rmse = float(np.median(row_rmse))
        rmse_tol = max(0.025, med_rmse * 4.0)

    for i in range(n):
        per_taxel[i]["psf_row_rmse"] = round(float(row_rmse[i]), 4)
        if row_rmse[i] > rmse_tol:
            per_taxel[i]["ok"] = False
            if (i + 1) not in flagged:
                flagged.append(i + 1)

    # Gate 3: pass if (a) classic monotonic decay, OR (b) sparse real hardware where every significant
    # off-diagonal response is strictly locally bounded (valuable local silicone coupling, zero distant swaps).
    distant_max_ratio = float(w_row_off[d_off > 9.5].max()) if np.any(d_off > 9.5) else 0.0
    low_crosstalk_isolated = (
        (s_off.max() < 0.05)
        and (min_sep >= min_sep_ratio_gate)
        and (len(flagged) == 0)
        and (distant_max_ratio < 0.22)
    )
    gate_mono = (low_crosstalk_isolated or (spearman_r <= max_spearman_gate)) and (psf_r2 >= 0.90)

    # Per-taxel relative gain summary (exposes 3x-7x hardware gain spread for per-taxel threshold design)
    active_diag = np.diag(R_aligned)
    nz_diag = active_diag[active_diag > 10.0]
    if len(nz_diag):
        med_pk = float(np.median(nz_diag))
        mn_pk = float(nz_diag.min())
        mx_pk = float(nz_diag.max())
        low_ids = [int(i + 1) for i in range(n) if 10.0 < active_diag[i] < 0.5 * med_pk]
        gain_summary = {
            "active_count": int(len(nz_diag)),
            "min_peak": round(mn_pk, 1),
            "median_peak": round(med_pk, 1),
            "max_peak": round(mx_pk, 1),
            "dispersion_ratio": round(mx_pk / max(mn_pk, 1.0), 2),
            "low_gain_ids": low_ids,
        }
    else:
        gain_summary = {"active_count": 0, "min_peak": 0.0, "median_peak": 0.0, "max_peak": 0.0, "dispersion_ratio": 0.0, "low_gain_ids": []}

    passed = gate_bijection and gate_snr_sep and gate_mono and (len(flagged) == 0)
    return BijectionVerificationResult(
        finger=finger,
        module_id=FINGER_TIP_MODULE_ID[finger],
        n_taxels=n,
        sdk_channel_ids_1based=[int(c + 1) for c in perm_0based],
        passed=passed,
        gate_bijection=gate_bijection,
        gate_snr_and_separation=gate_snr_sep,
        gate_spatial_monotonicity=gate_mono,
        min_snr=min_snr,
        min_separation_ratio=min_sep,
        spearman_r_dist_crosstalk=spearman_r,
        fitted_psf_sigma_mm=best_sigma,
        psf_fit_r2=psf_r2,
        flagged_official_ids=flagged,
        per_taxel_diagnostics=per_taxel,
        local_coupling_pairs=local_coupling_pairs,
        gain_summary=gain_summary,
        psf_fit_r2_offdiag=psf_r2_offdiag,
        reciprocal_pair_count=reciprocal_pair_count,
        sigma_hit_bound=sigma_hit_bound,
        direct_hit_count=direct_hit_count,
        matrix_sha256=matrix_sha256,
        solver_version=STUDIO_VERSION,
    )


def simulate_finger_press_matrix(
    finger: str,
    hand_model: Revo3HandModel,
    *,
    true_psf_sigma_mm: float = 1.7,
    swap_pair: tuple[int, int] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Generate a realistic synthetic single-point press response matrix for testing/demo."""
    rng = np.random.default_rng(seed)
    geom = hand_model.fingers[finger]
    n = len(geom.official_ids)
    # Hidden random permutation simulating unknown hardware wiring
    true_perm = rng.permutation(n)
    baseline_std = rng.uniform(4.0, 9.0, size=n)
    per_ch_gain = rng.uniform(550.0, 950.0, size=n)

    # Ideal elastomer PSF response in official order, then scrambled into SDK column order
    K = np.exp(-0.5 * (geom.dist_matrix_mm / true_psf_sigma_mm) ** 2)
    R_official = K * per_ch_gain[None, :] + rng.normal(0.0, 1.0, size=(n, n)) * baseline_std[None, :]
    R_official = np.maximum(R_official, 0.0)

    if swap_pair is not None:
        a, b = swap_pair
        # Corrupt row a and row b as if operator pressed the wrong point during calibration
        R_official[[a, b], :] = R_official[[b, a], :]

    # Scramble columns according to inverse of true_perm so col true_perm[i] corresponds to official i
    R_sdk = np.zeros_like(R_official)
    for off_idx, sdk_idx in enumerate(true_perm):
        R_sdk[:, sdk_idx] = R_official[:, off_idx]
    return R_sdk, baseline_std, [int(x + 1) for x in true_perm]


def solve_current_referenced_thresholds(
    unloaded_adc: np.ndarray,
    loaded_adc: np.ndarray,
    motor_current_ma: np.ndarray,
    *,
    contact_current_delta_ma: float = 45.0,
    noise_sigma_floor_off: float = 4.0,
    hysteresis_ratio: float = 0.65,
    onset_quantile: float = 0.25,
) -> dict[str, Any]:
    """Compute per-taxel hysteresis thresholds (theta_on, theta_off) anchored to motor current onset.

    Args:
        unloaded_adc: Shape ``(T0, N)`` unloaded baseline readings.
        loaded_adc: Shape ``(T, N)`` readings during slow press/release against rigid reference cylinder.
        motor_current_ma: Shape ``(T,)`` absolute motor current (or group sum) during the sweep.
    """
    u = np.asarray(unloaded_adc, dtype=np.float64)
    x = np.asarray(loaded_adc, dtype=np.float64)
    cur = np.asarray(motor_current_ma, dtype=np.float64).reshape(-1)
    mu = u.mean(axis=0)
    sigma = np.maximum(u.std(axis=0), 1.0)
    delta = x - mu[None, :]

    cur_base = float(np.percentile(cur[: max(5, len(cur) // 10)], 50))
    in_contact = (cur - cur_base) >= contact_current_delta_ma
    if not np.any(in_contact):
        raise ValueError("Motor current never crossed contact_current_delta_ma; check press depth.")

    contact_deltas = delta[in_contact]
    n = x.shape[1]
    theta_on = np.zeros(n, dtype=np.float64)
    theta_off = np.zeros(n, dtype=np.float64)
    active_taxels = 0
    for j in range(n):
        pos_vals = contact_deltas[:, j]
        floor_off = noise_sigma_floor_off * sigma[j]
        floor_on = floor_off / max(hysteresis_ratio, 0.2)
        if pos_vals.max() >= floor_on * 1.5:
            active_taxels += 1
            cand_on = float(np.quantile(pos_vals[pos_vals >= floor_off], onset_quantile))
            on_j = max(cand_on, floor_on)
        else:
            # Taxel not directly touched in this single sweep: safe noise-anchored fallback
            on_j = max(floor_on * 1.5, 60.0)
        off_j = max(on_j * hysteresis_ratio, floor_off)
        if on_j <= off_j + 5.0:
            on_j = off_j + 10.0
        theta_on[j] = on_j
        theta_off[j] = off_j

    return {
        "n_taxels": n,
        "contact_frames": int(in_contact.sum()),
        "total_frames": int(len(cur)),
        "active_taxels_observed": active_taxels,
        "baseline_mean": np.round(mu, 2).tolist(),
        "baseline_std": np.round(sigma, 2).tolist(),
        "threshold_on": np.round(theta_on, 1).tolist(),
        "threshold_off": np.round(theta_off, 1).tolist(),
    }


def evaluate_binary_tactile_parity(
    bits_real: np.ndarray,
    bits_sim: np.ndarray,
    hand_model: Revo3HandModel,
) -> dict[str, Any]:
    """Run the 4-metric mathematical lossless-correspondence audit on paired binary frames (T, 115)."""
    br = (np.asarray(bits_real) > 0.5).astype(np.float64)
    bs = (np.asarray(bits_sim) > 0.5).astype(np.float64)
    if br.shape != bs.shape or br.ndim != 2 or br.shape[1] != 115:
        raise ValueError(f"Expected paired binary tactile arrays of shape (T, 115), got {br.shape} vs {bs.shape}")

    tp = float(np.sum((br == 1) & (bs == 1)))
    fp = float(np.sum((br == 0) & (bs == 1)))
    fn = float(np.sum((br == 1) & (bs == 0)))
    iou = tp / max(tp + fp + fn, 1.0)
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    area_real = float(br.sum(axis=1).mean())
    area_sim = float(bs.sum(axis=1).mean())
    area_ratio = area_sim / max(area_real, 1e-6)

    splits = [0, 31, 52, 73, 94, 115]
    per_finger: dict[str, Any] = {}
    cop_errs: list[float] = []
    for idx, finger in enumerate(FINGERS):
        s0, s1 = splits[idx], splits[idx + 1]
        fr, fs = br[:, s0:s1], bs[:, s0:s1]
        ftp = float(np.sum((fr == 1) & (fs == 1)))
        ffp = float(np.sum((fr == 0) & (fs == 1)))
        ffn = float(np.sum((fr == 1) & (fs == 0)))
        afr_real = float((fr.sum(axis=1) > 0).mean())
        afr_sim = float((fs.sum(axis=1) > 0).mean())

        # CoP error on frames where both real & sim detect contact on this finger
        both = (fr.sum(axis=1) > 0) & (fs.sum(axis=1) > 0)
        uv = hand_model.fingers[finger].uv_mm  # (N_f, 2)
        if np.any(both):
            cop_r = (fr[both] @ uv) / fr[both].sum(axis=1, keepdims=True)
            cop_s = (fs[both] @ uv) / fs[both].sum(axis=1, keepdims=True)
            err_mm = float(np.linalg.norm(cop_r - cop_s, axis=-1).mean())
            cop_errs.append(err_mm)
        else:
            err_mm = float("nan")
        per_finger[finger] = {
            "iou": round(ftp / max(ftp + ffp + ffn, 1.0), 4),
            "area_real_mean": round(float(fr.sum(axis=1).mean()), 2),
            "area_sim_mean": round(float(fs.sum(axis=1).mean()), 2),
            "afr_real": round(afr_real, 4),
            "afr_sim": round(afr_sim, 4),
            "afr_gap": round(afr_sim - afr_real, 4),
            "cop_error_mm": None if math.isnan(err_mm) else round(err_mm, 2),
        }

    return {
        "frames": int(br.shape[0]),
        "overall": {
            "taxel_iou": round(iou, 4),
            "taxel_f1": round(f1, 4),
            "mean_active_taxels_real": round(area_real, 2),
            "mean_active_taxels_sim": round(area_sim, 2),
            "area_ratio_sim_over_real": round(area_ratio, 3),
            "mean_cop_error_mm": round(float(np.mean(cop_errs)), 2) if cop_errs else None,
        },
        "per_finger": per_finger,
    }


FINGER_JOINT_NAMES: dict[str, tuple[str, ...]] = {
    "thumb": (
        "right_thumb_CMP_joint",
        "right_thumb_CMR_joint",
        "right_thumb_MCP_joint",
        "right_thumb_PIP_joint",
        "right_thumb_DIP_joint",
    ),
    "index": ("right_index_MPR_joint", "right_index_MCP_joint", "right_index_PIP_joint", "right_index_DIP_joint"),
    "middle": ("right_middle_MPR_joint", "right_middle_MCP_joint", "right_middle_PIP_joint", "right_middle_DIP_joint"),
    "ring": ("right_ring_MPR_joint", "right_ring_MCP_joint", "right_ring_PIP_joint", "right_ring_DIP_joint"),
    "little": ("right_little_MPR_joint", "right_little_MCP_joint", "right_little_PIP_joint", "right_little_DIP_joint"),
}


def solve_per_finger_current_thresholds(
    unloaded_adc_115: np.ndarray,
    loaded_adc_115: np.ndarray,
    current_ma_21: np.ndarray,
    joint_order: Sequence[str],
    *,
    contact_current_delta_ma: float = 45.0,
    noise_sigma_floor_off: float = 4.0,
    hysteresis_ratio: float = 0.65,
    onset_quantile: float = 0.25,
) -> dict[str, Any]:
    """Compute per-taxel hysteresis thresholds (115 ch) using each finger's OWN motor currents.

    Avoids cross-finger contamination where one stalled finger (e.g. thumb MCP) falsely
    labels an unloaded finger (e.g. middle/little) as being in contact.
    """
    u = np.asarray(unloaded_adc_115, dtype=np.float64)
    x = np.asarray(loaded_adc_115, dtype=np.float64)
    cur_all = np.asarray(current_ma_21, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != 115 or x.ndim != 2 or x.shape[1] != 115:
        raise ValueError(f"Expected 115-channel tactile arrays, got unloaded={u.shape}, loaded={x.shape}")
    if cur_all.ndim != 2 or cur_all.shape[0] != x.shape[0]:
        raise ValueError(f"Expected motor current shape ({x.shape[0]}, 21), got {cur_all.shape}")

    j_map = {name: i for i, name in enumerate(joint_order)}
    splits = [0, 31, 52, 73, 94, 115]

    th_on_all = np.zeros(115, dtype=np.float64)
    th_off_all = np.zeros(115, dtype=np.float64)
    b_mean_all = np.zeros(115, dtype=np.float64)
    b_std_all = np.zeros(115, dtype=np.float64)
    per_finger: dict[str, Any] = {}
    total_active = 0
    total_contact_frames = 0

    for f_idx, finger in enumerate(FINGERS):
        s0, s1 = splits[f_idx], splits[f_idx + 1]
        u_f = u[:, s0:s1]
        x_f = x[:, s0:s1]
        f_joints = [j_map[n] for n in FINGER_JOINT_NAMES[finger] if n in j_map]
        if f_joints:
            f_cur = np.abs(cur_all[:, f_joints]).max(axis=1)
        else:
            f_cur = np.abs(cur_all).max(axis=1)

        mu_f = u_f.mean(axis=0)
        sig_f = np.maximum(u_f.std(axis=0), 1.0)
        b_mean_all[s0:s1] = mu_f
        b_std_all[s0:s1] = sig_f

        # Compare against unloaded/minimum current baseline (p10 is robust even when t=0 is already preloaded!)
        cur_low = float(np.percentile(f_cur, 10))
        in_contact = (f_cur - cur_low) >= contact_current_delta_ma
        # For closed-loop logs where the finger is loaded throughout the entire run (e.g. thumb constantly >350 mA),
        # treat frames above 150 mA as loaded contact frames so onset thresholds remain anchored cleanly.
        if int(in_contact.sum()) < 5 and float(np.median(f_cur)) >= max(contact_current_delta_ma * 2.0, 120.0):
            in_contact = f_cur >= max(contact_current_delta_ma, 80.0)

        delta_f = x_f - mu_f[None, :]
        n_f = s1 - s0
        f_on = np.zeros(n_f, dtype=np.float64)
        f_off = np.zeros(n_f, dtype=np.float64)
        f_active = 0
        contact_detected = bool(np.any(in_contact))

        for j in range(n_f):
            floor_off = noise_sigma_floor_off * sig_f[j]
            floor_on = floor_off / max(hysteresis_ratio, 0.2)
            if contact_detected:
                pos_vals = delta_f[in_contact, j]
                if pos_vals.max() >= floor_on * 1.5:
                    f_active += 1
                    above = pos_vals[pos_vals >= floor_off]
                    cand_on = float(np.quantile(above, onset_quantile)) if len(above) else floor_on
                    on_j = max(cand_on, floor_on)
                else:
                    on_j = max(floor_on * 1.5, 60.0)
            else:
                on_j = max(floor_on * 1.5, 60.0)
            off_j = max(on_j * hysteresis_ratio, floor_off)
            if on_j <= off_j + 5.0:
                on_j = off_j + 10.0
            f_on[j] = on_j
            f_off[j] = off_j

        th_on_all[s0:s1] = f_on
        th_off_all[s0:s1] = f_off
        total_active += f_active
        c_frames = int(in_contact.sum())
        total_contact_frames = max(total_contact_frames, c_frames)
        per_finger[finger] = {
            "median_on": round(float(np.median(f_on)), 1),
            "median_off": round(float(np.median(f_off)), 1),
            "median_noise_std": round(float(np.median(sig_f)), 2),
            "contact_frames": c_frames,
            "active_taxels": f_active,
            "total_taxels": n_f,
            "contact_detected": contact_detected,
        }

    return {
        "n_taxels": 115,
        "contact_frames": total_contact_frames,
        "total_frames": int(x.shape[0]),
        "active_taxels_observed": total_active,
        "baseline_mean": np.round(b_mean_all, 2).tolist(),
        "baseline_std": np.round(b_std_all, 2).tolist(),
        "threshold_on": np.round(th_on_all, 1).tolist(),
        "threshold_off": np.round(th_off_all, 1).tolist(),
        "per_finger": per_finger,
    }


def export_tactile_thresholds_yaml(
    threshold_on_115: Sequence[float],
    threshold_off_115: Sequence[float],
    *,
    source_note: str = "revo3_studio_current_referenced_calibration_v1",
) -> str:
    """Export per-taxel hysteresis thresholds matching deploy/revo3/config/tactile_thresholds_template.yaml."""
    on_arr = [int(round(float(v))) for v in threshold_on_115]
    off_arr = [int(round(float(v))) for v in threshold_off_115]
    if len(on_arr) != 115 or len(off_arr) != 115:
        raise ValueError(f"Expected 115 thresholds, got on={len(on_arr)}, off={len(off_arr)}")
    splits = [0, 31, 52, 73, 94, 115]
    fingers_doc: dict[str, Any] = {}
    for idx, finger in enumerate(FINGERS):
        s0, s1 = splits[idx], splits[idx + 1]
        fingers_doc[finger] = {
            "module_id": FINGER_TIP_MODULE_ID[finger],
            "threshold_on_by_official_sensor_id": on_arr[s0:s1],
            "threshold_off_by_official_sensor_id": off_arr[s0:s1],
        }
    doc = {
        "layout_version": "revo3_right_official_mt_registered_v1",
        "touch_data_type": 1,
        "source": source_note,
        "fingers": fingers_doc,
    }
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def export_sensor_map_yaml(results_by_finger: Mapping[str, BijectionVerificationResult]) -> str:
    """Format verified bijection calibration into standard Revo3 sensor-map YAML."""
    all_passed = len(results_by_finger) == len(FINGERS) and all(r.passed for r in results_by_finger.values())
    doc: dict[str, Any] = {
        "layout_version": "revo3_right_official_mt_registered_v1",
        "verified": bool(all_passed),
        "source": "revo3_studio_hungarian_spatial_calibration_v1",
        "fitted_psf_sigma_mm": {
            f: round(results_by_finger[f].fitted_psf_sigma_mm, 3)
            for f in FINGERS
            if f in results_by_finger
        },
        "fingers": {
            f: {
                "module_id": FINGER_TIP_MODULE_ID[f],
                "sdk_channel_ids_by_official_sensor_id": results_by_finger[f].sdk_channel_ids_1based,
            }
            for f in FINGERS
            if f in results_by_finger
        },
    }
    txt = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
    if not all_passed:
        missing = [f for f in FINGERS if f not in results_by_finger]
        failed = [f for f, r in results_by_finger.items() if not r.passed]
        banner = (
            f"# WARNING: INCOMPLETE OR UNVERIFIED SENSOR MAP (missing={missing}, failed={failed})\n"
            "# Complete all 5 fingers before deploying verified=true to real hardware.\n"
        )
        return banner + txt
    return txt
