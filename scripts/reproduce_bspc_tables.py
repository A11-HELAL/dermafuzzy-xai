"""Read-only BSPC Manuscript Metric Reproduction & Verification Script.

Reads `artifacts/cv_5fold/cv_oof_predictions.csv` without modifying any file on
disk and reproduces all manuscript verification tables:
  1. Cohort Accounting (rows, melanoma/nevus counts, unique lesions, fold sizes)
  2. 5-Fold CV Mean +/- SD and Pooled OOF ROC-AUC across all 6 tiers / ablations
     (including leave-one-fold-out `Fuzzy-Only` Mamdani FIS re-evaluation)
  3. Fold-level Paired t-Tests (df = 4, `scipy.stats.ttest_rel`)
  4. Saliency Gate `alpha` Telemetry (mean, median, IQR, attenuated vs unattenuated)
  5. Calibration Diagnostics (10-bin uniform ECE and Brier score)
  6. Decision Curve Analysis (DCA Net Benefit at p_t = 0.35 and p_t = 0.50)

Uses only Python stdlib, NumPy, SciPy, and `dermafuzzy_core` (zero TensorFlow/Keras).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
from scipy import stats as scipy_stats

# Resolve repo root & pure core package cleanly from any CWD
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
_PACKAGES_DIR: Final[Path] = _REPO_ROOT / "packages"
if str(_PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(_PACKAGES_DIR))

from dermafuzzy_core.config import DermaConfig, load_config
from dermafuzzy_core.fis_engine import (
    FISCalibration,
    calibrate_fis_percentiles,
    evaluate_mamdani_fis,
)

DEFAULT_OOF_CSV: Final[Path] = _REPO_ROOT / "artifacts" / "cv_5fold" / "cv_oof_predictions.csv"

STANDARD_THRESHOLD: Final[float] = 0.50
TRIAGE_THRESHOLD: Final[float] = 0.35
RISK_DIVISOR: Final[float] = 100.0
PERCENT_SCALE: Final[float] = 100.0
GATE_ATTENUATION_CUTOFF: Final[float] = 0.25
CALIBRATION_BINS: Final[int] = 10
DCA_THRESHOLDS: Final[tuple[float, ...]] = (0.35, 0.50)
AUC_TIE_FALLBACK: Final[float] = 0.50
MIN_CALIBRATION_ROWS: Final[int] = 4


def _load_cv_oof_rows(csv_path: Path) -> list[dict[str, Any]]:
    """Load `cv_oof_predictions.csv` in strict read-only mode and cast numeric fields."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"OOF predictions CSV not found: {csv_path}")

    parsed: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            parsed.append({
                "fold": int(raw["fold"]),
                "image_id": str(raw["image_id"]),
                "lesion_id": str(raw["lesion_id"]),
                "label": int(raw["label"]),
                "in_balanced_test": int(raw["in_balanced_test"]),
                "p_cnn": float(raw["p_cnn"]),
                "p_crisp": float(raw["p_crisp"]),
                "d_ver_sqrt": float(raw["d_ver_sqrt"]),
                "alpha": float(raw["alpha"]),
                "A": float(raw["A"]),
                "B_geo": float(raw["B_geo"]),
                "B_grad": float(raw["B_grad"]),
                "B_fuzzy": float(raw["B_fuzzy"]),
                "C": float(raw["C"]),
                "risk_score": float(raw["risk_score"]),
            })
    if not parsed:
        raise ValueError(f"OOF CSV contains 0 rows: {csv_path}")
    return parsed


def _roc_auc_exact(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact tie-aware ROC-AUC using average midranks (Mann-Whitney U)."""
    pos = y_bin == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y_bin) - n_pos
    if n_pos == 0 or n_neg == 0 or np.all(scores == scores[0]):
        return AUC_TIE_FALLBACK
    ranks = scipy_stats.rankdata(scores, method="average")
    auc = (float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def _pr_auc_exact(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact step-function Average Precision (PR-AUC) with tie grouping."""
    n_pos = int(np.sum(y_bin == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_bin[order]
    s_sorted = scores[order]
    distinct_idx = np.flatnonzero(np.r_[np.diff(s_sorted) != 0.0, True])
    tps = np.cumsum(y_sorted, dtype=np.float64)[distinct_idx]
    fps = (distinct_idx.astype(np.float64) + 1.0) - tps
    precisions = tps / (tps + fps)
    recalls = tps / float(n_pos)
    prev_recalls = np.r_[0.0, recalls[:-1]]
    return float(np.clip(np.sum((recalls - prev_recalls) * precisions), 0.0, 1.0))


def _compute_binary_metrics(y_bin: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute Accuracy, Sensitivity, Specificity, Precision, F1, ROC-AUC, and PR-AUC."""
    pred = scores >= threshold
    pos = y_bin == 1
    neg = y_bin == 0
    tp = int(np.sum(pos & pred))
    tn = int(np.sum(neg & (~pred)))
    fp = int(np.sum(neg & pred))
    fn = int(np.sum(pos & (~pred)))

    acc = float((tp + tn) / len(y_bin))
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(2.0 * prec * sens / (prec + sens)) if (prec + sens) > 0.0 else 0.0
    return {
        "accuracy": acc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1_score": f1,
        "roc_auc": _roc_auc_exact(y_bin, scores),
        "pr_auc": _pr_auc_exact(y_bin, scores),
    }


def _evaluate_fuzzy_only_oof(
    rows: Sequence[Mapping[str, Any]],
    folds: Sequence[int],
    config: DermaConfig,
) -> dict[int, np.ndarray]:
    """Evaluate leave-one-fold-out Fuzzy-Only (no gate) scores per fold.

    For each fold k, calibrates percentiles strictly on a 1:1 class-balanced subset
    of the remaining 4 folds using `[A, B_fuzzy, C, p_cnn]`, then runs Mamdani FIS
    inference on fold k with un-gated `p_cnn` in slot D.
    """
    fold_scores: dict[int, np.ndarray] = {}
    for k in folds:
        balanced_train = [
            r for r in rows if int(r["fold"]) != k and int(r["in_balanced_test"]) == 1
        ]
        if len(balanced_train) < MIN_CALIBRATION_ROWS:
            raise RuntimeError(f"Insufficient calibration rows outside fold {k}: {len(balanced_train)}")

        mat = np.asarray(
            [[r["A"], r["B_fuzzy"], r["C"], r["p_cnn"]] for r in balanced_train],
            dtype=np.float64,
        )
        cal: FISCalibration = calibrate_fis_percentiles(mat, config=config)

        test_rows = [r for r in rows if int(r["fold"]) == k]
        fold_scores[k] = np.asarray(
            [
                evaluate_mamdani_fis([r["A"], r["B_fuzzy"], r["C"], r["p_cnn"]], cal, config=config).risk_score
                / RISK_DIVISOR
                for r in test_rows
            ],
            dtype=np.float64,
        )
    return fold_scores


def _collect_tier_arrays(
    rows: Sequence[Mapping[str, Any]],
    folds: Sequence[int],
    fuzzy_only_by_fold: Mapping[int, np.ndarray],
) -> dict[str, dict[str, Any]]:
    """Aggregate per-fold metrics and pooled arrays across all 6 comparison tiers."""
    tier_defs = (
        ("Raw MobileNetV2 (p >= 0.50)", "p_cnn", STANDARD_THRESHOLD),
        ("Crisp ABCD Baseline (p >= 0.50)", "p_crisp", STANDARD_THRESHOLD),
        ("Gate-Only (D_verified >= 0.50)", "d_ver_sqrt", STANDARD_THRESHOLD),
        ("Fuzzy-Only (5-rule FIS, no gate)", "fuzzy_only", STANDARD_THRESHOLD),
        ("DermaFuzzy-XAI (R >= 50%)", "risk_norm", STANDARD_THRESHOLD),
        ("DermaFuzzy-XAI Triage (R >= 35%)", "risk_norm", TRIAGE_THRESHOLD),
    )

    results: dict[str, dict[str, Any]] = {}
    for title, key, cutoff in tier_defs:
        per_fold: list[dict[str, float]] = []
        pooled_y_list: list[np.ndarray] = []
        pooled_s_list: list[np.ndarray] = []

        for k in folds:
            fr = [r for r in rows if int(r["fold"]) == k]
            yk = np.asarray([int(r["label"]) for r in fr], dtype=np.int32)
            if key == "fuzzy_only":
                sk = fuzzy_only_by_fold[k]
            elif key == "risk_norm":
                sk = np.asarray([float(r["risk_score"]) / RISK_DIVISOR for r in fr], dtype=np.float64)
            else:
                sk = np.asarray([float(r[key]) for r in fr], dtype=np.float64)

            per_fold.append(_compute_binary_metrics(yk, sk, threshold=cutoff))
            pooled_y_list.append(yk)
            pooled_s_list.append(sk)

        pooled_y = np.concatenate(pooled_y_list)
        pooled_s = np.concatenate(pooled_s_list)
        results[title] = {
            "per_fold": per_fold,
            "pooled_roc_auc": _roc_auc_exact(pooled_y, pooled_s),
            "pooled_pr_auc": _pr_auc_exact(pooled_y, pooled_s),
        }
    return results


def _compute_ece_brier(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = CALIBRATION_BINS) -> tuple[float, float]:
    """Compute 10-bin uniform Expected Calibration Error (ECE) and Brier score."""
    brier = float(np.mean((probs - y_bin) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(len(y_bin))
    for idx in range(n_bins):
        upper_mask = probs <= edges[idx + 1] if idx == n_bins - 1 else probs < edges[idx + 1]
        in_bin = (probs >= edges[idx]) & upper_mask
        if np.any(in_bin):
            weight = float(np.sum(in_bin)) / n_total
            ece += weight * abs(float(np.mean(y_bin[in_bin])) - float(np.mean(probs[in_bin])))
    return ece, brier


def _compute_net_benefit(y_bin: np.ndarray, scores: np.ndarray, p_t: float) -> tuple[float, float]:
    """Compute model DCA Net Benefit vs Treat-All baseline at decision probability p_t."""
    n = float(len(y_bin))
    pred = scores >= p_t
    tp = float(np.sum((pred == 1) & (y_bin == 1)))
    fp = float(np.sum((pred == 1) & (y_bin == 0)))
    odds = p_t / (1.0 - p_t)
    nb_model = (tp / n) - (fp / n) * odds
    prevalence = float(np.mean(y_bin))
    nb_all = prevalence - (1.0 - prevalence) * odds
    return nb_model, nb_all


def _print_cohort_and_cv_tables(rows: Sequence[Mapping[str, Any]], folds: Sequence[int], results: Mapping[str, Any]) -> None:
    """Print cohort accounting and 5-fold CV Mean +/- SD + Pooled OOF tables."""
    n_total = len(rows)
    n_mel = sum(int(r["label"]) == 1 for r in rows)
    n_nv = sum(int(r["label"]) == 0 for r in rows)
    n_lesions = len({r["lesion_id"] for r in rows})

    print("=" * 102)
    print("1. COHORT ACCOUNTING (read directly from artifacts/cv_5fold/cv_oof_predictions.csv)")
    print("=" * 102)
    print(f"Total Images: {n_total:,} ({n_mel:,} mel, {n_nv:,} nv) | Unique lesion_id: {n_lesions:,}")
    for k in folds:
        fr = [r for r in rows if int(r["fold"]) == k]
        fm = sum(int(r["label"]) == 1 for r in fr)
        print(f"  Fold {k}: N={len(fr)} ({fm} mel, {len(fr) - fm} nv)")

    print("\n" + "=" * 102)
    print("2. 5-FOLD CV MEAN +/- SD & POOLED OOF ROC-AUC (N = 3,339)")
    print("=" * 102)
    header = (
        f"{'Tier / Ablation':<35} | {'Accuracy':<12} | {'Sens':<12} | {'Spec':<12} | "
        f"{'Prec':<12} | {'F1':<12} | {'Fold AUC':<15} | {'Pooled AUC':<10} | {'Fold PR-AUC'}"
    )
    print(header)
    print("-" * len(header))
    for title, data in results.items():
        pf = data["per_fold"]
        def _ms(m: str, pct: bool = True) -> str:
            vals = np.asarray([f[m] for f in pf], dtype=np.float64)
            scale = PERCENT_SCALE if pct else 1.0
            fmt = ".1f" if pct else ".4f"
            return f"{np.mean(vals)*scale:{fmt}}+/-{np.std(vals, ddof=1)*scale:{fmt}}"

        print(
            f"{title:<35} | {_ms('accuracy'):<12} | {_ms('sensitivity'):<12} | {_ms('specificity'):<12} | "
            f"{_ms('precision'):<12} | {_ms('f1_score'):<12} | {_ms('roc_auc', False):<15} | "
            f"{data['pooled_roc_auc']:<10.4f} | {_ms('pr_auc', False)}"
        )


def _print_paired_ttests(results: Mapping[str, Any]) -> None:
    """Print fold-level paired t-tests (df = 4) between DermaFuzzy-XAI and key comparators."""
    df_folds = results["DermaFuzzy-XAI (R >= 50%)"]["per_fold"]
    crisp_folds = results["Crisp ABCD Baseline (p >= 0.50)"]["per_fold"]
    cnn_folds = results["Raw MobileNetV2 (p >= 0.50)"]["per_fold"]
    gate_folds = results["Gate-Only (D_verified >= 0.50)"]["per_fold"]

    comparisons = (
        ("DermaFuzzy-XAI vs Crisp ABCD (ROC-AUC)", df_folds, crisp_folds, "roc_auc", False),
        ("DermaFuzzy-XAI vs Crisp ABCD (Specificity)", df_folds, crisp_folds, "specificity", True),
        ("DermaFuzzy-XAI vs Raw MobileNetV2 (ROC-AUC)", df_folds, cnn_folds, "roc_auc", False),
        ("DermaFuzzy-XAI vs Gate-Only (ROC-AUC)", df_folds, gate_folds, "roc_auc", False),
    )

    print("\n" + "=" * 102)
    print("3. FOLD-LEVEL PAIRED t-TESTS (df = 4)")
    print("=" * 102)
    for label, a_folds, b_folds, key, pct in comparisons:
        scale = PERCENT_SCALE if pct else 1.0
        a_arr = np.asarray([f[key] * scale for f in a_folds], dtype=np.float64)
        b_arr = np.asarray([f[key] * scale for f in b_folds], dtype=np.float64)
        diff = a_arr - b_arr
        t_stat, p_val = scipy_stats.ttest_rel(a_arr, b_arr)
        unit = "%" if pct else ""
        fmt = ".1f" if pct else ".4f"
        print(
            f"  {label:<45}: Delta={np.mean(diff):+{fmt}}{unit} +/- {np.std(diff, ddof=1):{fmt}}{unit} | "
            f"t(4)={float(t_stat):+.2f} | p={float(p_val):.5f}"
        )


def _print_telemetry_calibration_and_dca(rows: Sequence[Mapping[str, Any]]) -> None:
    """Print Gate alpha summary, 10-bin ECE & Brier scores, and DCA Net Benefit."""
    y_bin = np.asarray([int(r["label"]) for r in rows], dtype=np.int32)
    alphas = np.asarray([float(r["alpha"]) for r in rows], dtype=np.float64)
    p_cnn = np.asarray([float(r["p_cnn"]) for r in rows], dtype=np.float64)
    p_risk = np.asarray([float(r["risk_score"]) / RISK_DIVISOR for r in rows], dtype=np.float64)

    n_total = len(rows)
    n_att = int(np.sum(alphas < GATE_ATTENUATION_CUTOFF))
    n_unatt = n_total - n_att
    q25, q50, q75 = np.percentile(alphas, [25.0, 50.0, 75.0])

    print("\n" + "=" * 102)
    print("4. SALIENCY GATE ALPHA TELEMETRY (N = 3,339)")
    print("=" * 102)
    print(f"  Mean alpha={np.mean(alphas):.3f} | Median={q50:.3f} | IQR=[{q25:.3f}, {q75:.3f}]")
    print(f"  Actively Attenuated (alpha < {GATE_ATTENUATION_CUTOFF:.2f}): {n_att:,}/{n_total:,} ({100.0 * n_att / n_total:.1f}%)")
    print(f"  Unattenuated (g = 1.0, alpha >= {GATE_ATTENUATION_CUTOFF:.2f}): {n_unatt:,}/{n_total:,} ({100.0 * n_unatt / n_total:.1f}%)")

    ece_cnn, brier_cnn = _compute_ece_brier(y_bin, p_cnn)
    ece_df, brier_df = _compute_ece_brier(y_bin, p_risk)
    print("\n" + "=" * 102)
    print("5. SCORE CALIBRATION DIAGNOSTICS (10-BIN UNIFORM ECE & BRIER, N = 3,339)")
    print("=" * 102)
    print(f"  Raw MobileNetV2 (p_cnn)     : ECE = {ece_cnn:.4f} | Brier = {brier_cnn:.4f}")
    print(f"  DermaFuzzy-XAI (risk / 100) : ECE = {ece_df:.4f} | Brier = {brier_df:.4f}")

    print("\n" + "=" * 102)
    print("6. DECISION CURVE ANALYSIS — CLINICAL NET BENEFIT (N = 3,339)")
    print("=" * 102)
    for p_t in DCA_THRESHOLDS:
        nb_df, nb_all = _compute_net_benefit(y_bin, p_risk, p_t)
        nb_cnn, _ = _compute_net_benefit(y_bin, p_cnn, p_t)
        print(
            f"  Threshold p_t = {p_t:.2f} : DermaFuzzy-XAI = {nb_df:+.4f} | "
            f"Raw MobileNetV2 = {nb_cnn:+.4f} | Treat-All = {nb_all:+.4f}"
        )


def main() -> None:
    """Execute read-only reproduction of all BSPC manuscript verification tables."""
    config = load_config()
    rows = _load_cv_oof_rows(DEFAULT_OOF_CSV)
    folds = sorted({int(r["fold"]) for r in rows})
    fuzzy_only_by_fold = _evaluate_fuzzy_only_oof(rows, folds, config)
    results = _collect_tier_arrays(rows, folds, fuzzy_only_by_fold)

    _print_cohort_and_cv_tables(rows, folds, results)
    _print_paired_ttests(results)
    _print_telemetry_calibration_and_dca(rows)


if __name__ == "__main__":
    main()
