# DermaFuzzy-XAI

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue.svg)](.github/workflows/ci.yml)
[![Python 3.12 | 3.14](https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Constitution Principle I](https://img.shields.io/badge/Pure%20Core-Zero%20ML%20Skew-brightgreen.svg)](#engineering-constitution--guarantees)
[![Tests Passing](https://img.shields.io/badge/Tests-290%20Passing-success.svg)](tests/)

> **DermaFuzzy-XAI: Explainable Melanoma Diagnosis via Perilesional Fuzzy Border Uncertainty and Mask-Constrained Deep Features**

> **Research Prototype Disclaimer:** DermaFuzzy-XAI is an academic research prototype evaluated retrospectively on the HAM10000 benchmark. It is not a certified medical device and is not intended for standalone clinical diagnosis or treatment decisions.

---

## Executive Summary & Clinical Motivation

Deep convolutional neural networks (such as MobileNetV2) achieve high sensitivity for melanoma detection on curated dermatoscopic benchmarks. However, in real-world clinical practice, black-box CNNs are notoriously susceptible to **spurious peripheral artifacts**—such as dermoscopic ruler markings, gel air bubbles, surgical ink, and skin folds. When a deep model attends to off-lesion artifacts rather than melanocytic atypia, it yields catastrophic false positives, driving unnecessary invasive biopsies and undermining clinician trust.

**DermaFuzzy-XAI** resolves this critical safety barrier by coupling an **ABCD-inspired dermatological descriptor set** (Asymmetry $A$, perilesional fuzzy Border irregularity $B_{fuzzy}$, CIELAB Color variegation $C$, and Attention-Verified Deep Confidence $D_{verified}$ substituting for physical millimeter Diameter, which is absent in HAM10000) with a **Concave Square-Root Saliency Trust Gate** ($g(\alpha) = \min(1.0, \sqrt{\alpha / 0.25})$, $D_{verified} = \text{clip}(p_{cnn} \cdot g(\alpha), 0, 1)$) inside an auditable, data-calibrated **Mamdani Fuzzy Inference System (FIS)**. If a deep network's high confidence is driven by a peripheral ruler marking, the spatial overlap $\alpha$ approaches zero, suppressing $D_{verified}$ and activating the clinical **Saliency Veto Rule ($R_5$)**, attenuating the malignancy risk score toward the benign range.

**Scientific Framing:** DermaFuzzy-XAI explicitly quantifies both what an interpretability layer **costs** a dermoscopic classifier (`-0.0187` ROC-AUC on 5-fold cross-validation; `0.8908` $\rightarrow$ `0.8617` on the `N = 446` clean split) and what it **buys** (5 composite clinical IF-THEN rules $R_1$–$R_5$, selectable high-sensitivity clinical triage at `R >= 35%`, and `0.0%` benign specificity drop under synthetic peripheral ruler and surgical-ink perturbations).

---

## 6-Room System Architecture

DermaFuzzy-XAI is organized into 6 strictly decoupled, auditable architectural rooms:

```mermaid
flowchart TD
    subgraph Room1["Room 1: Config Engine"]
        cfg["derma_config.yaml\n(Immutable, Typed, Validated)"]
    end

    subgraph Room2["Room 2: Preprocessing"]
        raw["Dermoscopic RGB Image"] --> hair["DullRazor Hair Removal (Telea)"]
        hair --> clahe["LAB Contrast-Limited AHE"]
        clahe --> seg["Otsu Adaptive Lesion Segmentation"]
        seg --> ring["Morphological Boundary Ring Extraction"]
    end

    subgraph Room3["Room 3: Clinical Biomarkers & Grad-CAM"]
        seg --> asym["Asymmetry Index A (Major/Minor Invariant)"]
        ring --> b_geo["Geometric Boundary Jaggedness B_geo"]
        ring --> b_grad["Perilesional Radial Gradient Fuzziness B_grad"]
        clahe --> color["Color Variegation C ({L,a,b,S,V} Dispersion)"]
        cam["CNN Grad-CAM Heatmap"] --> overlap["Attention Overlap α with Lesion Mask"]
        overlap --> d_ver["Saliency Trust Gate: g(α) = min(1.0, √(α/0.25))\nD_verified = clip(p_cnn · g(α), 0, 1)"]
    end

    subgraph Room4["Room 4: Mamdani FIS Engine"]
        cuts["Calibrated Training Percentiles (N=1,448)\n(JSON-Serialized, Zero Pickle)"]
        memberships["Partition-of-Unity Fuzzy Memberships\n(Low, Medium, High)"]
        rules["5 Expert Clinical Rules (R1–R5)\nMamdani Min-Max Inference"]
        centroid["Monotonic Centroid Blend (0.22 C_raw + 0.78 S_mapped)\nContinuous Risk % [0, 100]"]
    end

    subgraph Room5["Room 5: Evaluation & Visualizer"]
        metrics["Pure NumPy Clinical Metrics & Tied-Score AUC-ROC"]
        ablation["3-Tier Ablation Study (CNN vs Crisp vs DermaFuzzy)"]
        visualizer["Headless 4-Panel 300 DPI Clinical Audit Report"]
    end

    subgraph Room6["Room 6: Metamorphic QA"]
        mr["5 Metamorphic Relations (MR1–MR5)\nRotation, Ruler Immunity, Monotonicity"]
    end

    cfg --> Room2
    cfg --> Room3
    Room2 --> Room3
    Room3 --> Room4
    cuts --> Room4
    Room4 --> Room5
    Room4 --> Room6
```

### Architectural Responsibilities

1. **Room 1: Unified Configuration Engine (`dermafuzzy_core.config`)**:
   - Single source of truth loaded from `derma_config.yaml`.
   - Immutable, slotted, strictly typed `@dataclass(frozen=True, slots=True)` hierarchies with deep `MappingProxyType` dictionary protection.
   - Zero hardcoded magic numbers; exhaustive bounds checking rejecting `bool`, `NaN`, and `Inf`.

2. **Room 2: Deterministic OpenCV Preprocessing (`dermafuzzy_core.preprocessing`)**:
   - Morphological Black-Hat filter with Telea inpainting (`remove_hair`) preserving dermatoscopic structures.
   - Chromatic-preserving lightness contrast enhancement in LAB color space (`apply_lab_clahe`).
   - Otsu adaptive thresholding with centered elliptical fallback (`axes = (0.35W, 0.35H)` when area ratio outside `[0.02, 0.90]`) and morphological perilesional boundary ring dilation ($R_{edge}$).
   - Read-only array protection (`arr.flags.writeable = False`).

3. **Room 3: ABCD Biomarkers & Grad-CAM Attention Gating (`dermafuzzy_core.biomarkers`, `dermafuzzy_core.gradcam`)**:
   - **Asymmetry ($A \in [0.0, 1.0]$)**: Principal inertia axis alignment with orthogonal bi-axial XOR reflection overlap.
   - **Border Fuzziness ($B_{fuzzy} \in [0.0, 1.0]$)**: Convex combination $\beta B_{geo} + (1-\beta) B_{grad}$ coupling isoperimetric contour quotient with radial Sobel gradient transition variance.
   - **Color Variegation ($C \in [0.0, 1.0]$)**: Multi-channel dispersion across 5 normalized channels $\{L, a, b, S, V\}$ strictly inside lesion mask $M > 0$: $C = \text{clip}(1.35 \cdot \text{mean}(\text{std} + 0.5 \cdot (P_{90} - P_{10})), 0, 1)$.
   - **Saliency Gating ($D_{verified}$)**: Concave Square-Root Saliency Trust Gate $g(\alpha) = \min(1.0, \sqrt{\alpha / 0.25})$ and $D_{verified} = \text{clip}(p_{cnn} \cdot g(\alpha), 0, 1)$ using normalized spatial overlap $\alpha = \frac{\sum_{i,j} H_{i,j} M_{i,j}}{\sum_{i,j} H_{i,j} + \epsilon}$ to suppress off-lesion artifacts.

4. **Room 4: Data-Calibrated Mamdani FIS (`dermafuzzy_core.fis_engine`)**:
   - Data-driven quartile calibration ($P_{25}, P_{50}, P_{75}$) strictly on 1:1 balanced training folds ($N = 1,448$ in `artifacts/fis_calibration.json`), persisted strictly via human-readable JSON with degenerate separation guards ($\Delta \ge 1e-4$). Zero `pickle`.
   - Partition-of-unity input membership functions ($\sum \mu_k(x) = 1.0$): `Low [0, 0, P25, P50]`, `Med [P25, P50, P75]`, and `High [P50, P75, 1, 1]`.
   - **5 composite clinical IF-THEN rules (`R1–R5`)** with monotonic centroid blend $R = \text{clip}(0.22 \cdot C_{raw} + 0.78 \cdot S_{mapped}, 0, 100)$ using clinical evidence weights `{A: 0.12, B_fuzzy: 0.12, C: 0.12, D_verified: 0.64}`.

5. **Room 5: Clinical Evaluation & 4-Panel XAI Visualizer (`dermafuzzy_core.evaluation`, `dermafuzzy_core.visualizer`)**:
   - Pure NumPy clinical metrics ($TP, TN, FP, FN$, Sensitivity, Specificity, Precision, Accuracy, F1-Score) and exact tied-score trapezoidal AUC-ROC matching Mann-Whitney U fractional ranks within $1e-6$.
   - Comparative ablation engine implementing the exact **Crisp ABCD Baseline** $p_{\text{crisp}} = 0.25 \cdot \sum I(f \ge P_{50,\text{train}}(f))$ over `{A, B_fuzzy, C, D_verified}` (`evaluate_crisp_abcd_baseline`) alongside `Pure CNN Black-Box` and `Proposed DermaFuzzy-XAI`.
   - Publication-grade (300 DPI) 4-panel visual audit figures rendered via headless Matplotlib (`Figure` + `FigureCanvasAgg`) with lazy loading (< 50ms package import, zero GUI event-loop leaks).

6. **Room 6: Metamorphic QA Gate (`tests/metamorphic/test_metamorphic.py`)**:
   - Formal software verification enforcing 5 clinical Metamorphic Relations:
     - **MR1**: Strict rotation invariance under $0^\circ, 90^\circ, 180^\circ, 270^\circ$ ($|\Delta R| \le 2.0\%$ and zero risk category flip).
     - **MR2**: Immunity to peripheral ruler/gel artifacts (specificity preserved via Rule 5 veto).
     - **MR3**: Monotonic risk increase under increasing biomarker severity ($\Delta \ge 0.0$).
     - **MR4**: Partition completeness across the continuous biomarker hypercube.
     - **MR5**: Deterministic calibration JSON round-trip invariance.

---

## 5-Fold Lesion-Grouped Cross-Validation ($N = 3,339$: 1,113 mel / 2,226 nv; `2,679` Unique Lesions)

Evaluated across all 5 outer splits of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` using **strict lesion-level grouping (zero `lesion_id` overlap)** across `2,679` unique `lesion_id`s and train-only 1:1 balanced FIS calibration ([cv_report.md](artifacts/cv_5fold/cv_report.md)). *(Note: HAM10000 does not provide `patient_id` metadata, so grouping is enforced strictly by `lesion_id`; the `Balanced 1:1 (N = 2,226)` view in `cv_report.md` is a class-balanced subsampling of the same held-out cohort, not an external dataset.)*

### Full Unseen Cohort (`N = 3,339`: 1,113 mel, 2,226 nv) — Mean ± SD Across 5 Folds

| Architecture Tier / Ablation | Accuracy | Sensitivity | Specificity | Precision | F1-Score | ROC-AUC | PR-AUC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tier 1: MobileNetV2 CNN (`p >= 0.50`)** | 82.2 ± 1.5% | 81.2 ± 7.5% | 82.5 ± 4.6% | 70.3 ± 3.1% | 75.1 ± 2.8% | 0.9125 ± 0.0078 | 0.8487 ± 0.0187 |
| **Tier 2: Crisp ABCD Baseline (`p >= 0.50`)** | 69.1 ± 1.0% | 88.0 ± 4.0% | 59.7 ± 3.2% | 52.2 ± 1.9% | 65.5 ± 1.2% | 0.8100 ± 0.0163 | 0.6203 ± 0.0184 |
| **Ablation: Gate-Only (`D_verified >= 0.50`)** | 81.8 ± 2.2% | 73.1 ± 6.7% | 86.0 ± 4.0% | 72.6 ± 4.0% | 72.7 ± 3.8% | 0.8960 ± 0.0143 | 0.8287 ± 0.0269 |
| **Ablation: Fuzzy-Only (5-rule FIS, no gate)** | 81.7 ± 1.8% | 79.8 ± 7.9% | 82.5 ± 5.5% | 70.0 ± 3.6% | 74.3 ± 2.3% | 0.8991 ± 0.0116 | 0.8158 ± 0.0233 |
| **Tier 3: DermaFuzzy-XAI (`R >= 50%`)** | **82.0 ± 1.6%** | **78.3 ± 4.6%** | **83.9 ± 3.2%** | **71.0 ± 2.8%** | **74.3 ± 1.8%** | **0.8937 ± 0.0123** | **0.8106 ± 0.0247** |
| **Tier 3: DermaFuzzy Triage (`R >= 35%`)** | **73.3 ± 2.4%** | **94.3 ± 3.0%** | **62.7 ± 5.1%** | **55.9 ± 2.6%** | **70.2 ± 2.0%** | **0.8937 ± 0.0123** | **0.8106 ± 0.0247** |

### Cross-Validation Statistical Verification, Gate Activity & Clinical Utility (`N = 3,339`)
- **Fold-Mean vs. Pooled OOF AUC Reconciliation**: `DermaFuzzy-XAI` achieves Fold-Mean ROC-AUC `0.8937 ± 0.0123` (`97.9%` of MobileNetV2's `0.9125 ± 0.0078`) vs. Pooled OOF ROC-AUC `0.8931` (MobileNetV2 Pooled OOF `0.9085`; Crisp ABCD Pooled OOF `0.8089`).
- **Fold-Level Paired t-Tests (`df = 4`)**:
  - `DermaFuzzy-XAI` vs. `Crisp ABCD Baseline` (ROC-AUC): $\Delta = +0.0838 \pm 0.0153$, $t(4) = +12.23$, **`p = 0.00026`**
  - `DermaFuzzy-XAI` vs. `Crisp ABCD Baseline` (Specificity): $\Delta = +24.2\% \pm 1.6\%$, $t(4) = +32.88$, **`p = 0.00001`**
  - `DermaFuzzy-XAI` vs. `Raw MobileNetV2 CNN` (ROC-AUC): $\Delta = -0.0187 \pm 0.0063$, $t(4) = -6.61$, **`p = 0.0027`**
  - `DermaFuzzy-XAI` vs. `Gate-Only` (ROC-AUC): $\Delta = -0.0023 \pm 0.0058$, $t(4) = -0.88$, **`p = 0.43`** (n.s.)
- **Gate Activity, Calibration & Decision Curve Net Benefit (DCA)**:
  - **Saliency Gate $\alpha$ (`N = 3,339`)**: mean `0.341`, median `0.313`, IQR `[0.152, 0.512]`; **`40.0%` (`1,337/3,339`)** actively attenuated ($\alpha < 0.25$) and **`60.0%` (`2,002/3,339`)** unattenuated ($g = 1.0$).
  - **Score Calibration Diagnostics (`N = 3,339`)**: Raw CNN `ECE = 0.0619, Brier = 0.1212`; `DermaFuzzy-XAI` (`R / 100`, a non-probabilistic centroid score) `ECE = 0.1545, Brier = 0.1508` (post-hoc Platt or isotonic recalibration is recommended before interpreting R / 100 as a calibrated posterior probability).
  - **Decision Curve Net Benefit**: At threshold $p_t = 0.35$, `DermaFuzzy-XAI` achieves **`+0.1809`** vs. Treat-All `-0.0256` (Raw CNN `+0.2038`); at $p_t = 0.50$, `DermaFuzzy-XAI` achieves **`+0.1533`** vs. Treat-All `-0.3333` (Raw CNN `+0.1554`).
- **Clinical Triage Operating Mode (`R >= 35%`)**: Lowering the triage cutoff achieves **94.3% ± 3.0%** melanoma sensitivity at **62.7% ± 5.1%** benign specificity on `full_unseen` (`78.3%` Acc / `94.3%` Sens / `62.3%` Spec on the balanced 1:1 subsampling `N = 2,226`).
- **One-Command Manuscript Metric Verification**: Run `python scripts/reproduce_paper_tables.py` to reproduce all 5-fold Mean ± SD metrics, 4-way ablations, fold-level paired t-tests, Gate $\alpha$ telemetry, ECE/Brier diagnostics, and DCA Net Benefit directly from `artifacts/cv_5fold/cv_oof_predictions.csv`.

---

## Single-Split Artifact & Ablation Benchmark (`N = 446 × 4 = 1,784` Inferences)

Dataset accounting for Fold 0: `2,147` train + `519` val + `673` raw test (`223` mel, `450` nv; `3,339` total), with the held-out test split 1:1 class-balanced to **`N = 446`** (`223` mel, `223` nv; `227` excess nevi excluded $\rightarrow$ `3,112` active images), calibrated strictly on the 1:1 balanced train split ($N = 1,448$):

| Architecture Tier | Accuracy | Sensitivity | Specificity | Precision | F1-Score | AUC-ROC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tier 1: Pure MobileNetV2 Black-Box** | 78.0% | 73.5% | 82.5% | 80.8% | 77.0% | 0.8908 |
| **Tier 2: Crisp ABCD Fixed Thresholds** | 72.2% | 85.7% | 58.7% | 67.5% | 75.5% | 0.7825 |
| **Tier 3: Proposed DermaFuzzy-XAI** | **77.6%** | **72.6%** | **82.5%** | **80.6%** | **76.4%** | **0.8617** |

### Clinical Takeaways & Diagnostic Telemetry ($N = 446$)
- **+23.8% Specificity Gain** over Crisp ABCD Fixed Thresholds (`82.5%` vs `58.7%`, 95% bootstrap CI `[17.9%, 30.0%]`; overall paired classification McNemar `p = 0.0160`) while retaining **96.7%** of raw black-box CNN AUC-ROC (`0.8617` vs `0.8908`) with full clinical rule explainability.
- **Segmentation & Saliency Telemetry**: **99.8%** valid Otsu retention (`0.2%` elliptical fallback rate), mean Grad-CAM attention overlap $\alpha = 0.413$, and **0.4%** zero-heatmap rate.
- **Standalone Feature AUC-ROC**: `P_CNN = 0.8908`, `D_verified = 0.8609`, `A = 0.6705`, `B_fuzzy = 0.6571`, `B_geo = 0.6261`, `C = 0.5884`, `B_grad = 0.5037`.

---

## Empirical Artifact Resilience & Component Ablation ($N = 446 \times 4$ Conditions)

Stress-tested across 4 controlled peripheral artifact conditions (`clean`, `ruler`, `ink`, `gel`) with 2,000 stratified bootstrap replicates and paired DeLong/McNemar testing (`artifacts/stats/stats_report.md`):

- **Zero Specificity Degradation Under Ruler & Ink Artifacts**: `DermaFuzzy-XAI` (`risk_sqrt`) exhibits **0.0%** benign specificity drop under peripheral `ruler` markings (`82.5%`, `ΔSpec = +0.0%` vs `p_cnn` `-1.8%` to `80.7%`) and **0.0%** benign specificity drop under `ink` markings (`82.5%`, `ΔSpec = +0.0%`).
- **Transparent Limitation Under Gel Halos**: Under translucent `gel` bubble overlays adjacent to the lesion rim, `risk_sqrt` shows a mild **-3.6%** benign specificity drop (`78.9%` vs `82.5%`), comparable to raw `p_cnn` (`-2.7%` to `79.8%`), identifying translucent rim artifacts as a clear avenue for future wet-contact artifact modeling.
- **Off-Lesion Masking Collapse (`p_masked`)**: Neutralizing all off-lesion pixels before CNN inference collapses clean ROC-AUC from `0.8908` down to **0.6849** `[0.6327, 0.7359]` (Sensitivity `54.3%`), demonstrating that standard CNNs rely on perilesional skin contrast and motivating soft Grad-CAM attention gating (`g(α)`) over hard lesion cropping.
- **Concave Sqrt vs. Smooth Hermite Trust Gate**: Concave square-root gating (`risk_sqrt`, `clean` AUC `0.8617`) outperforms Smooth Hermite S-Curve gating (`risk_hermite`, `clean` AUC `0.8447`) by **+0.0170** ROC-AUC (paired DeLong `z = 3.180`, `p = 0.0015`).
- **Perilesional Radial Gradient `B_grad` Contribution**: Including `B_grad` adds **+2.2%** benign specificity on `clean` (`82.5%` for `risk_sqrt` vs `80.3%` for `risk_no_bgrad`, `[+0.4%, +4.5%]`) without sacrificing ROC-AUC (`0.8617` vs `0.8620`).

![ROC & Precision-Recall Curves Across Clinical Tiers](artifacts/q1_figs/fig_roc_pr.png)

![Threshold Operating Curve & Clinical Triage Trade-Off](artifacts/q1_figs/fig_threshold_triage.png)

*(Additional publication figures rendered at 300 DPI: [Saliency Gates & Calibrated Membership Sets](artifacts/q1_figs/fig_gate_and_memberships.png) and [Artifact Resilience Across Conditions](artifacts/q1_figs/fig_artifact_resilience.png).)*

---

## Publication-Grade 4-Panel Visual Explanation

Every diagnostic inference generates an auditable, high-resolution (300 DPI) 4-panel clinical explanation figure:

1. **Panel 1: Lesion Segmentation Mask**: Original preprocessed RGB image overlaid with the emerald green contour of the primary lesion mask, annotated with Asymmetry $A$ and Color Variegation $C$.
2. **Panel 2: Boundary Fuzziness**: Perilesional boundary ring ($R_{edge}$) highlighted in cyan, displaying geometric jaggedness $B_{geo}$, gradient fuzziness $B_{grad}$, and total $B_{fuzzy}$.
3. **Panel 3: Attention Verification**: Blended JET-colormapped Grad-CAM attention heatmap, displaying spatial overlap $\alpha$ and verified confidence $D_{verified} = \text{clip}(p_{cnn} \cdot g(\alpha), 0, 1)$ where $g(\alpha) = \min(1.0, \sqrt{\alpha / 0.25})$.
4. **Panel 4: Mamdani Rule Firings & Clinical Decision**: Horizontal bar chart of rule firings $R_1$–$R_5$ with the dominant rule highlighted, vertical decision line at continuous Centroid Risk %, and a color-coded clinical decision banner (`Low: Green`, `Medium: Amber`, `High: Crimson`).

![4-Panel Clinical XAI Report](artifacts/sample_4panel_xai.png)

*(Note: Trained MobileNetV2 weight binaries `*.keras`, `*.h5`, and `*.weights.h5` are excluded from Git version history via `.gitignore`.)*

---

## Installation & Quickstart

### Prerequisites
- Python 3.12 or 3.14
- Standard scientific stack: `numpy`, `opencv-python-headless`, `scipy`, `scikit-fuzzy`, `matplotlib`, `pyyaml`

```bash
# Clone anonymized peer-review repository
git clone https://anonymous.4open.science/r/dermafuzzy-xai-BED7/ dermafuzzy-xai
cd dermafuzzy-xai

# Install package in editable mode with development tools
pip install -e .
pip install pytest
```

### Run Full Test Suite
```bash
# Execute all 290 unit and metamorphic tests (285 unit + 5 metamorphic MR1–MR5)
pytest -v tests/
```

### Run End-to-End Image Diagnosis
```python
import cv2
from dermafuzzy_core import load_calibration_json, diagnose_image, render_four_panel_report

# 1. Load data-calibrated percentiles (zero pickle)
calibration = load_calibration_json("artifacts/fis_calibration.json")

# 2. Diagnose dermoscopic image (RGB format) with unverified CNN confidence & Grad-CAM heatmap
bgr_image = cv2.imread("sample_lesion.jpg")
image_rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
p_cnn = 0.88
gradcam_heatmap = ... # 2D float32 array in [0.0, 1.0]

prep_res, bio_res, fis_pred = diagnose_image(image_rgb, p_cnn, gradcam_heatmap, calibration)

print(f"Risk Score: {fis_pred.risk_score:.1f}%")
print(f"Clinical Category: {fis_pred.risk_category}")
print(f"Dominant Rule: {fis_pred.dominant_rule_text}")

# 3. Export publication-grade 300 DPI 4-panel report
report_rgb = render_four_panel_report(
    prep_res, bio_res, fis_pred, gradcam_heatmap,
    output_path="artifacts/sample_4panel_xai.png", dpi=300
)
```

---

## Public API Reference (`packages/dermafuzzy_core`)

All core mathematical, segmentation, fuzzy inference, evaluation, and visualization symbols are directly exported from `dermafuzzy_core`:

| Architectural Room | Exported Public Symbols | Purpose & Contracts |
|---|---|---|
| **Package Meta** | `__version__` | Core library semver string (`0.1.0`). |
| **Room 1: Config** | `DermaConfig`, `DatasetConfig`, `PreprocessingConfig`, `BiomarkersConfig`, `MamdaniFISConfig`, `load_config`, `validate_config` | Slotted immutable domain dataclasses with `MappingProxyType` deep immutability and YAML loader. |
| **Room 2: Preprocessing** | `PreprocessingResult`, `preprocess_image`, `remove_hair`, `apply_lab_clahe`, `extract_lesion_mask_and_ring` | OpenCV DullRazor inpainting, CIE-LAB L CLAHE, and boundary ring extraction (`arr.flags.writeable = False`). |
| **Room 3: ABCD Biomarkers & Grad-CAM** | `BiomarkerResult`, `compute_asymmetry`, `compute_border_fuzziness`, `compute_color_variation`, `extract_abcd_biomarkers`, `compute_attention_overlap`, `compute_verified_confidence` | Normalized clinical biomarkers in $[0.0, 1.0]$ and saliency-verified deep confidence gating ($D_{verified} = \text{clip}(p_{cnn} \cdot g(\alpha), 0, 1)$). |
| **Room 4: Mamdani FIS Engine** | `FISCalibration`, `FuzzyMembershipSet`, `ClinicalRule`, `FISPrediction`, `CLINICAL_RULES`, `calibrate_fis_percentiles`, `save_calibration_json`, `load_calibration_json`, `compute_memberships`, `evaluate_mamdani_fis`, `diagnose_image` | Data-driven quartile calibration (JSON-persisted), Partition-of-Unity membership evaluation, 5-rule inference, and end-to-end diagnosis. |
| **Room 5: Evaluation & Visualizer** | `ClinicalMetrics`, `AblationReport`, `compute_clinical_metrics`, `evaluate_crisp_abcd_baseline`, `run_ablation_study`, `FourPanelReportConfig`, `render_four_panel_report` | Pure NumPy biostatistical metrics, tied-score trapezoidal AUC-ROC, 3-tier comparative ablation study, and 300 DPI headless visualizer. |

---

## Standalone Colab HAM10000 Training, Q1 Experiments & Visualization CLIs

All heavy ML training, perturbation experiments, cross-validation, biostatistics, and publication figure generation live cleanly inside `services/colab_trainer/` (keeping `packages/dermafuzzy_core/` free of TensorFlow/PyTorch imports):

```bash
# 1. Single-split HAM10000 training & 3-tier ablation (supports fast offline --dry-run-synthetic)
python services/colab_trainer/train_ham10000.py \
  --data-dir data/HAM10000_images \
  --metadata-csv data/HAM10000_metadata.csv \
  --output-dir artifacts \
  --epochs 15 \
  --batch-size 32

# 2. Mask-aware peripheral artifact perturbation study (clean / ruler / ink / gel; supports --selftest)
python services/colab_trainer/artifact_perturbation_study.py \
  --data-dir data/HAM10000_images \
  --metadata-csv data/HAM10000_metadata.csv \
  --model-path artifacts/mobilenetv2_ham10000.keras \
  --calibration artifacts/fis_calibration.json \
  --out-dir artifacts/artifact_study \
  --batch-size 32

# 3. Pure NumPy/SciPy biostatistics (DeLong, exact McNemar, stratified bootstrap CIs, Bayes PPV/NPV)
python services/colab_trainer/stats_analysis.py \
  --cases-csv artifacts/artifact_study/artifact_study_cases.csv \
  --out-dir artifacts/stats \
  --n-boot 2000 \
  --seed 42 \
  --threshold 0.50

# 4. Leak-free 5-fold lesion-grouped cross-validation (supports --resume and offline --selftest)
python services/colab_trainer/run_5fold_cv.py \
  --data-dir data/HAM10000_images \
  --metadata-csv data/HAM10000_metadata.csv \
  --output-dir artifacts/cv_5fold \
  --epochs 20 \
  --batch-size 32 \
  --resume

# 5. Headless 300 DPI Q1 publication figures generator (supports offline --selftest)
python services/colab_trainer/plot_q1_figures.py \
  --cases artifacts/artifact_study/artifact_study_cases.csv \
  --stats artifacts/stats/stats_summary.json \
  --calibration artifacts/fis_calibration.json \
  --cv-summary artifacts/cv_5fold/cv_summary.json \
  --out-dir artifacts/q1_figs
```

### `train_ham10000.py` CLI Arguments Reference

| CLI Flag | Type | Default | Description |
|---|:---:|:---:|---|
| `--dry-run-synthetic` | flag | `False` | Execute deterministic 5-stage dry-run locally using synthetic phantoms (zero external dataset downloads or GPU required). |
| `--data-dir` | `str` | `"data/HAM10000_images"` | Filesystem directory containing HAM10000 raw dermatoscopic `.jpg` images. |
| `--metadata-csv` | `str` | `"data/HAM10000_metadata.csv"` | Filesystem path to HAM10000 ground truth metadata CSV. |
| `--output-dir` | `str` | `"artifacts"` | Filesystem path where calibration JSON, ablation reports, and sample figures are exported. |
| `--epochs` | `int` | `10` | Fine-tuning epoch budget for MobileNetV2 (runs after a fixed 5-epoch warmup; effective fine-tuning ceiling is max(epochs, 20) with EarlyStopping). |
| `--batch-size` | `int` | `32` | Training mini-batch size. |

---

## Engineering Constitution & Guarantees

DermaFuzzy-XAI adheres strictly to four core engineering principles:

1. **Principle I: Pure Core & Zero ML Skew**:
   - `packages/dermafuzzy_core/` contains strictly zero top-level imports of heavy ML frameworks (`tensorflow`, `keras`, `torch`).
   - Fast, thread-safe library startup (< 50ms) suitable for clinical edge workstations.
2. **Principle II: Strict Mathematical Bounds**:
   - All biomarkers and probabilities normalized to $[0.0, 1.0]$.
   - Zero-division guards and $\epsilon = 1e-6$ stabilizers on all denominators.
   - All returned image arrays are write-protected (`arr.flags.writeable = False`).
3. **Principle III: Zero Leakage & No-Pickle**:
   - Calibrations and metrics are serialized strictly as human-readable JSON, Markdown, and CSV. Zero `.pkl` or `.pickle` files exist in this repository.
4. **Principle IV: Config-Driven & Test-First**:
   - Zero hardcoded magic numbers; all hyperparameters governed by `derma_config.yaml`.
   - Comprehensive test suite covering 290 unit and metamorphic tests (285 unit + 5 metamorphic) with 100% pass rate.
