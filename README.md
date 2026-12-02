# Synthetic Longitudinal Clinical Data Generation for ALS (`Synthcity`)

> **Bachelor's Thesis in Biomedical Engineering** — Department of Information Engineering (DEI), University of Padua (July 2026)  
> **Author:** Alessandro Zambon | **Supervisor:** Dr. Erica Tavazzi  
> **Full Documents:** [`BSc_Thesis_Synthetic_Clinical_Data_ALS_IT.pdf`](./docs/BSc_Thesis_Synthetic_Clinical_Data_ALS_IT.pdf) · [`Thesis_Defense_Slides_IT.pdf`](./docs/Thesis_Defense_Slides_IT.pdf)

---

## Overview

Training clinical machine learning models requires longitudinal patient cohorts, yet strict privacy rules (GDPR, HIPAA) and small populations in rare diseases like Amyotrophic Lateral Sclerosis (ALS) make data sharing difficult. Standard anonymization methods such as *k*-anonymity reduce predictive utility and still leave longitudinal trajectories exposed to linkage and membership-inference attacks.

This thesis evaluates an end-to-end synthetic data pipeline built with the **Synthcity** framework on a real ALS clinical registry (**H2020 BRAINTEASER**, 2,224 patients, 18,190 visits). Across **88 `TimeGAN`** and **11 `FourierFlows` (`FFlows`)** configurations benchmarked on statistical fidelity, downstream survival prediction, and re-identification risk, the experiments show that default generative models struggle on sparse, irregular, right-censored clinical records unless paired with careful pre-processing and domain-aware post-processing.

---

## Clinical Dataset & Modeling Challenges

The dataset comes from the **H2020 BRAINTEASER** ALS clinical registry *(raw patient records are excluded from this repository for data-governance reasons)*.

| Characteristic | Observed Registry Statistics | Modeling Challenge |
|---|---|---|
| **Cohort Size** | 2,224 patients, 18,190 longitudinal visits | Long-tail sequence lengths (2 to 50 visits; mean 8.2 visits/patient) |
| **Irregular Sampling** | Mean inter-visit gap 105.9 days (high variance) | Breaks fixed-step discrete RNN assumptions |
| **Right Censoring** | 85.9% events (`event = 1`), 14.1% censored (`event = 0`); mean survival 1,329.5 days (up to >8,000 days) | Standard MSE losses do not capture partial time-to-event observations |
| **Missingness** | 9.14% overall missing entries + informative missingness | Requires sequential mixed-type imputation prior to tensor creation |
| **Static Covariates** | Age at onset, premorbid/diagnosis BMI, FVC, sex, onset phenotype, rare mutations (`C9orf72`, `SOD1`, `TARDBP`, `FUS`) | Mixed continuous, binary, and one-hot categorical features |
| **Longitudinal Targets** | Binary MiToS functional domains (movement, swallowing, communication, breathing), NIV, PEG | Degenerative impairment cannot spontaneously reverse |

<p align="center">
  <img src="./figures/als_visit_distribution.png" width="32%" alt="ALS Longitudinal Visit Distribution"/>
  <img src="./figures/als_temporal_irregularity.png" width="32%" alt="ALS Temporal Sampling Irregularity"/>
  <img src="./figures/als_kaplan_meier_survival.png" width="32%" alt="ALS Kaplan-Meier Survival Curve"/>
</p>

---

## Processing & Evaluation Pipeline

Rather than relying on Synthcity's default internal scaling, a manual multi-stage pipeline was set up to isolate the effect of each step:

```mermaid
flowchart LR
    A["Raw Clinical Registry<br/>(2,224 patients, 18,190 visits)"] --> B["1. Pre-Processing<br/>- Feature selection & One-Hot<br/>- Sequential HyperImpute (9.14% NaNs)<br/>- 3 Cohort Splits (Truncated/No-Outlier/Exclusive)<br/>- Temporal Scaling (Common/Indep/Relative)<br/>- Gaussian Dequantization (var 0.02-0.05)"]
    B --> C["2. Deep Generative Modeling<br/>(Synthcity)<br/>- TimeGAN (84 GRU + 4 Transformer runs)<br/>- FourierFlows / FFlows (11 Normalizing Flow runs)<br/>- Survival vs Standard TimeSeries DataLoader"]
    C --> D["3. Biomedical Post-Processing<br/>- Inverse Temporal Scaling & Rounding<br/>- Chronological Ordering (TSO_days)<br/>- Temporal Paradox Truncation (TSO <= Survival)<br/>- Percentile-Anchored Dynamic Thresholding<br/>- Cumulative-Max Monotonicity (MiToS/NIV/PEG)"]
    D --> E["4. 3-Axis Validation<br/>- Fidelity: PRDC Recall + Wasserstein<br/>- Utility: TSTR XGBoost C-Index<br/>- Privacy: Identifiability Score"]
```

### Implementation Notes
1. **GRU over Transformer in TimeGAN:** Self-attention on sparse, irregular visit matrices produced gradient explosions (`NaN` failures across 4 Transformer runs), whereas gated sequential updates (`GRU`) trained reliably.
2. **Continuous Relaxation (Dequantization):** Adding controlled Gaussian noise ($\sigma^2 \in [0.02, 0.05]$) to discrete binary trajectories stopped the discriminator from trivially separating exact integers from continuous generator outputs, reducing vanishing gradients and early mode collapse.
3. **Asymmetric Adversarial Tuning & Penalty Relaxation:** Default Synthcity penalties (`moments_penalty = 100`, `embedding_penalty = 10`) pushed generated patients toward single-visit collapse. Relaxing penalties and pairing a deeper generator (2 layers, 64 units) with a smaller discriminator (1–2 layers, 32 units) restored multi-visit generation.
4. **Biomedical Post-Processing:**
   - **Temporal Paradox Truncation:** Drops synthetic visits generated past survival/censoring time (`TSO_days > time_survival`).
   - **Empirical-Percentile Dynamic Thresholding:** Replaces fixed `0.5` thresholding—which failed on 97.6% of raw outputs due to mode collapse (90.8%) or probability scale shift (6.8%)—by matching binarization cutoffs to the real cohort prevalence percentile.
   - **Cumulative-Max Monotonicity:** Enforces irreversible progression across longitudinal MiToS, NIV, and PEG trajectories.

---

## Quantitative Benchmark Results

### `TimeGAN` vs. `FourierFlows` Comparison

| Evaluation Axis | Metric | Best `FFlows` | `FFlows` Mean (11 runs) | Best `TimeGAN` | `TimeGAN` Mean (88 runs) | Main Observation |
|---|---|---|---|---|---|---|
| **Statistical Fidelity (Spatial)** | **PRDC Recall** ($\uparrow$) | **0.8220** (`F_73`) | **0.7619** | 0.8239* (`T_68`, `T_71`) | 0.2192 | `FFlows` avoids mode collapse consistently; top `TimeGAN` PRDC runs collapsed temporally to ~1 visit/patient |
| **Downstream Survival Utility** | **TSTR XGBoost C-Index** ($\uparrow$) | 0.7486 (`F_72`) | **0.6360** | **0.8277** (`T_4`), **0.8077** (`T_31`) | 0.5345 | Tuned `TimeGAN` (`GRU`) models temporal progression best, though unstable runs pull the mean near 0.50 |
| **Privacy Preservation** | **Identifiability Score** ($\downarrow$) | 0.0875 (`F_73`) | 0.0664 | **0.0165** (`T_31`, valid) | 0.0144 | Well-tuned `TimeGAN` (`T_31`) achieves lower re-identification risk than `FFlows` while preserving utility |

### Key Observations
1. **Trade-off Between Stability and Temporal Modeling:** Explicit-likelihood Normalizing Flows (`FFlows`) offer stable training, broad spatial coverage, and faster CPU convergence (<50% of GAN runtime). Properly regularized `GRU`-based `TimeGAN` runs better preserve inter-visit timing (`Wasserstein` delta consistency), prognostic survival utility, and privacy.
2. **Privacy vs. Collapse:** Near-zero Identifiability Scores (`0.0003` in collapsed GANs) simply reflect constant-zero outputs that carry no clinical utility; privacy scores are only meaningful for runs that pass fidelity and utility checks.
3. **Seed Sensitivity:** Running the same `TimeGAN` hyperparameters across three seeds (`T_101`, `T_102`, `T_103`) produced a ~3x swing in PRDC Recall (`0.0516` to `0.1474`), confirming the need for post-processing and seed-level validation.

---

## Repository Structure

```text
als-synthetic-clinical-data/
├── README.md
├── LICENSE
├── .gitignore
├── docs/
│   ├── BSc_Thesis_Synthetic_Clinical_Data_ALS_IT.pdf   # Full thesis manuscript (Italian)
│   └── Thesis_Defense_Slides_IT.pdf                    # Defense slides (Italian)
├── data/
│   └── experiment_logs/
│       ├── timegan_hyperparameter_runs.csv             # 99 logged hyperparameter & stability runs
│       └── fflows_vs_timegan_metrics.csv               # Recorded PRDC & privacy comparison metrics
└── figures/
    ├── als_visit_distribution.png                      # Visit count histogram (BRAINTEASER cohort)
    ├── als_temporal_irregularity.png                   # Irregular follow-up scatter across 100 patients
    └── als_kaplan_meier_survival.png                   # Cohort Kaplan-Meier survival curve
```

---

## Citation

> Zambon, A. (2026). *Metodologie di generazione di dati clinici tabulari e longitudinali sintetici: analisi ed applicazione del framework Synthcity* [Synthetic Tabular and Longitudinal Clinical Data Generation Methodologies: Analysis and Application of the Synthcity Framework]. B.Sc. Thesis, Department of Information Engineering (DEI), University of Padua. Supervisor: Dr. Erica Tavazzi.
