# 09. Tier 1 Statistical Analysis Report: Cross-Dataset Generalization of the Region-Prior Gate (RP-Gate, C13)

*English translation of the original Korean document; numbers and section numbering are unchanged.*

- Prepared: 2026-10-23 07:50 KST (statistical-analyst) · computational study (model training and benchmarking); no human participants
- Basis: `06_design_amendment.md` (hypotheses §4.3, primary comparisons §4.4, analysis plan §6.2), `07_protocol_amendment.md` (condition table §3, decisions §7·§8, change log §6), `08_gate_fault_report.md` (fault and fix §3–§6, AS8′ §10, HF discriminability §10.1), `05_r0_report.md` (R0; definitions of A_val and mean19)
- Sources of numbers: `results/summary/{per_run, condition_means, lomo, region_deltas, cam_concentration, budget_runs}.csv`, `stats_primary.csv`, `stats_secondary.csv`, `stats_lomo_{DF,F2F,FaceSwap,NT}.csv`, `results/metrics.csv` (AP, EER). The region knockout `ko:all` includes all three seeds of C13 (result of re-running `collect_results.py` after `[ko-all] done 07:43:44` in `logs/eval_regions.log`)
- Newly computed in this report: (1) hierarchical bootstrap of the mean gain over the four LOMO runs (for the H2a′ decision; scratch script, no repository files changed; §4.2), (2) Figure 1 (`scripts/fig_tier1.py` → `results/figures/fig1_cross_dataset.{png,pdf}`, `fig1_data.csv`). All other statistics were transferred from existing CSV files
- Note for paper-writer: this document is the **only results source** for the 2-page domestic conference paper. Table 1 candidate = §3.1, Table 2 candidate = §4.1, Figure 1 = §6, results sentences = §8

**One-line summary**: Relative to the RGB baseline (C01), RP-Gate (C13) raised cross-dataset (Celeb-DF v2) frame AUC by **+0.037 (0.704 → 0.741), 95% CI [+0.009, +0.067], bootstrap p = 0.007, Holm-adjusted p = 0.028**, and in-distribution (FF++) performance was unchanged (non-inferior). However, **we could not detect any difference among ways of partitioning the face (five regions vs. a one-channel band, a one-channel face, or a uniform prior)**. In the mechanism analysis, switching off the entire high-frequency (HF) path at test time reduced AUC by only 0.005. A variant whose gate is effectively closed (C13IB) performed the same. The data are therefore more consistent with the gain arising because the full two-stream plus auxiliary-loss configuration changed the RGB representation, rather than from "HF evidence selected by the region prior."

---

## 0. Glossary of Terms and Condition Codes

### 0.1 Metrics, evaluation sets and analysis terms

| Abbreviation / term | Full form | Plain explanation |
|---|---|---|
| AUC | Area Under the ROC Curve | Score for how well real and fake are separated. 0.5 is a coin flip; 1 is perfect |
| frame AUC / video AUC | Frame-level / video-level AUC | Scored per frame / scored per video by averaging the frame scores of a video |
| AP, EER | Average Precision, Equal Error Rate | Area under the precision-recall curve / error rate at the point where false-positive and false-negative rates are equal (lower is better) |
| A_val (primary metric) | validation-selected AUC | Test AUC of the checkpoint, among the 19 saved during training, with the **highest FF++ validation score**. Selected without looking at the test set, so it is an honest value (validation selection) |
| mean19 (secondary metric) | 19-point mean AUC | Mean of the test AUCs at each of the 19 saved checkpoints. A trajectory summary that reduces the luck of which checkpoint is chosen |
| FF++ (FFc23-test) | FaceForensics++ c23 test | Test set from the same source as training (real + 4 manipulations). "In-distribution" performance |
| DF·F2F·FaceSwap·NT | Deepfakes, Face2Face, FaceSwap, NeuralTextures | The four FF++ manipulations used for training. DF and FaceSwap are face swaps; F2F and NT are facial reenactment |
| FSh (FSh-test) | FaceShifter | The fifth FF++ manipulation. **Not used in training**, so it serves as an "unseen manipulation" evaluation |
| CDF-v2 (CDFv2-test) | Celeb-DF v2 | Deepfake dataset from a different source. **Cross-dataset** evaluation (primary evaluation set) |
| LOMO | Leave-One-Manipulation-Out | Experiment in which one manipulation is removed from training and used for evaluation |
| Δ (delta) | Difference | AUC difference A − B of the compared conditions. Positive means A is higher. 0.01 = 1 pt |
| CI | Confidence Interval | 95% confidence interval. If it excludes 0, we treat the difference as present |
| p (bootstrap p) | bootstrap p-value | Fraction of the 2,000 resamples in which the sign of Δ flips, × 2 (two-sided). The minimum is 1/2000 = 0.0005, so 0.0005 is read as "p < 0.001" |
| Holm | Holm-Bonferroni adjustment | Adjustment that guards against chance significance when the four primary comparisons (P1–P4′) are tested together |
| Hierarchical bootstrap | hierarchical bootstrap | Builds the distribution of Δ by resampling seeds (training repetitions) and, within them, test videos. Pairs by identical video and identical seed number |
| SD | Standard Deviation | Standard deviation across the 3 seeds |
| HF | High-Frequency | Fine texture and noise components of an image. Known as the place where deepfake synthesis traces tend to remain |
| RGB stream / HF stream | – | EfficientNet-B4 on the ordinary color image / small convolutional branch on the output of high-pass (SRM) filters |
| prior (region prior) | Prior map | A "where to look on the face" map fixed without learning. Here, five regions drawn on a mean face (boundary band, eyes, nose, mouth, skin) |
| Gate G_k | gate | Multiplicative mask that passes only the HF features of region k. In C13, G_k = P̃_k (the region map itself) |
| MIL loss | Multiple-instance learning loss | Auxiliary loss of the form "if the face is fake, at least one region must carry fake evidence" |
| Region knockout (ko) | – | At test time, set the gate of region k to 0 and measure the AUC drop. The larger the drop, the more the model relies on that region's HF information |
| ko:all | Full HF knockout | ΔAUC when all region gates are switched off, removing the entire HF path |
| Prior swap B-R / B-U | – | ΔAUC when, at test time, the prior is replaced by that of another video (B-R) / by a map with the same value at every location (B-U) |
| Region occlusion (blur) | – | ΔAUC when region k is blurred out in the RGB input. Measures how much the model relies on the **image content** of that region |
| CAM concentration ratio | Grad-CAM concentration | Fraction of the decision heat map (Grad-CAM) falling in region k ÷ area fraction of region k. 1 means no preference |
| GPU-h | GPU-hour | One GPU used for one hour |
| pt | percentage point | AUC 0.01 = 1 pt |

### 0.2 Condition codes (all EfficientNet-B4, trained on FF++ c23, 3 seeds)

| Code | Plain explanation | HF stream | Region prior | Role in comparisons |
|---|---|---|---|---|
| C01 | **RGB baseline**: EfficientNet-B4 alone (RGB only). Reuses the R0 baseline reproduction runs | No | No | Reference for all comparisons |
| C02 | Plain fusion: baseline + HF stream (no gate, no auxiliary loss) | Yes | No | Effect of adding only the HF branch |
| C05 | Organ attention, ADDNet-style: face, eye, nose and mouth maps multiplied into RGB features (reproduction of prior method) | No | Per-frame organ maps | Closest prior method |
| **C13** | **RP-Gate**: 5-region prior gate + per-region HF projection + region MIL loss (on both RGB and HF) | Yes | 5 regions (mean-face template) | Detector under study |
| C13L | Per-frame landmarks: as C13, but regions adjusted per frame with landmarks | Yes | 5 regions (per frame) | Value of per-frame adjustment |
| C13IB | Confidence gate: as C13, but the gate is multiplied by "pass only where unconfident" ((1−c)·P̃_k) (the gate of the original design 06) | Yes | 5 regions | Role of the confidence gate (the form found closed in 08) |
| C14 | Boundary-only: one channel, boundary band only | Yes | One band map | P2: effect of adding eyes, nose and mouth |
| C16 | Whole-face mask: one channel for the whole face | Yes | One face map | P3: effect of splitting into regions |
| C23 | Uniform map: uniform prior (no location information, same value everywhere) | Yes | Uniform | P4′: is the region layout needed? |
| C17 | Without region MIL: C13 with only the region MIL loss removed | Yes | 5 regions | Contribution of the region loss |
| C19 | Mask-label supervision: C13 + region labels supervised by manipulation masks | Yes | 5 regions | Additional gain from mask supervision |
| C13IBlate | First faulty run (old C13, 1 seed). **Excluded from tables and tests**; kept for the record | – | – | Evidence of the 08 fault |

---

## 1. Experimental Overview

| Item | Details |
|---|---|
| Task | Frame-level detection of face-manipulation deepfakes (binary classification) |
| Backbone and recipe | EfficientNet-B4 (ImageNet pretrained), DeepfakeBench (DFB) recipe: 256² aligned face crops, Adam lr 2×10⁻⁴, batch 32, 10 epochs, 19 evaluation checkpoints |
| Training data | FF++ c23 training split (real + DF·F2F·FaceSwap·NT), 3,600 videos (720 originals + 4 manipulations × 720; the 1,440 in the training log is the number of unique video_ids shared by the manipulated videos), 115,086 frames (32 frames sampled per video) |
| Evaluation sets | FF++ c23 test (700 videos), FSh test (140 real + 140 FSh videos, unseen manipulation), CDF-v2 test (518 videos, cross-dataset) |
| Primary metric | **CDF-v2 frame AUC (A_val)**, 3 seeds. Primary comparisons P1–P4′ are Holm-adjusted on this metric |
| Secondary metrics | FSh and FF++ AUC, video AUC, mean19, AP and EER (§3.2) |
| Statistics | Hierarchical bootstrap (seed → video, paired by seed and video, 2,000 resamples), percentile 95% CI, two-sided bootstrap p (`scripts/stats_tier1.py`) |
| Number of runs | S1′ 10 conditions × 3 seeds = 30 runs + LOMO {C01, C13} × 4 manipulations × 3 seeds = 24 runs = **54 new training runs** (the 3 C01 runs reuse R0) |
| Budget | 54 new runs: **58.0 GPU-h** (S1′ 38.1 + LOMO 19.9), 0.42–1.71 GPU-h per run. Total collected 63.0 GPU-h including reused C01 3.9 h and the faulty run C13IBlate 1.1 h. 0 OOM; 1 resume (C16 s1, resumed from the last checkpoint after host memory exhaustion) |
| Hardware | About 5 GiB reserved on a shared RTX 5090 (250–430 img/s due to contention with other users) |

**Summary of revisions (condition definitions, hypotheses and decision rules were not changed)**

1. **08 mechanism fix (2026-10-18, user decision, before seeing results)**: In the first C13 run, we found that the (1−c) gate closed (mean G 0.002) and that Adam's L2 decay drove the HF weights to 0, switching off the HF path. We therefore fixed three things: (i) changed the gate to G_k = P̃_k, (ii) made the fusion tail see only the HF term (hf_only), (iii) set weight decay of the auxiliary modules to 0. The faulty run is preserved as C13IBlate, and the original gate is kept as the ablation C13IB (3 seeds). This is a configuration fix to switch the mechanism on, and it is recorded as a post hoc change (07 §6·§8).
2. **C19 device error fix (2026-10-21)**: The mask-label tensor stayed on the CPU, so C19 stopped at the first iteration. Only the code moving the tensor to the GPU was changed (commit 84d73c9); the loss and condition definitions were not changed.
3. **AS8′ fault check**: In all three seeds of the fixed C13, the mechanism is alive, with mean gate G 0.074, φ_k weights 0.070–0.071 and tail weights 0.034–0.035 (`per_run.csv`). In contrast, C13IB has G 0.001–0.003; its gate is almost closed.

---

## 2. Decision Table for Pre-Registered Hypotheses

### 2.1 Decision summary (metric = frame AUC A_val, Δ = A − B, CI = hierarchical bootstrap 95%)

| Hypothesis (06 §4.3) | Plain content | Comparison | Evaluation set | Δ [95% CI] | p (Holm) | Decision |
|---|---|---|---|---|---|---|
| **H2b′** (cross-dataset improvement) | The detector under study outperforms the baseline on another dataset (CI lower bound > 0) | **P1** C13 − C01 | CDF-v2 | **+0.037 [+0.009, +0.067]** | 0.007 (**0.028**) | **Supported** |
| H1′ (in-distribution non-inferiority) | Does not fall more than 0.5 pt below the baseline on FF++ | P1 C13 − C01 | FF++ | +0.001 [−0.004, +0.005] | 0.549 | **Supported** (CI lower bound −0.4 pt > −0.5 pt) |
| H2a′ (cross-manipulation improvement), FSh part | Gain > 0 on the unseen manipulation FSh | P1 C13 − C01 | FSh | +0.043 [+0.008, +0.081] | 0.012 (not adjusted) | Supported |
| H2a′, LOMO mean | Mean gain over the four leave-one-out experiments > 0 | L-mean C13 − C01 | Held-out manipulation | +0.015 [−0.007, +0.038] | 0.191 | **No difference detected** |
| H2a′, NT prediction | +2 pt or more when NT is held out | L-NT | FF++:NT | +0.001 [−0.035, +0.039] | 0.938 | **Rejected** (point estimate 0.1 pt) |
| P2 (core question of the study) | Eye, nose and mouth regions contribute beyond the boundary band | C13 − C14 | CDF-v2 | +0.011 [−0.022, +0.058] | 0.575 (0.898) | **No difference detected** |
| P3 | Splitting into regions beats a one-channel face | C13 − C16 | CDF-v2 | −0.018 [−0.044, +0.009] | 0.201 (0.603) | **No difference detected** (point estimate in the opposite direction) |
| P4′ | The region layout beats a uniform prior | C13 − C23 | CDF-v2 | −0.012 [−0.045, +0.017] | 0.449 (0.898) | **No difference detected** (point estimate in the opposite direction) |
| H4a′ (CAM) | CAM concentration ratio on each manipulation's main region is C13 > C01 | Descriptive statistics | FF++ per manipulation | C13 higher in only 3 of 8 cells, difference ≤ 0.1 (§5.4) | Not tested | **Not supported** |
| H4b′ (regional causality) | Switching off the main-region gate lowers AUC substantially; swapping in another video's prior lowers it | C13 region knockout and swap | FF++, CDF-v2 | Knockout ΔAUC FF++ ≤ 0.0001, CDF-v2 ≥ −0.004. B-R swap +0.0001 | – | **Rejected** (region dependence at measurement-noise level) |
| H4c′ (dose-response) | Rank correlation between region-knockout ΔAUC and pilot residual ratio > 0 | – | FF++ manipulation × region | Knockout ΔAUC \|Δ\| ≤ 0.0002 in every cell | – | **Not testable** (no signal) |
| H2c′, H3a′–H3c′ | DF40 family; robustness to compression, post-processing and cropping | – | – | Outside Tier 1 scope | – | Not run |

**Mapping to the task's notation**: "H1 (the HF region gate improves cross-dataset generalization over the RGB baseline)" in the task instructions is **H2b′ = primary comparison P1** in 06. H1′ in 06 is FF++ non-inferiority. "The H2 family (specific effect of the region configuration)" corresponds to **P2–P4′**.

**Interpretation of the decisions**
- **Only P1 remains significant after Holm adjustment.** RP-Gate (C13) is 3.7 pt higher than the baseline on the cross-dataset set and loses no in-distribution performance. The result points the same way in video AUC (+0.044 [+0.009, +0.082], p 0.014), FSh frame (+0.043, p 0.012) and mean19 (CDF-v2 0.751 vs. 0.731, FSh 0.663 vs. 0.627).
- **None of the region-configuration comparisons P2–P4′ is significant.** With the pre-registered power (06 §4.4: seed SD 1.6 pt, MDE about 3 pt), differences of 1–2 pt cannot be resolved. However, for P3 and P4′ the point estimates of the comparators (one-channel face C16 0.759, uniform C23 0.754) are actually higher than C13 (0.741). Hence the claim "splitting into five regions is beneficial" **cannot be made with these data**. The CI upper bounds show that any hidden gain of C13 is at most +0.9 pt for P3 and +1.7 pt for P4′.
- 06 §4.4 specifies: "If the CI straddles 0, extend only the two conditions to 5 seeds (Tier 2)." Whether to apply this rule is a decision for the orchestrator and the user. Given the mechanism results in §5 (region-knockout effects ≤ 0.4 pt), adding seeds is unlikely to produce a meaningful difference in P2–P4′.

### 2.2 All primary comparisons (`stats_primary.csv`, 3 vs. 3 seeds, paired)

| Comparison | Plain question | Evaluation set | Level | Mean A | Mean B | Δ | 95% CI | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| P1 C13−C01 | Does RP-Gate beat the baseline? | CDF-v2 | frame | 0.741 | 0.704 | **+0.037** | [+0.009, +0.067] | 0.007 | **0.028** |
| | | CDF-v2 | video | 0.792 | 0.748 | +0.044 | [+0.009, +0.082] | 0.014 | |
| | | FSh | frame | 0.651 | 0.609 | +0.043 | [+0.008, +0.081] | 0.012 | |
| | | FSh | video | 0.653 | 0.614 | +0.039 | [−0.019, +0.098] | 0.195 | |
| | | FF++ | frame | 0.983 | 0.982 | +0.001 | [−0.004, +0.005] | 0.549 | |
| P2 C13−C14 | Does adding eyes, nose and mouth beat the band? | CDF-v2 | frame | 0.741 | 0.730 | +0.011 | [−0.022, +0.058] | 0.575 | 0.898 |
| | | FSh | frame | 0.651 | 0.657 | −0.005 | [−0.035, +0.023] | 0.704 | |
| P3 C13−C16 | Does region splitting beat a one-channel face? | CDF-v2 | frame | 0.741 | 0.759 | −0.018 | [−0.044, +0.009] | 0.201 | 0.603 |
| | | FSh | frame | 0.651 | 0.666 | −0.015 | [−0.043, +0.012] | 0.277 | |
| P4′ C13−C23 | Does the region layout beat uniform? | CDF-v2 | frame | 0.741 | 0.754 | −0.012 | [−0.045, +0.017] | 0.449 | 0.898 |
| | | FSh | frame | 0.651 | 0.675 | −0.024 | [−0.060, +0.001] | 0.067 | |
| | | FSh | video | 0.653 | 0.696 | −0.042 | [−0.095, −0.003] | 0.033 | |

For P4′ FSh video, the uniform prior (C23) was in fact 4.2 pt higher (p 0.033). It is not the primary metric and is one of many unadjusted secondary comparisons, so we record it only as an exploratory observation. Nevertheless, we report honestly that it points in the **opposite direction** to "the region layout is beneficial."

### 2.3 Secondary comparisons (`stats_secondary.csv`, reported without adjustment; the Holm column for CDF-v2 frame is for reference only)

| Comparison | Plain question | CDF-v2 frame Δ [CI], p | FSh frame Δ, p | FF++ frame Δ, p | Decision |
|---|---|---|---|---|---|
| S1 C13−C13L | Template regions vs. per-frame landmarks | +0.010 [−0.012, +0.030], 0.421 | −0.007, 0.482 | +0.001, 0.336 | No difference detected |
| S2 C13−C02 | Region gate + auxiliary loss vs. ungated HF | +0.018 [−0.033, +0.067], 0.482 | +0.031, 0.074 | +0.004, 0.079 | No difference detected |
| S3 C13−C17 | Contribution of the region MIL loss | +0.001 [−0.054, +0.046], 0.918 | −0.005, 0.799 | +0.001, 0.405 | No difference detected |
| S4 C13−C13IB | P gate vs. confidence gate | −0.001 [−0.025, +0.021], 0.913 | −0.006, 0.585 | −0.000, 0.993 | No difference detected |
| **S5 C13−C05** | RP-Gate vs. prior method (ADDNet-style) | **+0.051 [+0.006, +0.093], 0.019** | **+0.109 [+0.070, +0.147], < 0.001** | **+0.009 [+0.004, +0.015], < 0.001** | C13 higher (unadjusted) |
| S6 C19−C13 | Additional gain from mask supervision | −0.021 [−0.050, +0.013], 0.223 | +0.016, 0.294 | −0.001, 0.749 | No difference detected |
| X1 C02−C01 (exploratory) | Effect of adding only the HF branch | +0.019 [−0.008, +0.053], 0.243 | +0.012, 0.531 | −0.002, 0.228 | No difference detected |

On S5: the ADDNet-style C05 is lower than even the baseline C01 (CDF-v2 0.690, FSh 0.542). The result "better than the prior method" must be reported together with the fact that our reproduction C05 was weak. C05 is a condition reproduced with the same recipe, not the numbers of the original paper.

---

## 3. Performance by Condition (Paper Table 1 Candidate)

### 3.1 Table 1 candidate: trained on FF++ c23, evaluation protocol A_val, metric AUC, mean ± SD over 3 seeds

| Code | Plain explanation | FF++ frame | FSh frame | **CDF-v2 frame** | FSh video | CDF-v2 video | CDF-v2 mean19 |
|---|---|---|---|---|---|---|---|
| C01 | RGB baseline (RGB only) | 0.982 ± 0.003 | 0.609 ± 0.012 | 0.704 ± 0.016 | 0.614 ± 0.026 | 0.748 ± 0.025 | 0.731 ± 0.011 |
| C05 | Organ attention, ADDNet-style organ-map multiplication (RGB) | 0.974 ± 0.001 | 0.542 ± 0.028 | 0.690 ± 0.030 | 0.548 ± 0.033 | 0.746 ± 0.041 | 0.688 ± 0.008 |
| C02 | Plain fusion: + HF stream (no gate) | 0.979 ± 0.002 | 0.620 ± 0.035 | 0.724 ± 0.046 | 0.638 ± 0.052 | 0.770 ± 0.056 | 0.723 ± 0.006 |
| **C13** | **RP-Gate: 5-region prior gate** | **0.983 ± 0.000** | **0.651 ± 0.019** | **0.741 ± 0.020** | **0.653 ± 0.040** | **0.792 ± 0.025** | **0.751 ± 0.006** |
| C13L | C13 + per-frame landmark regions | 0.982 ± 0.001 | 0.659 ± 0.027 | 0.731 ± 0.011 | 0.670 ± 0.040 | 0.782 ± 0.013 | 0.746 ± 0.004 |
| C13IB | C13 + confidence gate (closed) | 0.983 ± 0.001 | 0.657 ± 0.018 | 0.742 ± 0.002 | 0.672 ± 0.023 | 0.798 ± 0.001 | 0.747 ± 0.006 |
| C14 | Boundary-only, one-channel band | 0.981 ± 0.003 | 0.657 ± 0.038 | 0.730 ± 0.030 | 0.671 ± 0.047 | 0.777 ± 0.039 | 0.746 ± 0.010 |
| C16 | Whole-face mask, one channel | 0.983 ± 0.001 | 0.666 ± 0.035 | 0.759 ± 0.006 | 0.676 ± 0.048 | 0.813 ± 0.012 | 0.748 ± 0.007 |
| C23 | Uniform map (no location information) | 0.984 ± 0.001 | 0.675 ± 0.010 | 0.754 ± 0.013 | 0.696 ± 0.022 | 0.809 ± 0.021 | 0.748 ± 0.008 |
| C17 | C13 without region MIL loss | 0.982 ± 0.001 | 0.657 ± 0.023 | 0.740 ± 0.035 | 0.671 ± 0.019 | 0.792 ± 0.038 | 0.740 ± 0.007 |
| C19 | C13 + mask-label supervision | 0.983 ± 0.002 | 0.667 ± 0.013 | 0.720 ± 0.012 | 0.691 ± 0.028 | 0.773 ± 0.015 | 0.736 ± 0.008 |

- Condensed version for the 2-page paper: 7 rows (C01, C05, C02, **C13**, C14, C16, C23) × 3 columns (FF++, FSh, CDF-v2 frame). The rest (C13L, C13IB, C17, C19) can be covered in one sentence: "None of the four variants differs significantly from C13 (p > 0.2; C19 is −2.1 pt on CDF-v2 but p 0.223)"
- Reference value: the EfficientNet-B4 CDF-v2 value of 0.7487† reported by DeepfakeBench is the best-on-test checkpoint value (A_oracle, oracle selection) and must not be compared directly with A_val (05 §2–§3). Measured the same way, our C01 is 0.780
- The mean19 value of C01 on FSh is a 2-seed value, 0.627, because the oracle log for seed 0 is missing

### 3.2 AP and EER instead of ACC (C01 vs. C13, frame, A_val, mean ± SD over 3 seeds)

| Evaluation set | C01 AP | C13 AP | C01 EER | C13 EER |
|---|---|---|---|---|
| FF++ | 0.996 ± 0.001 | 0.996 ± 0.000 | 0.062 ± 0.005 | 0.055 ± 0.000 |
| FSh | 0.580 ± 0.015 | 0.620 ± 0.023 | 0.424 ± 0.009 | 0.392 ± 0.009 |
| CDF-v2 | 0.808 ± 0.009 | 0.830 ± 0.015 | 0.355 ± 0.017 | 0.327 ± 0.016 |

We do not report accuracy (ACC), because the threshold set on the FF++ validation set does not transfer to CDF-v2 (05 §3: balanced accuracy around 0.60). AP and EER point the same way as AUC (C13 ahead), but tests were run only on AUC.

---

## 4. LOMO: Holding One Manipulation Out of Training (Paper Table 2 Candidate)

### 4.1 Table 2 candidate: training = the 3 FF++ c23 manipulations remaining after removing manipulation h, metric frame AUC (A_val), mean ± SD over 3 seeds, Δ = C13 − C01 [95% CI], bootstrap p

| Held-out manipulation h | Plain explanation | Held-out AUC C01 | C13 | Δ [CI], p | CDF-v2 C01 | C13 | Δ [CI], p | FSh C01 | C13 | Δ [CI], p |
|---|---|---|---|---|---|---|---|---|---|---|
| DF | Face swap (autoencoder) | 0.852 ± 0.016 | 0.866 ± 0.008 | +0.014 [−0.011, +0.041], 0.268 | 0.680 ± 0.018 | 0.686 ± 0.014 | +0.006, 0.486 | 0.625 ± 0.012 | 0.649 ± 0.027 | +0.023, 0.144 |
| F2F | Facial reenactment (graphics) | 0.728 ± 0.035 | 0.733 ± 0.018 | +0.005 [−0.042, +0.059], 0.873 | 0.730 ± 0.035 | 0.725 ± 0.013 | −0.005, 0.768 | 0.649 ± 0.018 | 0.697 ± 0.029 | **+0.048 [+0.010, +0.087], 0.013** |
| FaceSwap | Face swap (graphics) | 0.537 ± 0.040 | 0.578 ± 0.030 | +0.041 [−0.015, +0.095], 0.160 | 0.693 ± 0.008 | 0.712 ± 0.047 | +0.019, 0.478 | 0.663 ± 0.031 | 0.701 ± 0.012 | +0.038, 0.115 |
| NT | Facial reenactment (neural textures) | 0.622 ± 0.020 | 0.623 ± 0.013 | +0.001 [−0.035, +0.039], 0.938 | 0.689 ± 0.006 | 0.753 ± 0.010 | **+0.064 [+0.038, +0.088], < 0.001** | 0.560 ± 0.049 | 0.614 ± 0.033 | +0.053, 0.211 |
| **Mean of 4** | – | 0.685 | 0.700 | **+0.015 [−0.007, +0.038], 0.191** | 0.698 | 0.719 | – | 0.624 | 0.665 | – |

### 4.2 Interpretation
- **For detecting the held-out manipulation itself (the core of H2a′), we found no difference between C13 and C01.** The 4-manipulation mean is +1.5 pt, and the CI includes 0. The CI of the 4-manipulation mean was newly computed in this report. The method is the same hierarchical bootstrap: videos were resampled at once from the union of the four sets (real videos are shared), and seeds were resampled paired within each manipulation. At the video level it is also +0.018 [−0.010, +0.048], p 0.213.
- The pre-registered prediction "+2 pt or more when NT is held out" is **rejected at +0.1 pt**. The assumption that the mouth region is learned from F2F and transfers to NT is not supported.
- In contrast, for the model with NT held out, **C13 was 6.4 pt higher in CDF-v2 AUC** (p < 0.001). For the model with F2F held out, FSh was also 4.8 pt higher (p 0.013). This points the same way as the P1 result in Table 1 (cross-dataset gain). However, per the pre-registration, the held-out-manipulation AUC is primary in the LOMO comparison, and the CDF-v2 and FSh columns are secondary. Given the number of comparisons (4 × 3 sets), individual significance should be read with caution (Holm was applied only to the held-out-manipulation set; all > 0.16).
- The region-knockout ΔAUC of LOMO C13 on the held-out manipulation is also small, \|Δ\| ≤ 0.005 (e.g., on F2F for the model trained without F2F, skin −0.004, band −0.003; for the model trained without FaceSwap, knockout actually gives +0.002–0.005). The expectation in 06 §6.2 that "learned regions transfer to new manipulations" is also not confirmed.

---

## 5. Mechanism Analysis: The Region Prior Is Active but Barely Used for Decisions

### 5.1 Test-time interventions (C13, mean ± SD over 3 seeds, ΔAUC = intervention − default, frame, full test set)

| Intervention | Plain explanation | CDF-v2 | FSh | FF++ |
|---|---|---|---|---|
| ko:all | Switch off the entire HF path | **−0.0047 ± 0.0023** | +0.0021 ± 0.0017 | +0.0001 ± 0.0001 |
| ko:mouth | Switch off the mouth-region gate | −0.0036 ± 0.0025 | +0.0005 | +0.0001 |
| ko:band | Switch off the boundary-band gate | −0.0032 ± 0.0019 | +0.0005 | −0.0000 |
| ko:skin | Switch off the skin gate | −0.0020 ± 0.0002 | −0.0000 | −0.0000 |
| ko:nose | Switch off the nose gate | −0.0013 ± 0.0008 | +0.0002 | +0.0000 |
| ko:eyes | Switch off the eye gate | −0.0003 ± 0.0002 | +0.0002 | +0.0000 |
| swap:B-U | Replace the prior with a uniform map | −0.0029 ± 0.0033 | −0.0004 | −0.0003 |
| swap:B-R | Replace the prior with another video's prior | +0.0001 ± 0.0001 | −0.0002 | −0.0001 |
| (Comparison) C02 ko:hf | Switch off the ungated HF | −0.0020 ± 0.0048 | −0.0011 | −0.0002 |

`ko:all` was updated from the earlier aggregate (C13 s0 only, −0.0033) to the 3-seed aggregate (−0.0047). Per-seed values are s0 −0.0033, s1 −0.0075 (0.7345 vs. default 0.742) and s2 −0.0032.

**How to read this**: The mechanism is "not off." A mean gate of 0.074 and weight growth are confirmed (§1), and the values are consistently negative on CDF-v2. However, removing the HF path entirely reduces CDF-v2 AUC by **less than 0.5 pt**. The P1 gain is 3.7 pt. In other words, **most of the P1 gain (about 85% or more) does not pass through the HF path at test time.** Because inserting a prior that does not match the video (B-R) changes nothing, the model does not use "a region layout aligned with the video content" (H4b′ rejected).

### 5.2 RGB input occlusion (blur): which image content does the model look at? (mean over 3 seeds, frame)

| Occluded region | C01 CDF-v2 | C13 CDF-v2 | C01 FSh | C13 FSh | C01 FF++ | C13 FF++ |
|---|---|---|---|---|---|---|
| Mouth | −0.118 | **−0.126** | −0.081 | −0.078 | −0.043 | −0.031 |
| Eyes | −0.081 | −0.025 | −0.029 | −0.048 | −0.093 | −0.063 |
| Skin | −0.043 | −0.034 | −0.018 | −0.069 | −0.034 | −0.026 |
| Boundary band | −0.036 | −0.029 | −0.018 | −0.059 | −0.054 | −0.034 |
| Nose | +0.018 | −0.000 | −0.042 | −0.049 | −0.029 | −0.030 |

The C01 FSh occlusion values are from 2 seeds. Occluding the RGB input lowers both models by a few pt up to 12 pt. This is **tens of times larger** than region-gate knockout (at most 0.4 pt). On CDF-v2, both models rely most on the **RGB content of the mouth region** (−12 to −13 pt). C13 relies less on the eyes than C01 (CDF-v2 −2.5 vs. −8.1 pt) and, on FSh, relies more on the skin and band. That is, C13 training **changed where the RGB stream itself looks**. This agrees with the §5.1 conclusion that the P1 gain arose outside the HF path (occlusion values are descriptive statistics; no CI was computed).

### 5.3 Evidence from other conditions

| Observation | Basis | Meaning |
|---|---|---|
| C13IB, whose gate is closed (mean G 0.001–0.003), performs the same as C13 | CDF-v2 0.742 vs. 0.741, S4 Δ −0.001, p 0.913 | The gain persists even with almost no HF information entering the region gate → the source of the gain is not the gated HF |
| C23 (no region layout) and the one-channel face C16 are higher in point estimate | 0.754, 0.759 vs. 0.741 | No gain from region decomposition itself |
| C17, without the region MIL loss, is the same | 0.740, S3 p 0.918 | The region loss is not the main cause either |
| C02, with only HF added, lies between C01 and C13 | 0.724, X1 p 0.243, S2 p 0.482 | Cannot be separated. The auxiliary (dense) head is absent in C02 and common to C13, C17, C13IB, C23 and others |
| All 8 conditions with two streams + auxiliary head lie in 0.720–0.759 | Table 1 | The gain likely comes not from the "region design" but from the configuration these conditions share (HF branch + position-wise dense auxiliary cross-entropy head on RGB + fusion tail) |

The last row is a **hypothesis**. Tier 1 has no "C01 + position-wise auxiliary head only" condition, so it could not be tested directly. Tier 2 can test it with that one condition (3 seeds).

### 5.4 CAM concentration ratio (H4a′, fake frames, mean over 3 seeds, based on the last RGB layer at 1/8 resolution)

| Manipulation | Pre-specified main region | C01 | C13 | Is C13 higher? |
|---|---|---|---|---|
| DF | Nose / mouth / eyes | 1.44 / 1.51 / 1.34 | 1.42 / 1.37 / 1.31 | No / No / No |
| F2F | Mouth | 1.40 | 1.27 | No |
| FaceSwap | Nose / eyes | 1.45 / 1.24 | 1.21 / 1.26 | No / Yes (+0.02) |
| NT | Mouth | 1.21 | 1.31 | Yes (+0.10) |
| FSh (FSh-test) | Eyes | 0.94 | 0.97 | Yes (+0.03) |

C13 is higher in only 3 of 8 cells, and those differences are 0.1 or less. H4a′ is therefore not supported. The CAM of the C13 fusion (HF) layer is concentrated 14–18 times on the mouth, but this merely reflects the template region shape set by the gate G_k = P̃_k. Because the AUC contribution of that path is below 0.5 pt (§5.1), we do not interpret it as decision evidence.

### 5.5 Cause: limited capacity and representation of the HF branch, and a training distribution "solvable by RGB alone" (08 §10.1, C13 s0)

| Observation | Value | Meaning |
|---|---|---|
| Training loss of the HF head itself (MIL_HF) | 0.76 → 0.34 (end). The RGB loss of the same form goes 0.52 → 0.036 | The HF branch does not fit even the training data well (uninformative reference ln 2 = 0.69) |
| AUC of the HF head alone | FF++ 0.596 / CDF-v2 0.553 / FSh 0.527 | Far below the RGB head (0.983 / 0.721 / 0.631) |
| Post hoc optimal linear combination of the two heads | FF++ +0.000 / CDF-v2 +0.003 / FSh +0.000 | Nothing to gain even when combined to fit the test set. No information complementary to RGB |
| HF AUC on frames where RGB is uncertain (bottom 20%) | 0.47–0.53 | Where RGB is wrong, HF is also at chance level |
| In-distribution performance of the RGB stream | FF++ validation frame AUC 0.98 or higher | The classifier has no incentive to use HF |

**Conclusion**: The region-prior mechanism works (gate open, weights growing, nonzero knockout response), but its contribution to decisions is small. The cause is a combination of two factors. (1) The HF branch (SRM filter → 4 convolutional blocks, 0.28 M parameters for all non-backbone parts) is too small and not expressive enough to produce a discriminative signal of its own. (2) On FF++, the RGB stream alone almost perfectly solves the training distribution, so the classifier has no reason to rely on weak HF descriptors. In this state, the region-configuration differences of P2–P4′, which differ only on the HF side, cannot show up in the primary metric. This result means that the "no difference" in the region-configuration comparisons was **a test without power rather than a refutation of the region idea**. Since this is a post hoc interpretation, however, the paper presents it as a limitation.

---

## 6. Figure 1 Source Data and Script

- Script: `scripts/fig_tier1.py` (run with `.venv/bin/python scripts/fig_tier1.py`; inputs `results/summary/per_run.csv`, `stats_primary.csv`)
- Outputs: `results/figures/fig1_cross_dataset.png` (300 dpi, 2160 × 1080 px), `results/figures/fig1_cross_dataset.pdf`, source data `results/figures/fig1_data.csv` (22 rows of condition × evaluation set: mean, SD, per-seed values)
- Layout: two panels (left CDF-v2, right FSh). The horizontal axis has the 11 condition codes; points are 3-seed means, error bars are seed SDs, small points beside them are per-seed values, and the dashed line is the C01 mean. Because the vertical axis does not start at 0, we used point-interval plots instead of bars (truncated bars exaggerate differences). Gray squares = baseline and prior method, blue circles = HF two-stream variants, orange diamond = RP-Gate C13 (double encoding by color + shape). The P1 Δ and p are annotated above C13. Axes and legend are in English (to avoid Korean font problems)
- Recommended caption (Korean original, translated): "Figure 1. Frame AUC by condition on the cross-dataset set (Celeb-DF v2, left) and the unseen manipulation (FaceShifter, right). Points are 3-seed means, bars are seed standard deviations, and the dashed line is the mean of the baseline model (C01). All models are trained on FF++ c23, and checkpoints are selected on the FF++ validation set."

| Code | Legend text (English) | CDF-v2 mean ± SD | FSh mean ± SD |
|---|---|---|---|
| C01 | Baseline: EfficientNet-B4 (RGB only) | 0.704 ± 0.016 | 0.609 ± 0.012 |
| C05 | ADDNet-style organ-mask attention (RGB) | 0.690 ± 0.030 | 0.542 ± 0.028 |
| C02 | + HF stream, no gate | 0.724 ± 0.046 | 0.620 ± 0.035 |
| C23 | + HF, uniform prior (no layout) | 0.754 ± 0.013 | 0.675 ± 0.010 |
| C16 | + HF, whole-face 1-ch prior | 0.759 ± 0.006 | 0.666 ± 0.035 |
| C14 | + HF, boundary-band 1-ch prior | 0.730 ± 0.030 | 0.657 ± 0.038 |
| C13 | RP-Gate: 5-region prior | 0.741 ± 0.020 | 0.651 ± 0.019 |
| C13L | C13 w/ per-frame landmark regions | 0.731 ± 0.011 | 0.659 ± 0.027 |
| C13IB | C13 w/ confidence gate (1-c)P | 0.742 ± 0.002 | 0.657 ± 0.018 |
| C17 | C13 w/o region MIL losses | 0.740 ± 0.035 | 0.657 ± 0.023 |
| C19 | C13 + mask supervision | 0.720 ± 0.012 | 0.667 ± 0.013 |

If space is short in the 2-page paper, shorten the `CONDS` list in the script to keep only the 7 conditions C01, C05, C02, C13, C14, C16 and C23.

---

## 7. Limitations and Cautions for Interpretation

| Limitation | Details | Handling in the paper |
|---|---|---|
| Three seeds | The difference between reruns with the same seed (1.5–1.8 pt) equals the between-seed SD (1.6 pt) (05 §4). Three seeds are effectively "3 repetitions," and the MDE is about 3 pt | Report as "mean ± standard deviation over 3 repetitions." State that 1–2 pt differences cannot be decided |
| Meaning of frame-level CIs | The CIs resample seeds and test videos. They do not reflect variation in the training data itself (different training sets). Results are from a single test set | State the method as "bootstrap 95% CI (resampling seeds and videos)" |
| A_val selection noise | FF++ validation AUC clusters at 0.97–0.98, so checkpoint selection is effectively random (05 §3). mean19 points the same way, so the conclusions hold | Report the secondary metric mean19 alongside |
| Single training dataset, single backbone | Only FF++ c23 and EfficientNet-B4 were used. The only cross-dataset set is CDF-v2 (DFDC and DF40 not evaluated) | State as a "limited evaluation" (domain norms §2.1) |
| Robustness not evaluated | JPEG, blur and resize post-processing and c40 compression (H3 family) are outside Tier 1 scope | Stated as a limitation |
| Weak HF reliance | The test-time contribution of the region-gate path is below 0.5 pt. As a result, the region-configuration comparisons (P2–P4′) effectively had no power | Do not write that the P1 gain is "due to the region prior." Restrict it to "the effect of the full RP-Gate configuration" |
| Source of the gain not separated | The Tier 1 design cannot tell whether the C13 vs. C01 gain came from the HF branch, the auxiliary head or the fusion tail (the difference from C02 is also not significant) | Present the cause only as a hypothesis |
| Transparency of the post hoc fix | In the first run we found a mechanism fault (gate closed, HF weights 0) and fixed the gate, fusion and decay (08, user decision 10-18 22:40). Conditions were not chosen after seeing results, but this is a change after pre-registration. The original gate is reported alongside as C13IB. There were also a change in the mask binarization convention (07 §1.1) and the C19 device error fix | One sentence in the Methods section: "one mechanism fix after pre-registration and its reason" |
| Weak C05 reproduction | The ADDNet-style reproduction is lower than even the baseline. The S5 "advantage over the prior method" is not a claim relative to the original paper's performance | Restrict to "relative to a reproduction with the same recipe" |
| Multiple comparisons | Only the 4 primary comparisons were Holm-adjusted. p-values for secondary, LOMO and secondary evaluation sets are unadjusted | Mark them as unadjusted values |
| Statistics of intervention analyses | Region knockout, occlusion and CAM are descriptive statistics as 3-seed means (±SD); no CI tests were run | Describe as descriptive statistics |

---

## 8. Five Key Sentences for the Paper (plain language, with numbers)

1. RP-Gate (C13), which feeds in high-frequency information selected by facial region maps, reached an AUC of 0.741 on Celeb-DF v2, which was not used in training, 3.7 pt higher than the baseline EfficientNet-B4 (0.704) (bootstrap 95% confidence interval +0.9 to +6.7 pt, Holm-adjusted p = 0.028).
2. On FaceShifter, a manipulation not used in training, AUC also rose by 4.3 pt from 0.609 to 0.651 (p = 0.012), while on FaceForensics++, the training source, performance was maintained at 0.982 and 0.983.
3. However, the model that splits the face into five regions (boundary, eyes, nose, mouth, skin) showed no statistical difference from a model using only the boundary, a model treating the whole face as one block, or a model with a uniform map without location information (all comparisons p > 0.2).
4. Switching off the entire high-frequency path at test time reduced Celeb-DF v2 AUC by only 0.005, whereas blurring out the mouth in the input image reduced it by 0.126. The model's decisions rely mainly on the color (RGB) image, especially the content around the mouth.
5. The high-frequency branch was weakly discriminative, reaching only 0.553 Celeb-DF v2 AUC on its own. The improvement therefore appears to result from the two-stream structure and auxiliary training changing the color-image representation rather than from the region maps themselves, and enlarging the high-frequency branch is the next task.

---

## 9. Reproduction Information

| Item | Location |
|---|---|
| Primary, secondary and LOMO tests | `scripts/stats_tier1.py` → `results/summary/stats_{primary,secondary,lomo_*}.csv` (n_boot 2000, seed 0) |
| LOMO 4-manipulation mean (this report) | Scratch script (outside the repository). Reuses `stats_tier1.load_scores` and `AUCBoot`; resamples the union of videos at once, resamples seeds paired per manipulation, 2,000 resamples, seed 0. Results: frame +0.0152 [−0.0068, +0.0379] p 0.191, video +0.0183 [−0.0100, +0.0480] p 0.213 |
| Condition means and per-run values | `results/summary/{condition_means,per_run,lomo}.csv`, `tier1_summary.md` |
| Mechanism analysis | `scripts/eval_regions.py` (knockout, swap, occlude, cam) → `region_deltas*.csv`, `cam_*.csv` |
| Figure 1 | `scripts/fig_tier1.py` → `results/figures/` |
| Condition configs | `configs/conditions/{C02,C05,C13,C13IB,C13L,C14,C16,C17,C19,C23}.yaml` |

## 10. Change Log

| Date | Change | Basis |
|---|---|---|
| 2026-10-23 07:50 | Draft: hypothesis decisions (§2), Table 1 and 2 candidates (§3·§4), mechanism analysis (§5, ko:all with 3 seeds), Figure 1 script and outputs (§6), limitations (§7), key sentences (§8) | 54 Tier 1 runs completed, `stats_*.csv`, 08 §10.1 |
| 2026-10-23 07:50 | Additional bootstrap computation of the LOMO 4-manipulation mean gain for the H2a′ decision (no repository files changed) | The H2a′ decision rule in 06 §4.3 requires a CI of the mean gain |
