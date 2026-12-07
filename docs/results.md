# Results

Unless stated otherwise, all values are **frame-level AUCs** of models trained on FF++ c23 and evaluated at the
checkpoint with the highest FF++ validation AUC (validation selection), averaged over three seeds. The raw data are in
`results/summary/` and `runs/*/scores/`.

## 1. EfficientNet-B4 Configurations

| Model (code) | CDF-v2 | Δ | FaceShifter | Δ | FF++ |
|:--|:-:|:-:|:-:|:-:|:-:|
| RGB baseline (C01) | 0.704 ± 0.016 | – | 0.609 ± 0.012 | – | 0.982 |
| Auxiliary-loss control (C01A) | 0.732 ± 0.003 | +0.028 | 0.660 ± 0.039 | +0.051 | 0.982 |
| Organ attention (C05) | 0.690 ± 0.030 | −0.014 | 0.542 ± 0.028 | −0.066 | 0.974 |
| Plain fusion (C02) | 0.724 ± 0.046 | +0.019 | 0.620 ± 0.035 | +0.012 | 0.979 |
| Uniform map (C23) | 0.754 ± 0.013 | +0.049 | 0.675 ± 0.010 | +0.067 | 0.984 |
| Whole-face mask (C16) | 0.759 ± 0.006 | +0.055 | 0.666 ± 0.035 | +0.057 | 0.983 |
| Boundary-only (C14) | 0.730 ± 0.030 | +0.026 | 0.657 ± 0.038 | +0.048 | 0.981 |
| **RP-Gate (C13)** | **0.741 ± 0.020** | **+0.037** | **0.651 ± 0.019** | **+0.043** | **0.983** |
| Per-frame landmarks (C13L) | 0.731 ± 0.011 | +0.027 | 0.659 ± 0.027 | +0.050 | 0.982 |
| Confidence gate (C13IB) | 0.742 ± 0.002 | +0.038 | 0.657 ± 0.018 | +0.049 | 0.983 |
| Without region MIL (C17) | 0.740 ± 0.035 | +0.036 | 0.657 ± 0.023 | +0.048 | 0.982 |
| Mask-label supervision (C19) | 0.720 ± 0.012 | +0.016 | 0.667 ± 0.013 | +0.059 | 0.983 |

Δ is the mean difference from the RGB baseline and is descriptive (not tested). Regenerate with
`python scripts/table_comparison.py`; the auxiliary-loss control is in `results/summary/journal_condition_means.csv`.

## 2. Statistical Tests (Hierarchical Bootstrap)

Differences between two models are estimated with a paired two-level hierarchical bootstrap that resamples seeds and,
within each seed, test videos (2,000 resamples). The four pre-registered primary comparisons are Holm-adjusted
(`results/summary/stats_primary.csv`).

| Comparison | CDF-v2 ΔAUC [95% CI] | Holm-adjusted p |
|---|:-:|:-:|
| RP-Gate vs. RGB baseline | +0.037 [+0.009, +0.067] | 0.028 |
| RP-Gate vs. boundary-only | +0.011 [−0.022, +0.058] | 0.898 |
| RP-Gate vs. whole-face mask | −0.018 [−0.044, +0.009] | 0.603 |
| RP-Gate vs. uniform map | −0.012 [−0.045, +0.017] | 0.898 |

RP-Gate also exceeded the RGB baseline on FaceShifter (+0.043, unadjusted p = 0.012) and did not differ from it on FF++.
None of the remaining comparisons (without region MIL, plain fusion, per-frame landmarks, confidence gate, mask-label
supervision) was significant (`stats_secondary.csv`). The auxiliary-loss comparisons were added after the main results
(post hoc, unadjusted): auxiliary-loss control vs. RGB baseline +0.028 [+0.006, +0.051], p = 0.019; RP-Gate vs.
auxiliary-loss control +0.009, p = 0.46 (`stats_journal_aux.csv`).

## 3. Leave-One-Manipulation-Out (LOMO)

One of the four FF++ manipulations is held out from training and used for evaluation. Each cell reports
RGB baseline → RP-Gate.

| Held-out manipulation | Type | AUC on held-out manipulation | CDF-v2 AUC |
|---|---|:-:|:-:|
| Deepfakes | Face swap (autoencoder) | 0.852 → 0.866 | 0.680 → 0.686 |
| Face2Face | Face reenactment (graphics) | 0.728 → 0.733 | 0.730 → 0.725 |
| FaceSwap | Face swap (graphics) | 0.537 → 0.578 | 0.693 → 0.712 |
| NeuralTextures | Face reenactment (neural textures) | 0.622 → 0.623 | 0.689 → 0.753 |

The mean gain on the held-out manipulation over the four folds was +0.015 and not significant (95% CI [−0.007, +0.038]);
the improvement is therefore cross-dataset rather than cross-manipulation.

## 4. Test-Time Interventions (RP-Gate, CDF-v2, Mean of Three Seeds)

The trained model is left unchanged; a pathway is disabled or part of the input is removed at test time only
(`results/summary/region_deltas.csv`).

| Intervention | ΔAUC | Interpretation |
|---|:-:|---|
| Region weights of all regions set to zero (HF stream off) | −0.005 | The HF pathway contributes little |
| Region weights of a single region set to zero (band, eyes, nose, mouth, skin) | −0.004 to 0.000 | No region is used substantially |
| Template masks replaced by a uniform map | −0.003 | The mask shape barely matters |
| Mouth region of the input blurred | −0.126 | The decision relies on RGB content around the mouth |
| Skin / band / eye region of the input blurred | −0.034 / −0.029 / −0.025 | |

The standalone HF auxiliary head reached a CDF-v2 AUC of 0.553 (seed 0), far below the RGB auxiliary head (0.721);
the HF stream itself is weak, which leaves little room for the region masks to act.

## 5. Additional Backbones

### 5.1 CDF-v2 Frame AUC per Backbone (Mean ± SD over Three Seeds)

| Backbone | RGB baseline | Auxiliary-loss control | RP-Gate | Uniform map |
|:--|:-:|:-:|:-:|:-:|
| EfficientNet-B4 | 0.704 ± 0.016 | 0.732 ± 0.003 | 0.741 ± 0.020 | 0.754 ± 0.013 |
| Xception | 0.701 ± 0.037 | 0.704 ± 0.019 | 0.704 ± 0.013 | 0.700 ± 0.017 |
| ResNet-50 | 0.690 ± 0.031 | 0.692 ± 0.021 | 0.732 ± 0.024 | 0.712 ± 0.033 |
| ConvNeXt-T | 0.733 ± 0.017 | 0.722 ± 0.017 | 0.750 ± 0.015 | 0.745 ± 0.008 |

- On no backbone did the five-region layout outperform the uniform map (differences from −0.012 to +0.020, all
  Holm-adjusted p ≥ 0.77).
- The gain over the baseline was significant only on EfficientNet-B4. On ResNet-50 and ConvNeXt-T, the auxiliary loss
  alone yielded no improvement, whereas RP-Gate exceeded the auxiliary-loss control (ResNet-50: +0.040, Holm-adjusted
  p = 0.002).
- Full tables: `results/summary/journal_condition_means.csv`; tests: `results/summary/stats_journal_*.csv`.

### 5.2 Effect of the Checkpoint-Selection Protocol (CDF-v2)

| Backbone (runs) | Optimism of oracle selection | Gain: validation | Gain: checkpoint average | Gain: oracle |
|:--|:-:|:-:|:-:|:-:|
| EfficientNet-B4 (36) | 0.051 | +0.037 | +0.019 | +0.007 |
| Xception (18) | 0.042 | +0.003 | +0.007 | +0.007 |
| ResNet-50 (12) | 0.049 | +0.042 | +0.017 | +0.022 |
| ConvNeXt-T (12) | 0.038 | +0.017 | +0.010 | −0.004 |

- Oracle selection: the highest of the 19 test AUCs, which corresponds to the practice of the public DeepfakeBench code.
  Optimism: mean difference between oracle selection and validation selection. Checkpoint average: mean test AUC over
  the 19 checkpoints.
- Gain: RP-Gate minus RGB baseline. The best-performing model changed with the selection protocol on all four backbones.
- Source: `results/summary/journal_protocol.csv`.

## 6. Conclusions

- Two-stream training improved cross-dataset performance, but there is no evidence that the region masks are
  responsible. On EfficientNet-B4, most of the gain came from the dense auxiliary loss, and its source depended on the
  backbone.
- Cross-dataset results should state the checkpoint-selection protocol and label oracle-selected results as such.
- An open problem is a stronger HF stream (a larger HF network or learned high-pass filters).
- Detailed analysis: [research_notes/09_analysis_report.md](research_notes/09_analysis_report.md)
