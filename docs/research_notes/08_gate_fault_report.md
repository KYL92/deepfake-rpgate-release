# 08. First-Run Fault Report: Confidence-Gate Closure and Collapse of the High-Frequency (HF) Path

*English translation of the original Korean research note; numbers and section numbering are unchanged.*

Written: 2026-10-18 18:00 KST (experiment-management stage; the outcome of 07 §7, "When the first run finishes, only a fault check is performed"). Subject: `S1_C13_FFc23_s0` (16:06–17:15); supporting evidence: `S1_C14_FFc23_s0` (started 17:15, stopped 17:35).

**One-line summary**: Training and evaluation in the first run were themselves normal (validation frame AUC 0.985, CDF-v2 (Celeb-DF v2) 0.735), but the run ended with the mechanism of RP-Gate (C13) **not functioning**. The confidence c of the auxiliary head saturated to 1 early in training, so the gate (1−c)⊙P̃_k closed (mean 0.002), and the region-wise HF projection φ_k and the HF tail behind the gate had their **weights driven exactly to 0** by Adam's coupled L2 decay. As a result, the AUC is identical to the fourth decimal place no matter which region is knocked out, and no matter whether the prior is replaced with that of another frame or with a uniform prior (ΔAUC = 0.0000). The same collapse was under way in the running C14 s0, so **the queue was paused at 17:35**. Runs unaffected by the gate (C05, 3 seeds; C1 LOMO, 12 runs) were run first, and three 1-epoch pilots of corrected forms (§5) were used to isolate the cause. Recommendation (§6): change the gate of C13 to the **region gate G_k = P̃_k** (the C9′ form of 06), set the L2 decay of the modules outside the backbone to 0 (`weight_decay_aux: 0`), and resume the rest of Tier 1. The old (1−c) form is kept as a gate ablation.

## 0. Terminology

| Symbol / abbreviation | Meaning |
|---|---|
| c, (1−c) | The per-location maximum class probability (confidence) of the auxiliary (dense) head and its complement (uncertainty). The ingredient of the information-bottleneck (IB) gate in 06 §3 |
| G_k | Gate of channel k. Old C13: (1−c)⊙P̃_k. Recommended option: P̃_k |
| P̃_k | Soft prior map of region k (band, eyes, nose, mouth, skin) (sum ≤ 1, template layout) |
| φ_k | Region-wise HF feature projection (1×1 convolution, 56→56K). Behind the gate, Σ_k G_k⊙φ_k(h) is added to the RGB feature f8 |
| tail | The HF-side tail network that reduces the fused feature (f8 + HF term) with two convolution stages and feeds it to the classifier |
| g_rgb | Global average of the last EfficientNet-B4 feature (1,792 dimensions). The RGB side of the classifier input |
| Adam coupled L2 (weight decay) | `Adam(weight_decay=5e-4)` of the DeepfakeBench recipe: the decay term wd·w is added to the gradient and then normalized by Adam, so a weight with almost no task gradient moves toward 0 by about lr (2×10⁻⁴) per step regardless of its magnitude |
| wd_aux | The newly added option `train.optimizer.weight_decay_aux`: an L2 coefficient applied only to the modules outside the backbone (HF branch, φ_k, tail, auxiliary head, fusion classifier). If unspecified, behavior is unchanged (no effect on C1 and R0) |
| knockout (region knockout) | An analysis that sets G_k = 0 at test time and measures the AUC (06 §6.2 (1)). Implemented as a forward hook that zeroes the k-th block of the φ_k output (`src/interpret.py`) |
| swap (prior swap) | An analysis that feeds B-R = the region prior of another frame, or B-U = a uniform 1/K prior, and measures the AUC |
| IB gate / P gate | (1−c)⊙P̃_k / P̃_k. C13 / C9′ in the condition table of 06 |
| mean19 | Mean test AUC over the 19 evaluation checkpoints (the auxiliary metric of 05 §6). Per the recommendation of 05 it should have been enabled, but it was omitted at the start of Tier 1 and turned on at 17:30 (§7) |

## 1. The Run Itself Was Normal

| Item | S1_C13_FFc23_s0 | Note |
|---|---|---|
| Training | 115,086 frames, 1,440 unique video_ids (3,600 actual videos = 720 originals + 4 manipulations × 720), 3,596 iterations/epoch × 10, 35,940 iterations | Pre-registered recipe |
| Loss | Total 3.91 → 0.48 (global 0.72 → 0.05, dense 1.91 → 0.04, region MIL (multiple-instance learning) (RGB) 0.52 → 0.03, **region MIL (HF) 0.76 → 0.36**) | Only the HF side barely decreases |
| Validation frame AUC (19 checkpoints) | 0.978–0.985; best at checkpoint 17 (first half of ep 9) 0.9848 | No NaN or divergence |
| Test A_val | FF++ (FaceForensics++) 4 types 0.980 / FSh (FaceShifter) 0.621 / CDF-v2 0.735 (video 0.989 / 0.625 / 0.787) | C1 (RGB baseline), mean of 3 seeds 0.982 / 0.609 / 0.704 |
| Resources | 1.12 GPU-h, 5.07 GiB reserved, 306 img/s, loader wait 5.7 %, 0 OOM | Within budget |

The CDF-v2 gain of +3 pt is a single-seed number and is not used for hypothesis testing (interpretation in §3: this gain can only have come from the auxiliary loss, not from the HF mechanism).

## 2. Finding: The Mechanism Is Switched Off

### 2.1 No Response to Knockout or Swap (Test Subset, 6 Videos × 4 Frames per Manipulation)

| Evaluation | Default | Band knockout | Eyes knockout | Nose knockout | Mouth knockout | Skin knockout | B-R swap | B-U swap |
|---|---|---|---|---|---|---|---|---|
| FF++ test frame AUC | 0.9852 | 0.9852 | 0.9852 | 0.9852 | 0.9852 | 0.9852 | 0.9852 | 0.9852 |
| CDF-v2 frame AUC | 0.8264 | 0.8264 | 0.8264 | 0.8264 | 0.8264 | 0.8264 | 0.8264 | 0.8264 |

On the same subset, RGB occlusion (region blur) moves the AUC by 0.02–0.06 (§2.5), so the measurement tool works. Re-measured in fp32, the logit change was **exactly 0**, and it was still 0 when the gate was forced open (G = P̃) and all five regions were knocked out — meaning that the HF term itself is 0.

### 2.2 The Gate Closed

| Measurement | Value |
|---|---|
| Mean G during training (TensorBoard `gate/mean_G`, every 50 iterations) | 0.0084 at iteration 0 → 0.0018 at the 1/4 point → 0.0009 at midpoint → 0.0021 at the end. Fraction with `G > 0.5`: 0 |
| CDF-v2 test frames: mean c / mean (1−c) / mean G | 0.918 / 0.082 / 0.006 (mean P̃ is 0.074, so the gate reduces the prior to 1/12) |
| Test region-wise mean G (FF++ real / DF / F2F / FaceSwap / NT) | Band 0.003 / 0.016 / 0.008 / 0.006 / 0.010; eyes 0.001 / 0.007 / 0.004 / 0.003 / 0.004; nose and mouth ≤ 0.003 |

Because the dense CE trains the auxiliary head with the video label, c → 1 on train is inevitable. The IB of SINet is a device that passes "the places where the previous stage is not confident" on to the next stage, but on FF++ train the RGB head is confident everywhere, so there is nothing to pass on.

### 2.3 The Weights Behind the Gate Became 0 (ckpt_best, Mean |w|)

| Module | After training | Right after initialization | State |
|---|---|---|---|
| φ_k (`phi_k.weight`, 56→280) | **0.0000** | 0.067 | Collapsed |
| tail stage 1 (`tail.0.0.weight`) | **0.0000** | 0.022 | Collapsed → tail output is constant |
| Fusion classifier: tail side / g_rgb side | 0.0007 / 0.034 | 0.011 / 0.011 | The classifier sees only RGB |
| Last block of the HF branch (`hf.blocks.3`) / shared φ (`hf.phi`) | 0.0072 / 0.025 | 0.024 / 0.067 | Held up by the HF MIL loss (1/3 the size) |
| HF auxiliary head (`hf_head`) | 0.082 | 0.058 | Trained (by its own loss) |

**C14 s0 (one-channel band, shared φ)** moves in the same direction: tail stage 1 |w| 0.0085 (ep 0) → 0.0025 (ep 2.5), `hf.phi` 0.047 → 0.029, `hf.blocks.3` 0.011 → 0.005. The collapse was in progress.

### 2.4 Conclusion: C13 ≡ C1 + Auxiliary Loss

Since the HF term is 0, the logit is a function of g_rgb only. The C13 of the first run is "EfficientNet-B4 + dense CE + region MIL (RGB head) + HF MIL (used only in training)", not RP-Gate. P2–P4′ (C13 vs. C14, C16, C23) would compare only differences in the pooling extent of the region loss with both the gate and the HF mapping switched off, so they cannot answer the pre-registered questions (the effect of region decomposition and of the spatial prior).

### 2.5 Check of the Analysis Tools (Reference)

Region-blur occlusion on the same subset: C13 s0 FF++ 0.985 → band 0.972, eyes 0.921, nose 0.961, mouth 0.931, skin 0.954; C1 s0 0.881 → 0.821, 0.739, 0.797, 0.778, 0.826. Grad-CAM concentration ratio (fake, stride-8 tap): C13 band 1.19, eyes 1.06, nose 1.31, mouth 1.06, skin 1.11; C1 1.20, 1.23, 1.57, 1.17, 1.48. The tools work, and the numbers are for subset checks only (not to be interpreted).

## 3. Causes

1. **Saturation of the IB gate**: the dense CE (λ_aux = 1) pushes c to 1 with the video label, so (1−c) becomes ~0.01 on train. 06 §3 did not address this risk (the assumption list of §4.1 lacked the assumption "c does not saturate").
2. **Collapsing effect of Adam coupled L2**: the gradient reduced by a factor of 0.005 by the gate is smaller than the L2 term wd·w. Because Adam normalizes gradient magnitude, such weights move toward 0 by ≈ lr = 2×10⁻⁴ per step and reach exactly 0 after |w|/lr ≈ 0.07/2×10⁻⁴ ≈ 350 steps (0.1 epoch), where they stay. With φ_k = 0, the HF term is 0 whatever the gate value (and the gradient that could restore it is also 0).
3. **Redundancy of late fusion**: g_rgb (1,792 dimensions) alone gives a train AUC of 0.98, so the classifier has no reason to use the 128-dimensional tail, and the tail decays for the same reason. This proceeds even when the gate is less closed, as in C14 (shared φ, larger mean G).

**Why it was not caught earlier**: in the W0 smoke test (300 iterations), `gate/mean_G` 0.003 was logged, but weight norms were not logged and nobody read that value. In R0, only C1 was trained to full length. From now on, `[w k] gate mean G … |w| {…}` is printed to the log at every evaluation checkpoint, and `module_norms` is saved in `perf.json`.

## 4. Impact by Tier 1 Condition

| Condition | Gate / HF | Impact | Action |
|---|---|---|---|
| C13, C14, C16, C23, C13L, C17, C19 | (1−c)⊙P̃ family | Gate closure + φ and tail collapse → HF off | Rerun after the fix |
| C09p | P̃_k gate | Gate open, but L2 collapse possible (verified by P-wd5 in §5) | Run after the fix (under the recommendation, the new form of C13) |
| C02 | No gate, f8 + h | Possible L2 collapse of tail and φ (redundancy) | Run with wd_aux 0 |
| C05 | RGB only, feature modulation | No new modules | **No impact → running now** |
| C01, C01 LOMO | RGB only | No impact | **Reuse R0 / running now** |

## 5. Pilot P0-9: Isolating the Cause (1 Epoch, Full Train Set, 1 Evaluation Checkpoint Instead of 19)

| Pilot | Setting | Question |
|---|---|---|
| IB+wd0 | Old C13 gate (1−c)⊙P̃_k, wd_aux = 0 | Does φ_k survive when L2 is turned off? Does the gate still close? |
| P+wd0 | P̃_k gate (C09p), wd_aux = 0 | Recommended option: does the HF term survive and respond to knockout? |
| P+wd5 | P̃_k gate, previous L2 5e-4 | Is changing the gate enough, or must L2 also be changed? |

### 5.1 Results (17:37–18:05, 9–10 min each, 1 epoch = 3,596 iterations)

| Pilot | Mean gate G | φ_k |w| (initial 0.067) | tail |w| (initial 0.022) | HF MIL loss (last) | val AUC | FF++ / FSh / CDF-v2 frame AUC |
|---|---|---|---|---|---|---|---|
| IB+wd0 | 0.0043 (closed) | 0.0669 (initial value kept) | 0.0201 (kept) | 0.444 | 0.9815 | 0.980 / 0.627 / 0.736 |
| P+wd0 | 0.0744 (= mean P̃, open) | 0.0671 (kept, +0.0016) | 0.0201 (kept) | 0.444 | 0.9823 | 0.980 / 0.638 / 0.743 |
| P+wd5 | 0.0744 (open) | **0.0011 (collapsing: 0.004 at the 1/4 point)** | 0.0060 (collapsing) | 0.445 | 0.9822 | 0.980 / 0.628 / 0.743 |
| (Reference) old C13 s0, 10 epochs | 0.002 | 0.0000 | 0.0000 | 0.391 | 0.9848 | 0.980 / 0.621 / 0.735 |

How to read: (i) With L2 off (wd0) the weights survive; with L2 on (wd5), φ_k shrinks to 1/60 within 1 epoch even though the gate is open → **the L2 fix is required**. (ii) With the gate set to P̃, the mean G opens from 0.004 to 0.074. (iii) However, the HF MIL loss trajectories of the three pilots are identical to the fourth decimal place (0.600 → 0.444), and φ_k barely moves: the gradient that the fusion path (f8 + HF term → tail → classifier) gives the HF branch is negligibly small regardless of the gate. The HF term (≈ 0.05–0.1) is added to the RGB f8 (|mean| 3.3) and then normalized by the BN of the tail, so more than 97 % of the tail feature is RGB, and the classifier, already sufficient with g_rgb, has no reason to use the tail → **the redundancy of late fusion (§3-3) is the remaining problem**. This is checked by the region-knockout response of the 1-epoch models (§5.2).

### 5.2 Region Knockout and Prior Swap on the Pilot Checkpoints (30 Videos × 8 Frames per Manipulation)

ΔAUC = intervention − default (frame AUC). Default AUC: IB+wd0 CDF 0.827 / FF++ 0.982, P+wd0 0.813 / 0.982, P+wd5 0.822 / 0.981.

| Pilot | Evaluation | Band knockout | Eyes knockout | Nose knockout | Mouth knockout | Skin knockout | B-R swap | B-U swap |
|---|---|---|---|---|---|---|---|---|
| IB+wd0 | CDF-v2 | +0.0001 | 0.0000 | 0.0000 | 0.0000 | +0.0001 | 0.0000 | +0.0003 |
| IB+wd0 | FF++ 4 types | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0001 |
| P+wd0 | CDF-v2 | 0.0000 | +0.0001 | 0.0000 | −0.0005 | +0.0003 | −0.0004 | **−0.0043** |
| P+wd0 | FF++ 4 types | 0.0000 | 0.0000 | +0.0001 | +0.0001 | 0.0000 | 0.0000 | −0.0003 |
| P+wd0 | FSh | +0.0001 | −0.0002 | −0.0002 | −0.0003 | −0.0006 | −0.0001 | +0.0013 |
| P+wd5 | CDF-v2 | −0.0001 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | −0.0001 |

How to read: nonzero responses appear only with the P gate + wd0 (uniform prior swap −0.004, mouth knockout −0.0005), but their size is at the noise level. The HF path is "alive but barely used by the classifier", which agrees with the diagnosis of §5.1 (iii) (in late fusion, the RGB f8 overwhelms the HF term). These are 1-epoch results, so the effect may still grow at 10 epochs, but 54 runs cannot be staked on a structurally suppressed path. We therefore added pilot P0-9b (§5.3) with a corrected fusion scheme.

### 5.3 Fusion Fix F1 Pilot (P0-9b, 18:10–)

F1: the tail receives **only the HF term** instead of f8 + HF term (`model.fusion: hf_only`). The BN of the tail scales the HF term to unit variance, so it is not buried under RGB, and the classifier receives the concatenation [g_rgb (1,792), t_HF (128)] and can weight the HF evidence separately. The region gate, φ_k, and MIL losses are unchanged, and the meaning of knockout (removing the HF evidence of region k) is also the same. Comparison: P+wd0+F1 (C13 form) and no gate+wd0+F1 (C2 form; reference for the stand-alone contribution of the HF stream).

Results (18:10–18:28, 1 epoch):

| Pilot | Gate G | φ_k / tail |w| | val AUC | FF++ / FSh / CDF-v2 | Full HF knockout ΔAUC (CDF / FSh) | Uniform prior swap ΔAUC (CDF / FF++ / FSh) | Max region knockout |ΔAUC| |
|---|---|---|---|---|---|---|---|
| P+wd0+F1 (new C13 form) | 0.074 | 0.066 / 0.020 (kept) | 0.9825 | 0.981 / 0.635 / 0.741 | – | **−0.020** / −0.001 / +0.005 | 0.002 (mouth, CDF) |
| No gate+wd0+F1 (C2 form) | – | – / 0.019 | 0.9790 | 0.979 / 0.626 / 0.737 | **+0.005 / −0.008** | – | – |
| (Comparison) P+wd0, late fusion | 0.074 | 0.067 / 0.020 | 0.9823 | 0.980 / 0.638 / 0.743 | – | −0.004 / 0.000 / +0.001 | 0.0005 |

How to read: with F1, the HF path reaches the output — replacing the prior with a uniform one lowers CDF-v2 by 2 pt (five times the late-fusion value), and switching off the entire HF stream in the C2 form moves CDF by +0.5 pt and FSh by −0.8 pt. At 1 epoch the magnitudes are small and region-wise knockouts are still at the noise level, but the structural suppression is lifted (the 128-dimensional HF descriptor is not redundant with g_rgb). How much the HF path contributes at 10 epochs is now a question for the experiments to answer. Side observation (for hypotheses): that CDF rises when HF is switched off in the C2 form suggests that the HF stream may overfit to FF++ compression traces; whether the region gate reduces this is the content of P4′ (C13 − C23′).

**Pilot verdict**: the HF path survives, learns, and responds only when the three fixes (P gate, F1 fusion, wd_aux 0) are applied together. None of them works alone (IB: gate closure; late fusion: suppression; L2: collapse).

## 6. Options and Recommendation

| Option | Content | Advantages | Disadvantages |
|---|---|---|---|
| **A (recommended)** | G_k = P̃_k (C9′ form of 06) + **F1 fusion (the tail receives only the HF term)** + wd_aux = 0 | The mechanism is open by construction (§5.3) and reaches the output. The rest of 06 — region-wise φ_k, region MIL, HF head — is unchanged. The primary comparisons with C23′ (uniform) = C2 + MIL, C16′ (face), and C14′ (band) ask directly about "the effect of the spatial prior" | Loses the narrative of 06, "pass only where uncertain", and the "f8 + HF" fusion formula (§2.2 and §5.1 show that neither premise holds on FF++) |
| B | Renormalize (1−c) within the image: u = (1−c)/⟨1−c⟩, G_k = P̃_k⊙u | Keeps the IB narrative | When c saturates, u becomes a spiky map concentrated at a few locations (ratio ~10⁴), making training unstable. Requires computation in log space for numerical stability |
| C | Label smoothing (0.1) on the dense CE so that c ≤ 0.95 | Small change | (1−c) ≥ 0.05 is nearly constant → effectively the same as A, with no information |
| D | Make the gate a learned attention (σ(w·f8)) | Standard attention | Loses the core of the pre-registered design, "regions defined by the prior" |
| E | Proceed as is | No change | 54 runs and 68 h would measure a switched-off mechanism (§2.4) |

Details of recommendation A (the configuration files are prepared and will not be run before the decision): (1) `C13.yaml`: `gate: P`, `fusion: hf_only`, `optimizer.weight_decay_aux: 0`. C14, C16, C23, C13L, C17, and C19 inherit. (2) `C02.yaml`: `fusion: hf_only`, `weight_decay_aux: 0`. (3) Keep the old (1−c) form as **C13IB** (gate ablation, confidence gate; 3 seeds; same F1 and wd_aux 0) to report "the IB gate closes" within the main experiment. C09p is identical to the new C13, so C13IB takes its place, keeping 9 conditions and 54 runs in total (`run_tier1.sh` COND_S1 updated). (4) C11′ (inverse gate, Tier 2) is deleted because its premise has collapsed. (5) Add assumption AS8′ to 06 §4.1: "mean gate G is at least 1/3 of the prior mean throughout training, φ_k and tail |w| are at least 1/10 of their initial values, and full HF knockout ΔAUC ≠ 0", and check it with the `[w k]` log and `eval_regions.py` for every run. A run that fails is classified as faulty. (6) Preservation of the faulty run: `runs/S1_C13_FFc23_s0` → `S1_C13IBlate_FFc23_s0` (old form, kept as a record); `S1_C14_FFc23_s0` (partial) deleted; the run_id and condition of the corresponding rows of `results/metrics.csv` relabeled. (7) Resumption: after the safe stage (C05 × 3, C01 LOMO × 12), `scripts/run_tier1.sh all` (skips completed runs) — 36 remaining runs ≈ 45 h (≈ 53 h including oracle logging).

This change is not a selection of conditions after seeing the results (the only observed result is "the mechanism is switched off"); it is an optimization and configuration fix to switch the mechanism on, and it is recorded as a post hoc amendment in 07 §6. The hypotheses, verdict rules, number of seeds, and analysis plan of P1–P4′ do not change.

**User decision required**: ① whether to adopt A (all three fixes) — alternatives are B/E, or the P gate + wd_aux 0 without F1 (§5.2: the HF path is barely used); ② whether to keep the C13IB ablation with 3 seeds (3.4 h; 51 runs without it); ③ resumption — once the decision arrives, `run_tier1.sh all` is appended immediately, even during the safe stage (the GPU becomes idle after the safe stage ends).

## 7. Action Log

| Time | Action |
|---|---|
| 17:16 | First run finished; fault check started (loss, AUC, resources normal) |
| 17:30 | **Fixed the omission of oracle logging**: recommendation 3 of 05 §6 (logging test AUC at 19 checkpoints) had not been enabled at the start. `configs/base.yaml` `oracle_eval: true` (from subsequent runs on; C13 s0 and C14 s0 lack it; cost about +16 min per run) |
| 17:35 | Confirmed no response to knockout or swap → **queue paused** (`run_tier1.sh` and C14 s0 terminated, `ckpt_last` preserved) |
| 17:37 | Started the three pilots P0-9 (§5) |
| 17:4x | `src/train.py`: `weight_decay_aux` parameter group, `[w k]` log, `perf.json` `module_norms` and `gate_mean_last`. The `scripts/run_tier1.sh safe` stage (C05 × 3, C01 LOMO × 12 ≈ 17 h) starts automatically right after the pilots finish |
| 18:10–18:30 | Two P0-9b pilots (F1 fusion) + knockout/swap check of five 1-epoch checkpoints (§5.2–5.3). The safe stage was briefly paused 18:10–18:28 and then resumed (C05 s0 from the start) |
| 18:35 | Prepared the configuration files for the recommended option (`C13.yaml`, `C13IB.yaml`, `C02.yaml`, `run_tier1.sh` COND_S1); not run before the decision |
| 17:4x | Analysis tools completed: `src/interpret.py`, `scripts/eval_regions.py` (knockout, z_k, swap, occlude, cam), `scripts/collect_results.py` (→ `results/summary/`), `scripts/stats_tier1.py` (seed → video hierarchical bootstrap, Holm adjustment), `scripts/eval_all.sh` (queue-yielding batch evaluation). All checked on the two completed runs |

**Next**: user decision → modify the condition files and record in 07 §6 → resume `scripts/run_tier1.sh all` (skips completed runs; 36 remaining runs ≈ 45 h + safe stage 17 h).

## 9. User Decision (2026-10-18 22:40 KST)

"Adopt recommendation A (all three fixes); keep the C13IB ablation with 3 seeds." → Execute (1)–(7) of §6 A as written: preserve and relabel the faulty run, resume `run_tier1.sh all` (starts automatically right after the running S5_C01_LOMO-DF_s0 finishes), and perform the AS8′ check when the new C13 s0 finishes (07 §8).

## 10. Fault Check of the First Corrected C13 Run (AS8′, 2026-10-19 00:34)

S1_C13_FFc23_s0 (23:00–00:21, 10 epochs, 1.35 GPU-h, including oracle logging). Training and evaluation normal (validation frame AUC 0.980–0.984, no divergence or OOM).

| AS8′ item | Criterion | Value | Verdict |
|---|---|---|---|
| Mean gate G | ≥ mean P̃/3 (0.025) | 0.0744 (P gate, constant throughout) | Pass |
| φ_k / tail mean \|w\| | ≥ initial value/10 (0.0067 / 0.0022) | 0.0657 → 0.0700 / 0.0196 → 0.0342 (monotonic increase; classifier 0.013 → 0.064, HF head 0.073 → 0.099) | Pass |
| Full HF knockout ΔAUC (frame) | ≠ 0 | FF++ 0.0000 / FSh +0.0009 / CDF-v2 **−0.0033** | Pass (weak) |

Region-wise knockout and prior swap ΔAUC (frame, full test set): band −0.0019, mouth −0.0019, skin −0.0018, nose −0.0007, eyes −0.0001 (CDF-v2); all ≤ 0.0001 on FF++; B-R swap +0.0002 / B-U swap −0.0026 (CDF-v2). A_val: FF++ 0.983 / FSh 0.632 / CDF-v2 0.721 (video 0.991 / 0.627 / 0.765); CDF-v2 mean over 19 checkpoints 0.751.

**Verdict**: not a fault. The mechanism is on (weights grow, knockout responses are nonzero), and the queue continues. **Observation (interpretation deferred)**: even after 10 epochs, switching off the entire HF path loses only 0.3 pt of AUC on CDF-v2 and close to 0 on FF++. The RGB stream alone almost perfectly solves the training distribution (validation 0.984), so the classifier does not rely heavily on the HF descriptor. This implies that differences in region composition (P2–P4′) may appear small in the primary AUC metric, which makes mechanism analyses such as region knockout, CAM, and z_k, as well as LOMO and cross-dataset comparisons, correspondingly more important. As pre-registered, the conditions are not changed; designs that strengthen the role of HF (e.g., shrinking the RGB global path, enlarging the HF branch) are taken up as a Tier 2 agenda item after Tier 1 ends.

### 10.1 Additional Observation: Discriminative Power of the HF Stream Itself (2026-10-19; check in response to the user question "What if we select only the data that RGB cannot solve, to strengthen the role of HF?")

Checked with the per-head pooled logits of S1_C13_FFc23_s0 (z_rgb: f16 auxiliary head, z_hf: HF head) and the TensorBoard loss terms. For selection or reweighting to have an effect, the HF stream must get right "the samples that RGB gets wrong", but currently the HF stream cannot even fit the training distribution.

| Item | Value | Meaning |
|---|---|---|
| Training loss MIL_HF (the HF head's own loss, λ=1) | 0.76 → 0.42 (25%) → 0.53 (50%) → 0.45 (75%) → 0.34 (end) | Unlike the RGB loss of the same form (MIL_RGB 0.52 → 0.036), it fails to fit the training set (ln 2 = 0.69 is uninformative) |
| HF head alone AUC (frame) | FF++ 0.596 / CDF-v2 0.553 / FSh 0.527 | RGB head 0.983 / 0.721 / 0.631 |
| Upper bound of a post hoc (fitted on test) linear combination of the two heads | FF++ 0.983 (+0.000) / CDF-v2 0.724 (+0.003) / FSh 0.631 (+0.000) | The current HF representation contains virtually no information complementary to RGB |
| HF head AUC on RGB-uncertain frames (bottom 20% of \|z_rgb\|) | FF++ 0.522 / CDF-v2 0.534 / FSh 0.474 | Samples that are hard for RGB are also hard for HF (chance level) |

**Interpretation**: the primary cause of the weak HF path is not "insufficient gradient" but **insufficient representation and capacity** of the HF branch (SRM 9 channels → 4 conv blocks, 32×32×56, 0.28 M for the entire non-backbone part) (it fails to fit the training set even though it receives its own loss with λ=1 on all samples). Therefore, sample selection and reweighting based on RGB difficulty (LfF-style) are a stage-2 measure, and stage 1 of Tier 2 must be securing the stand-alone discriminative power of the HF stream (wider and deeper branch, a small pretrained backbone on the residual input, learnable high-pass filters, MIL temperature). Criteria: HF head alone FF++ val AUC ≥ 0.90, MIL_HF training loss ≤ 0.1. Only after that should fusion-balancing measures (modality dropout, difficulty reweighting, gradient modulation) be validated and the region conditions (C13 vs. C14/C16/C23) rerun. Tier 1 continues without change.

## 8. Change Log

| Date | Content |
|---|---|
| 2026-10-18 18:00 | Draft (§1–§4, §6–§7) |
| 2026-10-18 18:35 | §5.1–5.3 results of five pilots; §6 recommendation finalized as three fixes (P gate, F1 fusion, wd_aux 0); §7 updated |
| 2026-10-18 22:40 | §9 user decision (A adopted, C13IB kept), executed |
| 2026-10-19 00:40 | §10 corrected C13 s0 passes the AS8′ check; observation of weak HF dependence recorded |
