# 06. Design Amendment — From a Boundary-Band Prior to a Multi-Channel Region Prior (Learning Boundary, Organ and Frequency Artifacts Region by Region with the Same Mechanism)

*English translation of the original Korean research note; numbers and section numbering are unchanged.*

- Written: 2026-10-18 10:45 KST · research-designer (re-invoked, partial revision)
- Scope: the prior definition, main model, assumptions, hypotheses, S1 condition table and primary comparisons of `01_research_design.md` (the design document). The rest of 01 (evaluation protocol 02 Step 4, DeepfakeBench recipe, data and splits, ethics, statistical units) remains valid unchanged
- User instruction (paraphrased from the original): "Design the model so that, beyond the boundary, the local and frequency artifacts caused by motion and identity transfer in the eyes, nose, mouth, etc. are learned in the same way as the boundary line."
- Inputs: `04_p0_report.md`, `05_r0_report.md`, `results/p0/p06_tables_c23.md` (P0-6, 10-18 10:40), `results/p0/p01_profile_c23.csv`, P0-3 interim values (28 DF videos, forwarded by the orchestrator; `results/p0/p03_tables_c23.md` did not yet exist at the time of writing), code `src/models/{detector,hf_branch}.py`, `src/data/{priors,dataset,augment}.py` (the region-prior path was already added in commit ae6d819), `scripts/p0_region_residual.py`
- Notation: continues the numbering of 01. Revised items carry a prime ′ (AS1′, C9′, B-T′), and new conditions are numbered from C13. `[n]` is a reference number from 01. [interim] marks values that may change once results arrive; [estimate] marks values computed before measurement

**One-line summary**: Replace the one-channel boundary band P with a **five-channel region-partition prior** built from 81-point landmarks (relocated band, eyes, nose, mouth, skin). The same mechanism — a confidence gate (1−c)⊙P̃_k that admits high-frequency (HF) features per region, trained with an auxiliary loss pooled inside each region — is applied region by region to **both the RGB auxiliary head and the HF auxiliary head**. The new main model is RP-Gate (C13). The region loss takes a multiple-instance learning (MIL) form to reflect that "not every region of a fake video is altered" (NT eye residual 1.0, DF band 1.3). Tier 1 is S1′ 8 conditions × 3 seeds + LOMO 24 = 48 runs, about 60 GPU-h (C1 reuses R0).

## 0. Terms and abbreviations

| Abbreviation / symbol | Expansion | Plain explanation |
|---|---|---|
| prior | prior-information map | A "where to look" spatial map computed from landmarks without learning and fed to the model |
| K, k | number of channels, channel index | Number of prior maps. The default in this amendment is K = 5 |
| H_k | hard region | Binary (0/1) region of channel k. A partition in which channels do not overlap |
| P̃_k | soft prior | H_k blurred with a Gaussian into a [0,1] map. The sum over all channels is at most 1 |
| ↓n | average pooling | The map reduced to n×n (↓32 = gate resolution, ↓16 = RGB auxiliary-head resolution) |
| P^B, P^O, P^F, P^BO | prior sets | Band only (K = 1) / organs + skin (K = 4) / single face channel (K = 1) / band + organs + skin (K = 5, used by RP-Gate) |
| SDF, s | Signed Distance Function | Signed distance (px, negative inside) to the convex-hull contour of the 81 points |
| o, d, σ, r | offset, half-width, blur width, dilation radius | Amount by which the band center is shifted inward / band half-width / edge blur / radius by which organ regions are enlarged |
| B1-8, B1′(o, d) | boundary band | The band of 01 (\|s\| ≤ 8, on the hull) / a relocated band shifted inward toward the actual mask boundary |
| 81-point indices | dlib 81-point landmarks | jaw 0–16, eyebrows 17–26, nose 27–35, eyes 36–47, mouth 48–67, forehead 68–80 |
| LM1, LM1-T, LM2 | landmark sources | 81 points re-detected on the crop / 81 points of the original frame transformed to crop coordinates / MediaPipe |
| c, 1−c | confidence | Per-location maximum class probability of the auxiliary head (confidence) / uncertainty |
| G_k | gate | Gate of channel k, (1−c)⊙P̃_k. Close to 1 only where the location is "uncertain and inside region k" |
| f8, h, φ, φ_k | features and projections | EfficientNet-B4 features at 1/8 resolution (56 channels, 32×32) / output of the SRM high-frequency branch (same size) / shared 1×1 convolution / 1×1 convolution dedicated to region k |
| GAP, tail | Global Average Pooling, fusion tail | Spatial average / two convolution blocks that reduce the fused features (02 §3.2) |
| a, a^F | auxiliary logits | Per-location real/fake logits of the RGB auxiliary head (stride 16) / HF auxiliary head (stride 8) |
| z_k | region-pooled logit | The (fake − real) logit averaged inside region k with weights P̃_k |
| MIL, LME, τ | Multiple-Instance Learning, log-mean-exp, temperature | Learning in which a face (bag) is fake if any of its regions (instances) is fake / a soft maximum between the mean and the maximum / its softness (τ = 1) |
| A3_K, A4′_K, A4′_K^F, A4_K | injection and loss schemes | Region-wise gate / RGB region MIL loss / HF region MIL loss / region-label loss built from masks. Region generalizations of A3, A4′ and A4 in 01 |
| RP-Gate, BP-Gate | Region-Prior / Boundary-Prior Gated detector | Working name of the new main model C13 / the main model of 01, C12 |
| HF, SRM, DCT | High-Frequency, Steganalysis Rich Model, Discrete Cosine Transform | High frequency / three fixed filters that extract fine residuals / 8×8 block frequency transform |
| RGB, CE, BCE | Red-Green-Blue, (Binary) Cross-Entropy | Ordinary color image / cross-entropy loss |
| κ, κ_k | kappa | Log of an HF energy ratio measured on a single image. κ = band/interior (P0-2), κ_k = region k / outer ring. A statistic that tests whether a cue is observable without a paired video |
| ρ_in, ρ_in^mask | residual ratios | Band/interior residual ratio (P0-1) / mask boundary / mask interior residual ratio (P0-3) |
| AUC, A_val, A_oracle | Area Under the ROC Curve | Discriminative power (0.5 = no information) / test value at the epoch with the best FF++ val score (validation selection; used for hypothesis tests) / test value at the best test epoch (oracle selection; for comparison with R0 only, never tested) |
| FF++, c23·c40 | FaceForensics++ | Training set. c23 light compression, c40 heavy compression |
| DF·F2F·FaceSwap·NT·FSh | Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter | The five FF++ manipulations. Identity swap = DF·FaceSwap·FSh; expression reenactment = F2F·NT. FSh is evaluation-only and never used for training |
| CDF-v2, DFDCP, DF40 | Celeb-DF v2, DFDC Preview, DF40 | Cross-dataset evaluation sets (only CDF-v2 is available) |
| FS·FR·EFS | Face Swapping, Face Reenactment, Entire Face Synthesis | DF40 families (face swap / expression reenactment / whole-face generation) |
| LOMO | Leave-One-Manipulation-Out | One manipulation is held out of training and used for evaluation |
| T1 | training data 1 | FF++ c23 real + four fake types (standard) |
| B-T′·B-R′·B-U′ | control priors | Fixed prior built from the mean face shape / prior from a frame of a different video / uniform prior at every location |
| ADDNet | Attention-based Deepfake Detection Network [9] | Prior method that multiplies features by landmark face and organ masks (reproduced as C5) |
| SINet, IB | – [1], Information Blocking | The inspiring paper and its (1−c) information-blocking mechanism |
| CAM | Class Activation Map (Grad-CAM) | Heat map of the evidence behind a decision |
| EAR, MAR | Eye / Mouth Aspect Ratio | Degree to which the eyes or mouth are open (landmark height ÷ width). Used for expression-confusion analysis |
| Dice | Dice coefficient | Overlap of two regions, 2\|A∩B\|/(\|A\|+\|B\|). 1 means identical |
| R0, G0, D1 | – | Baseline reproduction run / its pass decision / rule that fixes venue and scope at the end of Tier 1 (02) |
| M2, M4 | throughput measurements (02 §3.4) | Training memory and speed on real data / loader-only speed |
| v_train, η | – | Training images per second / shared-GPU contention factor (actual time ÷ standalone prediction) |
| GPU-h, GiB, bf16 | – | One GPU for one hour / 2³⁰ bytes / 16-bit mixed precision |
| Holm, CI, MDE, sd | – | Multiple-comparison adjustment / 95% confidence interval / minimum detectable effect / standard deviation |
| pt | percentage point | AUC 0.01 = 1 pt |
| E1–E10 | evidence numbers | Row numbers of the table in §1 |
| P0-6, P0-7a–d, P0-6v, P0-5′, P0-8 | pilots | Measurements made before training. P0-6 = per-region residuals and frequency (done). The others are added by this amendment (§6) |
| S0–S7, S1′, S2′, S5′, Tier | experiment stages, budget bundles | Stages of 01 (S1 injection scheme, S2 prior shape, S3 landmark detector, S5 LOMO, etc.) and their revisions / priority bundles (1 required, 2 extension, 3 optional) |

## 1. Motivation for the amendment — evidence

| # | Evidence | Values | Source | Design implication |
|---|---|---|---|---|
| E1 | Residuals concentrate in the interior rather than the band (AS1 rejected) | ρ_in DF 0.10, FaceSwap 0.11, FSh 0.60, F2F 0.49, NT 0.87. All CIs below 1 | `04_p0_report.md` §2 | The one-channel contour band targets the wrong place |
| E2 | The residual plateau lies 40–80 px inside the hull | DF s∈[−64,−60] 22.2 → [−24,−20] 11.1 → [−4,0] 1.7. FaceSwap 20.0 ([−60,−56]) → 1.1 ([0,4]). F2F max 7.7 ([−52,−48]), NT max 4.9 ([−48,−44]) | `p01_profile_c23.csv` | This is the depth at which the eyes, nose and mouth sit |
| E3 | Per-region residuals (floor removed, gray levels, video median) | eyes/nose/mouth/forehead/cheeks/band/outer = DF 18.5/21.0/21.1/9.0/9.1/1.3/0.5 · F2F 7.5/5.9/14.0/4.8/3.7/2.9/0.7 · FaceSwap 18.3/18.8/12.0/12.6/5.9/1.3/0.5 · NT 1.0/2.9/13.2/0.6/2.5/2.8/1.4 · FSh 13.4/9.0/10.9/9.2/5.6/5.4/2.1 | `p06_tables_c23.md` | The dominant region differs by manipulation, and some regions are unaltered |
| E4 | Ratio to cheeks | NT mouth 5.23, F2F mouth 3.95, FaceSwap nose 3.10 · eyes 2.98, DF nose 2.23 · mouth 2.17 · eyes 1.85, FSh eyes 2.27. Band 0.15–1.15 | `p06_tables_c23.md` | Reenactment = mouth (motion); swap = eyes and nose (identity transfer) |
| E5 | Residual mass relative to area (approximate, regions overlap) | The three organs (13.8% of the crop) hold 38–56% of the residual mass (DF 56, FaceSwap 50, F2F 47, NT 43, FSh 38%). The band (12.4%) holds 3–24% | Computed as residual × area from `p06_tables_c23.md` | Per unit area, organs carry more information than the band |
| E6 | The **sign of per-region HF change is opposite across manipulations** | Excess: FaceSwap mouth DCT +30 · SRM ×1.86, nose ×1.54. F2F nose ×1.32, band ×1.23. Loss: DF mouth ×0.33 · nose ×0.49 · eyes ×0.55, NT mouth ×0.47, FSh eyes ×0.52 · band ×0.54. Cheeks 0.85–0.95. Outer ring ≈ 1.00 for DF·F2F·FaceSwap (NT·FSh 0.66–0.72 reflect global re-encoding) | `p06_tables_c23.md` | A fixed rule such as "more HF means fake" fails. A mapping learned per region is required |
| E7 | The band/interior HF ratio is not a cross-dataset cue | κ-AUC DF 0.81, FaceSwap 0.30, NT 0.51, FSh 0.48, **CDF-v2 0.53** | `04_p0_report.md` §3.2 | Whether the per-region κ_k is observable on CDF-v2 must be measured separately (P0-7b) |
| E8 | The mask boundary lies inside the hull [interim] | 28 DF videos: mask-boundary recall of the current band \|s\| ≤ 8 is 0.39 (d = 16: 0.67); median s of the mask boundary −8 (p10 −35, p90 +7); mask-interior residual is 6.6 times the boundary residual (ρ_in^mask 0.15). The DF mask is a rotated rectangle in the face center (21% of the crop) | P0-3 interim. FaceSwap·F2F·NT due around 13:30 | Keep the band but shift it inward. The boundary is not the main target either |
| E9 | Landmark reliability, non-leakage, per-video information | Prior-only CNN AUC FF++ 0.546, CDF-v2 0.536 (per manipulation DF 0.602, F2F 0.592). Dice(B_8, template) FF++ 0.667, CDF-v2 0.495 | `04_p0_report.md` §4·§5 | Passed with one channel. Organ shape (e.g., mouth opening) raises the leakage risk, so the multi-channel prior is re-tested (AS4′) |
| E10 | Baseline and budget | C1 CDF-v2 A_val 0.704 ± 0.016, FF++ 0.982, FSh 0.609. 1.05–1.46 GPU-h per run. Seed sd 1.6 pt ≈ difference between reruns with the same seed | `05_r0_report.md` | Tier 1 ≤ about 50 runs. Statistical power is insufficient for 1–2 pt differences |

Note: the residual \|fake − real\| cannot separate face content changed by identity swap from synthesis artifacts (04 §2.3). Large eye and nose residuals in swap methods are partly unavoidable. Nevertheless, this is exactly where the "identity-transfer artifacts" of the user instruction are located, and P0-7b (κ_k) separately tests whether they are observable from a single image at test time.

**Conclusion**: Keep the mechanism (prior × (1−c) gate + region-pooled loss) and **generalize the target to a set of regions**. In terms of the options in 04 §6, this path combines (A) band relocation based on P0-3 results with (C) an interior-face prior. The weakness of (C) ("loss of the boundary narrative, weaker differentiation from prior work") is offset by region decomposition, per-region HF mappings and the region MIL loss. (B) B4 (learned boundary prediction) is deferred to Tier 3.

## 2. Revised prior definition (K = 5, region partition)

### 2.1 Channel rules (256² aligned crop, 81 points in crop coordinates)

| k | Channel | Vertex set (81-point indices) | Binary region rule | Dilation r | Hull constraint | Overlap priority | Mean area | Rationale |
|---|---|---|---|---|---|---|---|---|
| 1 | Band B1′ | all of 0–80 (face hull) | \|s − o\| ≤ d. [interim] o = −8, d = 16 → s ∈ [−24, +8] | – | Allowed up to +8 px outside | 4 | about 0.2 [estimate] (B1-8 of 01 is 0.124) | E8, band HF change in F2F·FSh (E6) |
| 2 | Eyes | union of the convex hulls of right eye 36–41 ∪ eyebrow 17–21 and left eye 42–47 ∪ 22–26 | hull → elliptical dilation | 10 px | inside face hull | 3 | 0.071 (same definition as P0-6) | E3·E4 swap methods |
| 3 | Nose | 27–35 | hull → dilation | 10 px | inside face hull | 1 | 0.033 | E4 FaceSwap 3.10 |
| 4 | Mouth | 48–67 | hull → dilation | 10 px | inside face hull | 2 | 0.034 | E4 NT 5.23, F2F 3.95 |
| 5 | Skin (forehead, cheeks, chin) | – | The part inside the hull (s ≤ 0) minus the four regions above | – | inside hull | 5 | about 0.1–0.15 [estimate] | Forehead residual FaceSwap 12.6, DF 9.0 |

- **Overlap handling**: binary regions are assigned in priority order (nose > mouth > eyes > band > skin, smaller regions first) so that they do not overlap. The rule prevents small regions from disappearing in overlaps created by dilation (nose bridge–inner eye, philtrum–upper lip, outer mouth/eyes–band)
- **Smoothing**: P̃_k = G_σ ∗ 1[H_k], σ = 4 px (Gaussian blur). Blurring a non-overlapping partition automatically gives Σ_k P̃_k = G_σ ∗ 1[∪H_k] ≤ 1. The total gate mass therefore has the same scale as the one-channel gate of 01 and allows a fair comparison with the single face channel (C16)
- **Resolution**: the binary partition is drawn at 256² (fillConvexPoly · dilate, about 1 ms [estimate]). It is reduced to 64² by area averaging, then blurred with σ = 1 px (at 64²; 4 px at 256²). The model uses only 32² (gate, HF head) and 16² (RGB auxiliary head), so no information is lost and loader cost drops substantially. The 256² partition is produced offline only, for CAM and occlusion analysis
- **Valid channels**: if the area at 256² is below 512 px (0.8% of the crop), channel k is excluded from the loss for that frame (occlusion, profile view). It is kept in the gate
- **Augmentation**: horizontal flips and rotations apply the same transform to the landmark points, after which the partition is redrawn (point path of `apply_geometry`, implemented in ae6d819). The eye channel is a left–right union and is therefore flip-invariant
- **Landmark source and fallback**: follows the manifest field `lm_source`. LM1 → `lm81.npy`, LM1-T → `lm81_t.npy`, LM2 · B-T → all five channels built from the training-set mean 81 points (`templates/sdf_BT_mean_lm81.npy`) (MediaPipe points have no correspondence to dlib indices). The fallback rate (FF++ 0.37–0.40%, CDF-v2 0.76–1.38%) and the AUC on the fallback subset are reported separately

### 2.2 Band relocation rule (pre-registered)

| Item | Rule |
|---|---|
| Data | Masks from the FF++ **train** split (720 videos × DF·F2F·FaceSwap·NT, 8 frames per video). This avoids fitting the prior on the test split (P0-1–P0-6 used the test split) |
| o | Compute the median s of mask-boundary pixels per manipulation and take the median of the four values (equal weight per manipulation), so that the rectangular DF mask does not dominate |
| d | The smallest value in {8, 12, 16, 24} for which the four-manipulation mean recall of \|s − o\| ≤ d is at least 0.70. If none qualifies, 24 |
| Interim values | From the 28 DF videos only: o = −8, d = 16. Finalized after P0-7c, then fixed and recorded before Tier 1 |
| Sensitivity | The DF-exclusion rule and the original band of 01 (o = 0, d = 8, σ = 4) are compared in S2′ (Tier 2) |

### 2.3 Prior variants and controls per condition

| Name | Definition | Used by | What it separates |
|---|---|---|---|
| P^BO (K = 5) | All of §2.1 | C13 and the C13 family | – |
| P^B (K = 1) | G_σ ∗ 1[\|s − o\| ≤ d] (the full band, organs not removed) | C14 | Is the relocated band alone sufficient? |
| P^O (K = 4) | Eyes, nose, mouth, skin′. Skin′ = inside hull − organs (includes the inner part of the band) | C15 | Additional contribution of the band |
| P^F (K = 1) | Σ_k P̃_k (the whole face region, blurred) | C16 | Is region decomposition needed, or is "look inside the face" enough? |
| B-T′ | P^BO built from the mean 81 points, applied identically to every video | C22 | Are per-video landmarks needed? (AS6′) |
| B-R′ | P^BO built from the landmarks of a frame from another video (random during training, fixed permutation at evaluation) | C20 | Must regions align with the video content (alignment effect)? Leakage control |
| B-U′ | Every channel P̃_k = 1/K (no spatial information) | C23 | The gate reduces to (1−c) alone, equal to C10 of 01, and the region loss reduces to a globally average-pooled CE |

### 2.4 Differences from the current code (ae6d819 `region_prior_stack`)

| Item | Current code | Amendment |
|---|---|---|
| Default channels | band (o = 0), eyes, nose, mouth, interior (s < −8, overlaps organs) | band (o and d per §2.2), eyes, nose, mouth, **skin** (partition) |
| Smoothing | Outward decay (`_soft_from_binary`), no limit on the channel sum (sum reaches 2 where interior and organs overlap) | Blurred partition, sum ≤ 1 |
| Resolution | Five or more distanceTransform calls per sample at 256² | 256² binary partition → 64² + blur |
| LM1-T frames | Reads only `lm81.npy` and falls back to the template on NaN | Uses `lm81_t.npy` |

## 3. Revised model — RP-Gate (C13)

### 3.1 Forward pass

```
input x (256²) → EfficientNet-B4: f8 (56ch, 32²), f16 (160ch, 16²), f32 (1792ch, 8²)
RGB aux head   a   = Conv1×1(f16) → (2ch, 16²);  c = max softmax(a) → bilinear ↑ 32²   (same as 01·02)
HF branch      h   = HF(x)  (3 SRM kernels in fp32 → 4 conv blocks, 56ch, 32²)          (same)
HF aux head    a^F = Conv1×1(h) → (2ch, 32²)                                         [new, 114 parameters]
region gate    G_k = (1 − c) ⊙ P̃_k↓32,  k = 1..K                                    [A3_K]
fusion         f8′ = f8 + Σ_k G_k ⊙ φ_k(h)      (φ_k: per-region 1×1 conv 56→56)      [new]
classifier     ŷ  = Linear([GAP(f32), GAP(tail(f8′))])                              (late fusion, same)
```

With K = 1 the computation is identical to C12 of 01 (φ_1 = the existing φ). Hence C14 (band only) and C16 (single face channel) are special cases of the same code path.

### 3.2 Gate combination — recommendation: (b) per-region HF projection, then sum

| Option | Formula | Extra parameters | Advantages | Disadvantages | Decision |
|---|---|---|---|---|---|
| (a) Shared projection + channel weights | f8 + [(1−c)⊙Σ_k w_k P̃_k] ⊙ φ(h), w = K·softmax(β) | K | w_k can be read directly as region importance | HF features of all regions pass through the same mapping. HF changes whose sign is opposite across regions and manipulations (E6) are mixed in the same direction | Alternative. Tier 2 C21 |
| **(b) Per-region projection, then sum** | f8 + Σ_k G_k ⊙ φ_k(h) | (K−1)·3,192 = 12,768 | HF evidence from the mouth, eyes and nose can be sent to different RGB feature directions (FaceSwap mouth excess vs. DF eye loss). Implemented as a single 1×1 convolution (56 → 56K) + reshape and sum | The scale of φ_k is free, so its weights cannot be read as importance → contribution is measured by region knockout (§6.2) | **Recommended (C13)** |
| (c) Channel concatenation | Conv1×1([G_1⊙h, …, G_K⊙h]) | Same as (b) | – | With a linear 1×1 convolution it is mathematically identical to (b) | Merged into (b) |
| (d) Multiply the SRM input by the prior | HF(x ⊙ P_k) | 0 | – | Artificial edges appear at region borders, so the HF branch learns the prior shape (risk of violating AS4′). It also erases surrounding context | Rejected |

Initialization: all φ_k start with the same values (a copy of the existing φ initialization). The training starting point is then identical to the single-face-channel gate (C16), and any "effect of region decomposition" arises only through training.

### 3.3 Frequency-side design — counterpart of "the same way as the boundary"

| Boundary design (01) | Frequency/region design (06) | Included in |
|---|---|---|
| A3: HF features pass only through (1−c)⊙P | A3_K: HF features pass through (1−c)⊙P̃_k per region and are mapped by a per-region φ_k | C13 |
| A4′: CE on RGB auxiliary logits pooled inside the band | **A4′_K^F**: MIL loss on the HF auxiliary head a^F pooled per region. The HF branch is supervised directly at the region level | C13 |
| κ of P0-2 (band/interior HF ratio) | Region HF statistic tokens: e_{k,j} = log(Σ P̃_k·SRM_j² / Σ P̃_k) − log(same value on the outer ring), 9 SRM channels × K = 45 dimensions → Linear(45 → 32) → concatenated to the classifier input. A learnable κ_k | Tier 2 C24. Only if P0-7b shows a signal on CDF-v2 |
| – | Add a DCT branch | Excluded. In P0-6 the signs of SRM and DCT agree, and this saves memory and compute |

The HF features are convolutional features, not energies (squares), so they can represent both excess and loss. The region MIL loss also assumes no direction.

### 3.4 Loss

```
L = CE(ŷ, y) + λ_aux·CE_dense(a, y) + λ_R·L_MIL(a, P̃↓16, y) + λ_F·L_MIL(a^F, P̃↓32, y),   λ_aux = λ_R = λ_F = 1 (not tuned)

z_k   = Σ_x P̃_k(x)·[a_fake(x) − a_real(x)] / Σ_x P̃_k(x)             (pooled logit of region k)
s     = τ·log( (1/|V|)·Σ_{k∈V} exp(z_k / τ) ),   τ = 1,   V = valid channels     (log-mean-exp)
L_MIL = BCE_with_logits(s, y)
```

| Design choice | Rationale |
|---|---|
| **Regions are combined by MIL (LME)**. Real videos push all z_k down; fake videos mainly push the largest z_k up | E3: the NT eyes (1.0) and the DF·FaceSwap band (1.3) are unaltered. Assigning the video label to every region would force the model to find "fake evidence" in unaltered regions and to learn shortcuts such as global compression traces |
| With K = 1 it is exactly A4′ of 01 | The CE of a weighted mean of two-class logits equals the BCE of the weighted mean of the logit difference. This is a rigorous generalization of "the same way as the boundary" |
| Alternative: per-region CE with the video label (the literal reading of the instruction) | Compared only, as Tier 2 C27 |
| Per-location CE (CE_dense, video label, λ_aux = 1) is kept | The rule of 01·02 that trains c without masks. All gated conditions share it, so the comparison is fair |

### 3.5 Mask supervision (C19, A4_K) — enabled by the arrival of the FF++ masks

```
y_k  = y · 1[ |H_k ∩ M| / |H_k| ≥ 0.5 ]        (region label: a region is fake if the mask covers at least half of it)
m(x) = y · 1[ M↓16(x) ≥ 0.5 ]                  (location label)
L = CE(ŷ, y) + λ_aux·CE_dense(a, m) + λ_R·mean_{k∈V} BCE(z_k, y_k) + λ_F·mean_{k∈V} BCE(z_k^F, y_k)
```

- Only one factor changes: "label source (video label vs. mask)". Masks are not used at test time
- Fake frames whose mask is missing or empty fall back to MIL (§3.4). FSh has no masks but is not used for training
- The DF mask is a rotated rectangle, so its region labels are coarse (skin inside the rectangle is also marked fake). A sensitivity variant that keeps MIL for DF only is placed in Tier 2
- Prerequisite: preprocessing that transforms masks to crop coordinates (reusing the transform from the P0-3 script; train and val, 4 manipulations × 1,000 videos × 32 frames; about 1–2 CPU-h [estimate])

### 3.6 Parameters and memory (relative to measured C12)

| Item | C12 (measured, `03_w0_smoke_report.md`) | C13 [estimate] | Increase |
|---|---|---|---|
| Parameters | 17.82M | 17.83M (φ_k +12,768, HF auxiliary head +114) | +0.07% |
| Activations | – | φ_k output 32×280×32² (bf16) 18 MB; about 0.1 GiB including products, sums and backward pass. Prior tensor 32×5×64² (fp32) 2.6 MB | +0.1–0.25 GiB |
| Peak reserved memory | 5.35 GiB | about 5.5–5.6 GiB | Within the 7.5 GiB allocation cap (about 1.9 GiB headroom) |
| Loader throughput | 859 img/s (8 workers) | Five-channel distanceTransform at 256² would drop it to about 550 img/s, near the threshold (1.5 × v_train ≈ 430–534). With the 64² rule (§2.1), about 800 img/s | Confirmed with M4 |
| GPU-h per run | 1.3–1.6 (05 estimate) | 1.3–1.65 | Additional GPU compute is negligible |
| C5 (ADDNet-style, RGB stream) | – | 17.55M, about 4.8 GiB | Adds only the mask multiplication |

### 3.7 Code changes

| File | Change | Size |
|---|---|---|
| `src/data/priors.py` | `skin` channel, partition priority, partition blur (sum ≤ 1), 64² output, band `offset` and `d` settings, generation of P^F, P^O and B-U′ (1/K) | One function modified |
| `src/data/dataset.py` | LM1-T → `lm81_t.npy`, LM2 → template, return valid-channel flags, mask-crop loading for C19 (`mask_path`), keep the fixed permutation for B-R′ | Small |
| `src/models/detector.py` | Handle prior (B,K,h,w). `fusion: region` → `Conv2d(56, 56K, 1)` + reshape and sum, φ_k initialization copy. Generalize gate modes {P, 1−c, c⊙P, (1−c)⊙P} per channel. Add `hf_head`. `region_mil()` loss (RGB and HF), `label_source: mask` branch. Multi-layer mask multiplication for C5 (reusing the A2 path, normalized by the sum over K channels) | Medium (about 80 lines) |
| `configs/conditions/` | YAML for C2·C5·C9′·C13·C14·C16·C17·C19·C20. The settings for C3·C4·C6·C7·C8·C10·C11·C12 of 01 are archived only | Small |
| Evaluation | `--knockout k` (G_k = 0), region occlusion perturbation (blur or inpainting of H_k), region CAM concentration ratio | Small |
| Pilots | P0-7a (prior-only CNN, K channels), P0-7b (κ_k), P0-7c (mask coverage and band rule), P0-7d (Dice), P0-6v (val pair extraction + P0-6) | 4–5 scripts |

## 4. Revised assumptions, research questions and hypotheses

### 4.1 Assumptions (falsification criteria pre-registered)

| Assumption | Content | Current evidence | Test | Falsification criterion |
|---|---|---|---|---|
| AS1′ Region concentration | Manipulation residuals concentrate more in the dominant organ region of each manipulation than in skin or the band | Holds (E3–E5), but observed post hoc on the test split | P0-6v (reproduction on the val split) | Rejected if, in two or more of the four training manipulations, the lower 95% CI bound of the "maximum organ/cheek residual ratio" is below 1.5 |
| AS2′ Region frequency | Per-region HF differs from real and is observable from a single image (direction-agnostic) | Holds in paired comparison (E6). Single-image case not measured | P0-7b | FF++: weakened if fewer than two of the four training manipulations have a region with \|κ_k-AUC − 0.5\| ≥ 0.10. CDF-v2: if \|AUC − 0.5\| < 0.05 in every region, conclude that "region HF is not a cross-dataset cue", lower the expectation for H2b′ and interpret mainly through the RGB region path |
| AS3′ Region alignment | Landmark organ regions lie inside the actual manipulated region (mask), and B1′ covers the mask boundary | DF only, interim (E8) | P0-7c | If the median mask coverage of a manipulation's dominant region is < 0.5, the organ prior is weakly supported for that manipulation. If B1′ recall is < 0.7, the band channel is interpreted as auxiliary only |
| AS4′ Non-leakage (multi-channel) | The label cannot be predicted from the five-channel prior shape alone | Passed with one channel (E9). Mouth opening and eye shape may leak for reenactment methods | P0-7a | If the upper CI bound of the prior-only CNN frame AUC is ≥ 0.60 (FF++ or CDF-v2), or a per-manipulation point estimate is ≥ 0.65 → switch to a shape-free prior (fixed-size ellipses at region centers) and re-test. **Tier 1 must not start before this passes** |
| AS5′ Survival under compression | The ranking of region residuals is preserved at c40 | Not measured | P0-5′ (P0-6 on c40 pairs) | If the dominant-region/cheek ratio converges to 1 at c40, change the direction of H3a′ to "no improvement" |
| AS6′ Information content | Per-video region priors differ from the mean-shape prior | One-channel band Dice 0.50–0.67 (passed) | P0-7d | If the median organ-region Dice is ≥ 0.90, promote B-T′ (C22) to Tier 1 |
| AS7′ No expression confusion (new) | False positives do not increase when the mouth or eyes of real videos are wide open | Not measured | S7 (real false-positive rate by EAR and MAR quantile) | If, in the top 20% of MAR, the real false-positive rate of C13 exceeds that of C1 by 5 pt or more, report it as a limitation and consider augmentation or regularization |

### 4.2 Research questions (only the target changes relative to 01)

- **RQ1′ (measurement)**: Where among the landmark regions (boundary, eyes, nose, mouth, skin), and how strongly, do manipulation residuals and HF anomalies concentrate, and how does this vary with manipulation family (identity swap vs. expression reenactment) and compression?
- **RQ2′ (method)**: Does applying region-wise confidence gates and a region-pooled (MIL) loss to both the RGB and HF paths improve cross-manipulation and cross-dataset generalization? Is it better than a single boundary channel or a single face channel?
- **RQ3 (robustness)**: Unchanged
- **RQ4′ (mechanism)**: Is the gain the result of the model basing its decisions on each manipulation's dominant region, and is the per-region contribution proportional to the region concentration found in RQ1′?

### 4.3 Hypotheses (reference C1 = R0 reused, training T1, 3 seeds, metric frame AUC A_val)

| ID | Hypothesis | Generalization axis | Comparison | Benchmark | Decision |
|---|---|---|---|---|---|
| H1′ | C13 is non-inferior within the FF++ training distribution | In-distribution | C1 (0.982) | FF++ c23 test, 4 manipulations | Lower bound of the one-sided 95% CI of ΔAUC > −0.5 pt |
| H2a′ | The mean gain over the four LOMO splits is > 0, and the gain on the **NT hold-out is at least +2 pt** (a pre-registration that reverses the "no NT improvement" prediction of 01, because the mouth region can be learned from F2F). Gain on FSh (never seen in any run) > 0 | Cross-manipulation | C1 | LOMO ×4, FSh-test | Condition × hold-out interaction, hierarchical bootstrap CI |
| H2b′ | Target C13 − C1 ≥ +2 pt on CDF-v2. Decision: CI lower bound > 0 | Cross-dataset | C1 (0.704) | CDF-v2 (DFDCP pooled once obtained) | Hierarchical bootstrap (seed → video) |
| H2c′ | On DF40, FS ≈ FR > EFS, and the EFS gain is indistinguishable from 0 (negative control). Revised from "FS > FR" in 01 because FR is expected to rise thanks to the mouth region | Cross-family (Tier 3) | C1 | DF40 | Family × condition interaction |
| H3a′ | The c23 → c40 drop is smaller than for C1. If region HF is erased at c40 (AS5′), the gain shrinks but remains ≥ 0 | Compression robustness | C1, C2 | FF++ c40 | ΔAUC |
| H3b′ | Larger area under the degradation curve on the post-processing grid, and region-gated HF is more robust to noise than ungated HF (C2) | Post-processing robustness | C1, C2 | FF++, CDF-v2 | Same as H3b in 01 |
| H3c′ | Under crop perturbation, per-video prior (C13) > mean-shape prior (C22) ≥ C1 | Geometric robustness | C22, C1 | 6 crop-perturbation conditions | ΔAUC (Tier 2) |
| H4a′ | The CAM concentration ratio on each manipulation's dominant region (pre-specified: DF nose·mouth·eyes, F2F mouth, FaceSwap nose·eyes, NT mouth, FSh eyes) is larger for C13 than for C1 | Mechanism | C1 | FF++ test | Region concentration ratio |
| H4b′ | Turning off the dominant region's gate (G_k = 0) lowers that manipulation's AUC more than turning off other regions. Substituting a B-R′ prior lowers AUC | Mechanism (causal) | – | FF++ test, CDF-v2 | Region-knockout ΔAUC |
| H4c′ | Across (manipulation, region) cells, the rank correlation between region-knockout ΔAUC and the P0-6 region/cheek residual ratio is positive | Dose–response | – | FF++ 5 manipulations × 5 regions | Spearman, bootstrap CI |
| H5 | Unchanged (lightweight track, branch H on hold) | Efficiency | – | – | – |

### 4.4 Pre-registered primary comparisons (redefined)

| No. | Comparison | Question | Counterpart in 01 |
|---|---|---|---|
| P1 | C13 − C1 | Does RP-Gate outperform the baseline? | C12 − C1 |
| P2 | C13 − C14 | Do the organ regions contribute beyond the band? (core of the user instruction) | New |
| P3 | C13 − C16 | Is region decomposition better than a "single face channel"? | New |
| P4 | C13 − C20 (B-R′) | Must regions be aligned with the video content? | Replaces C8 − C10 (prior contribution) |

- **Primary endpoint**: CDF-v2 frame AUC (A_val), 3 seeds, hierarchical bootstrap 95% CI. Holm adjustment over P1–P4 as one family. The "mean over CDF-v2·DFDC·DFDCP" of 01 is replaced by CDF-v2 to match the available data; DFDCP is added to a pooled estimate once obtained
- **Secondary (reported without adjustment)**: the same contrasts on FSh-test and FF++, the checkpoint-averaged AUC over 19 evaluation points (05 recommendation), C13 − C2 (prior and gate vs. HF only), C13 − C9′ (role of confidence), C13 − C17 (region loss), C13 − C5 (ADDNet), C19 − C13 (mask supervision)
- **Power**: seed sd 1.6 pt, CDF-v2 MDE about 3 pt. P2–P4 may remain undecided if the effect is 1–2 pt → if the CI straddles 0, only those two conditions are extended to 5 seeds (+4 runs per comparison, Tier 2 budget)
- **D1 rule** (02, venue and scope decision at the end of Tier 1): replace C12 with C13 and "AS1 passed" with "AS1′ and AS4′ passed"

## 5. Revised condition table

### 5.1 S1′ conditions (training T1, backbone EfficientNet-B4, LM1, 3 seeds)

| ID | Plain explanation | prior | Gate | HF mapping | Region loss RGB / HF | Label | Stream | Purpose of comparison | Tier |
|---|---|---|---|---|---|---|---|---|---|
| C1 | RGB baseline (EfficientNet-B4 only) | – | – | – | – / – | video | RGB | Reference for all comparisons | R0 reused |
| C2 | Plain fusion: HF branch added without a gate | – | G ≡ 1 | φ | – / – | video | RGB+HF | Effect of the HF branch alone | 1 |
| C5 | Organ attention, ADDNet-style: blurred face + eye/nose/mouth maps, summed and multiplied into features at several layers | face + 4 organ maps | – | – | – / – | video | RGB | Closest prior method | 1 |
| **C13** | **RP-Gate**: 5-region gate + per-region HF mapping + region MIL (RGB and HF) | P^BO | (1−c)⊙P̃_k | φ_k | MIL / MIL | video | RGB+HF | – | 1 |
| C14 | Boundary-only (relocated band; successor to C12 of 01) | P^B | (1−c)⊙P | φ | band pooling / band pooling | video | RGB+HF | P2 | 1 |
| C16 | Whole-face mask (single face channel) | P^F | (1−c)⊙P | φ | face pooling / face pooling | video | RGB+HF | P3 | 1 |
| C17 | C13 without region MIL (gate only) | P^BO | (1−c)⊙P̃_k | φ_k | – / – | video | RGB+HF | Contribution of the region loss | 1 |
| C9′ | Pass whenever inside a region (confidence ignored) | P^BO | P̃_k | φ_k | MIL / MIL | video | RGB+HF | Role of confidence c | 1 |
| C20 | B-R′: region prior from another video | B-R′ | (1−c)⊙P̃_k | φ_k | MIL / MIL | video | RGB+HF | P4, leakage control | 1 |
| C19 | C13 + mask-label supervision (A4_K) | P^BO | (1−c)⊙P̃_k | φ_k | region label / region label | mask | RGB+HF | Additional gain from mask supervision | **1, conditional** (§9-6) |
| C15 | Organs + skin only (band removed) | P^O | (1−c)⊙P̃_k | φ_k | MIL / MIL | video | RGB+HF | Additional contribution of the band | 2 |
| C18 | C13 without the HF region loss only | P^BO | (1−c)⊙P̃_k | φ_k | MIL / – | video | RGB+HF | Stand-alone contribution of the frequency region loss | 2 |
| C21 | Shared projection + channel weights w_k (§3.2 (a)) | P^BO | (1−c)⊙Σw_kP̃_k | φ | MIL / MIL | video | RGB+HF | Combination scheme, interpretation of w_k | 2 |
| C11′ | Inverse gate (pass only in confident regions) | P^BO | c⊙P̃_k | φ_k | MIL / MIL | video | RGB+HF | Check of the information-blocking direction | 2 |
| C22 | B-T′: mean-shape prior | B-T′ | (1−c)⊙P̃_k | φ_k | MIL / MIL | video | RGB+HF | AS6′, H3c′ | 2 |
| C23 | B-U′: uniform map (= (1−c) only; absorbs C10 of 01) | B-U′ | (1−c)/K | φ_k | global / global | video | RGB+HF | Presence vs. absence of the prior | 2 |
| C27 | Per-region CE with the video label (instead of MIL) | P^BO | (1−c)⊙P̃_k | φ_k | per-region CE / per-region CE | video | RGB+HF | Justification for choosing MIL | 2 |
| C24 | C13 + region HF statistic tokens | P^BO | (1−c)⊙P̃_k | φ_k | MIL / MIL | video | RGB+HF | Learnable κ_k | 2 (conditional on P0-7b) |
| C26 | C13 + temporal cue (adjacent-frame difference added to the HF input) | P^BO | (1−c)⊙P̃_k | φ_k | MIL / MIL | video | RGB+HF+temporal | Temporal axis of motion | 2 (conditional on P0-8) |

**Why the temporal cue (C26) is excluded from the first round**: for each of the 32 sampled frames, frame t+1 would have to be cropped with the same alignment matrix and stored (about 190k additional FF++ images, about 17 GB of PNG; about 2 CPU-h [estimate], since only decoding and transformation are needed, without detection). The HF branch input would grow from 9 to 18 channels; the GPU memory increase is ≤ +0.05 GiB, but the loader would read two PNGs per sample, roughly halving throughput and requiring 12 or more workers. Above all, the confound between the talking and blinking motion of real videos and manipulation traces (AS7′) is serious, so C26 enters Tier 2 only if P0-8 confirms a signal.

### 5.2 Tier 1 budget (≤ about 50 runs, ≈ 60 h)

GPU-h per run assumed: RGB full 1.25 (measured 1.05–1.46; C5 1.30 including prior loading), RGB+HF full 1.45 (1.3–1.65); LOMO uses 75% of the training data, so RGB 0.97 (0.8–1.15), RGB+HF 1.13 (0.95–1.3).

| Bundle | Conditions | Runs | GPU-h per run | Subtotal GPU-h (range) |
|---|---|---|---|---|
| S1′ | C2 | 3 | 1.40 | 4.2 (3.9–4.8) |
| S1′ | C5 | 3 | 1.30 | 3.9 (3.2–4.4) |
| S1′ | C13, C14, C16, C17, C9′, C20 | 18 | 1.45 | 26.1 (23.4–29.7) |
| S5′ LOMO | C1 × {DF, F2F, FaceSwap, NT} | 12 | 0.97 | 11.6 (9.6–13.8) |
| S5′ LOMO | C13 × the same four | 12 | 1.13 | 13.6 (11.4–15.6) |
| Evaluation | c40 evaluation, P0-7a small CNN | – | – | about 1 |
| **Tier 1 total** | | **48** | | **about 60 (52–69)** |
| Conditional extension | C19 (once masks are ready) | +3 | 1.50 | +4.5 → 51 runs, about 65 h |

- The three C1 seeds reuse the R0 runs as they are (same recipe and evaluation sets, 05 report). There are 48 new runs
- **Execution order**: pass P0-7 → C13 smoke test (M2, M4) → **seed-0 batch** (C13, C14, C16, C2, C20, C17, C9′, C5) → seeds 1 and 2 → LOMO (alternating C13 and C1) → C19. The seed-0 batch is for catching failures; conditions are not changed based on interim results
- **Tier 2 (about 80 runs)**: the remaining 8 S1′ conditions (C15, C18, C21, C11′, C22, C23, C27, C24) × 3 = 24; S2′ prior shape (original band o = 0 · d = 8, o = −16, r ∈ {6, 14}, separate forehead K = 6) 5 × 3 = 15; S3 detector 9; remaining S5′ {C14, C5} × 4 × 3 = 24; C26 3; 5-seed extension up to 8 (+3 if C19 drops out of Tier 1)
- **Tier 3**: S4 backbones, S6 SBI training data, DF40 and DFDCP evaluation (same as 01·02)

### 5.3 Conditions of 01 removed or replaced

| Condition in 01 | Handling | Reason |
|---|---|---|
| C12 (main model of 01: band B1-8 + A3 + A4′) | **Replaced by C14 (relocated band) and C13 (5 regions)**. The original band position is compared in S2′ | AS1 rejected (E1·E2), band position mismatch (E8) |
| C8 (A3 gate only) | Replaced by C17 | Generalized to region gates |
| C9 (P only) | C9′ | Generalized per channel |
| C10 ((1−c) only) | Absorbed into C23 (B-U′) | With a uniform prior the gate equals (1−c) |
| C11 (inverse gate) | C11′, Tier 1 → 2 | Budget. The primary comparison C8 − C11 of 01 is replaced by P4 |
| C6 (band loss only in the RGB stream) | Removed | The effect of the region loss is separated within the same stream by C17 vs. C13 |
| C7 (mask-boundary-weighted segmentation loss) | Replaced by C19 | Using masks as region and location labels fits E8 (mask interior 6.6 times the boundary) |
| C4 (A2, (1 + αP) multiplication) | Removed | With multiple channels it belongs to the same family as C5 (ADDNet-style) |
| C3 (A1, input channel) | Deferred to Tier 3 | Low priority |
| C5 (ADDNet-style) | Tier 2 → **1** | With the move to organ priors it became the closest prior method |
| S2 boundary definitions (B1-4·16·24, B2, B3, B4) | Reorganized into the S2′ prior shapes. B3 (GT boundary oracle) is covered by C19; B4 moves to Tier 3 | A single boundary definition carries less weight |

## 6. Additional pilots and changes to the analysis plan

### 6.1 Additional pilots (before Tier 1, using existing pairs, crops and landmarks)

| ID | Assumption | Method | Decision | Cost | Prerequisite |
|---|---|---|---|---|---|
| P0-7a | AS4′ | Prior-only CNN (input P̃, 5 channels at 64², 4 layers × 32 channels, FF++ train 3 epochs, same rules as P0-4 (c)). Variants: P^O (4 channels), P^F. Per-manipulation AUCs reported as well | §4.1 AS4′ | A few GPU-minutes | None (possible now) |
| P0-7b | AS2′ | Per-region κ_k = log(e_k / e_outer ring), k ∈ {band, eyes, nose, mouth, skin}, DCT and SRM. FF++ test: 140 real vs. 140 per manipulation; CDF-v2: 178 real vs. 340 synthesized | §4.1 AS2′. The CDF-v2 result decides C24 | about 30 CPU-min | None |
| P0-7c | AS3′, band rule | Per-region coverage \|H_k ∩ M\|/\|H_k\| and the s distribution of the mask boundary from train-split masks → finalize o and d of §2.2 | §2.2, §4.1 AS3′ | about 1 CPU-h | All four mask sets received |
| P0-7d | AS6′ | Dice between per-video organ regions and mean-shape organ regions (FF++ test, CDF-v2) | If median Dice ≥ 0.90, promote C22 to Tier 1 | A few CPU-minutes | None |
| P0-6v | AS1′ reproduction | Extract pairs for the 70 val IDs and repeat P0-6 (to move away from post hoc observation on the test split) | §4.1 AS1′ | about 30 CPU-min | None |
| P0-5′ | AS5′ | Repeat P0-6 on c40 pairs (`scripts/run_p0.sh c40`) | §4.1 AS5′ | about 20 CPU-min | None |
| P0-8 (optional) | Temporal cue | For 140 test IDs × 6 videos × 8 positions, crop frames t and t+1 with the same matrix; real-vs-fake AUC of per-region \|Y_{t+1} − Y_t\| and per-region landmark jitter | If any region reaches AUC ≥ 0.65 (FF++), add C26 to Tier 2 | about 40 CPU-min | None |

### 6.2 Changes to the analysis plan

| Analysis | 01 | 06 |
|---|---|---|
| Contribution decomposition | Band CAM concentration ratio, band occlusion | (1) **Region knockout**: ΔAUC with G_k = 0 at test time (the model's dependence on each region). (2) **Region occlusion**: blur or inpaint H_k in RGB (both C1 and C13; intervention on content). (3) Per-region CAM concentration ratio = (share of CAM inside H_k) ÷ (area share of H_k). (4) AUC from the region-pooled logit z_k alone. (5) Frequency of the region with the largest z_k in fake videos |
| Per-manipulation interpretation | – | Compare the manipulation × region matrix (region-knockout ΔAUC) with the P0-6 region/cheek residual-ratio matrix: Spearman + video-level permutation test (H4c′). Expected correspondence: NT·F2F → mouth, FaceSwap → nose and eyes, DF → organs overall, FSh → eyes |
| LOMO interpretation | Condition × hold-out interaction | Same, plus whether the ΔAUC from knocking out the hold-out manipulation's dominant region is smaller than for trained manipulations (whether learned regions transfer to the new manipulation) |
| Weight interpretation | – | The φ_k of C13 have free scale, so their weights are not read as importance. Region importance is claimed only through knockout ΔAUC. The w_k of C21 are reported as auxiliary, with across-seed CIs |
| Expression confusion (AS7′) | – | Compare the real-video false-positive rate across MAR and EAR quintiles (C1 vs. C13). Logistic regression: false positive ~ MAR + EAR + face rotation angle + condition |
| Primary comparisons and multiplicity | C12−C1, C12−C5, C8−C11, C8−C10 | P1–P4 (§4.4), Holm |
| Statistical units and methods | Video-cluster bootstrap, hierarchical bootstrap | Unchanged |

## 7. Risks and limitations

| Risk | Description | Mitigation |
|---|---|---|
| Collapse of the region prior when landmarks fail | Organ regions are small (nose 0.033), so an error of a few px misses the target. The risk is high for profile views, occlusion, glasses, and small faces in CDF-v2 (enlarged by an alignment scale of 1.58) | Fallback ladder (§2.1) and fallback-subset AUC; evaluation with forced failures of 10% and 30% in S3 (organ prior replaced by the template); valid-channel rule |
| Confusion between expression change and manipulation | Reenactment cues concentrate in the mouth, but the mouth of real videos also moves constantly while talking. HF from teeth and tongue inside the mouth may be mistaken for fake evidence | AS7′ analysis; temporal cue excluded from the first round (C26 conditional) |
| AS4′ leakage | If the organ landmark shape of manipulated videos (mouth opening, eye size) differs from real ones, the label leaks through the prior alone. Even with one channel, DF 0.602 and F2F 0.592 | No Tier 1 before P0-7a passes; B-R′ (C20) control; shape-free prior on failure |
| Rectangular DF masks | The DF mask is a rotated rectangle, not the actual blending boundary. It pulls the band rule and coarsens the mask region labels (C19) and CAM–mask metrics | Median with equal weight per manipulation (§2.2), DF-exclusion sensitivity, DF reported separately in mask-based mechanism metrics |
| Overfitting (design stage) | Region definitions were chosen after looking at FF++ test pairs (P0-6). A prior fitted to the four FF++ manipulations may not fit CDF-v2 (color transfer, improved masks) | P0-6v (val) reproduction; prior shape, λ, τ, r and σ fixed before Tier 1 and not tuned; CDF-v2 as the primary endpoint |
| Overfitting (model) | With three auxiliary losses (per-location CE, RGB MIL, HF MIL), the model may fit FF++ cues more strongly | λ fixed (1); loss contributions separated by C17 and C18; late-epoch decline compared on the 19-point trajectory (05 §3) |
| Scope of interpretability claims | Residuals mix identity content and artifacts. Region-knockout ΔAUC means "the model depends on that region", not "the artifact is in that region". The gate map is a designed input, not an explanation | Claims go only as far as "agreement between per-region dependence and measured residual concentration (H4c′)". Claims about artifact location are limited to what the masks (P0-7c) and single-image statistics (P0-7b) support |
| Overlap with prior work | Landmark organ priors are already used by ADDNet [9], FCG [15], LAMM-ViT [16], LGMamba [17], DFA [19], LAKAN [20] and SLADD [8]. The differentiation 01 claimed ("a contour band rather than organs") disappears | Shift the differentiation to (i) fusion in which confidence × region prior sets the admissible range of HF evidence per region, (ii) training with a mask-free region MIL loss on both RGB and HF, and (iii) per-manipulation region and frequency measurements with dose–response (H4c′). Place C5 (ADDNet) in Tier 1. Precedents for "region MIL" were not searched in this write-up → the survey needs to be extended |
| Statistical power | Seed sd of 1.6 pt arises mainly from nondeterminism, and the single CDF-v2 MDE is about 3 pt. P2–P4 may fail to resolve small differences | 5-seed extension rule (§4.4); FSh and the 19-point average reported as secondary |
| Budget | Shared-GPU contention (η 1.7–2.4) may push Tier 1 beyond 60 h | Adjust the order of C19 and C9′ according to progress after the seed-0 batch; update daily with `update_budget.py` |

## 8. Change log relative to design document 01

| Item | 01 (2026-10-16/17) | 06 (2026-10-18) | Rationale |
|---|---|---|---|
| Title and model name | BP-Gate (boundary-prior gate) | RP-Gate (region-prior gate). Working English title: *Where to Look, Region by Region: Landmark Region Priors with Confidence-Gated High-Frequency Fusion for Generalizable Face Forgery Detection* | User instruction, E1–E6 |
| prior | One-channel band P = exp(−s²/2σ²), \|s\| ≤ 8, σ = 4 | Five-channel region partition (B1′, eyes, nose, mouth, skin), partition blur σ = 4, sum ≤ 1 | E3–E5 |
| Band position | On the hull (o = 0) | Inward, relative to the mask boundary (interim o = −8, d = 16, finalized with train masks) | E8 |
| Gate | G = (1−c)⊙P, shared φ | G_k = (1−c)⊙P̃_k, sum of per-region φ_k | E6 |
| Loss | CE + λ_aux per-location CE + λ_B band-pooled CE (A4′) | + RGB region MIL (A4′_K) + HF region MIL (A4′_K^F) | User instruction, E3 |
| Use of masks | A4 (C7), Tier 2, RGB stream | C19 (main model + region and location labels), Tier 1 conditional | Arrival of masks, E8 |
| Assumptions | AS1–AS6 | AS1′–AS6′ + new AS7′ (no expression confusion) | E1–E9 |
| Hypotheses | H2a: no NT hold-out improvement (negative control) | H2a′: NT hold-out at least +2 pt (mouth region) | E4 |
| Primary comparisons | C12−C1, C12−C5, C8−C11, C8−C10 | C13−C1, C13−C14, C13−C16, C13−C20 | §4.4 |
| Primary endpoint | Mean over CDF-v2·DFDC·DFDCP | CDF-v2 (DFDCP pooled once obtained) | Available data |
| S1 | C1–C12, 8 core conditions in Tier 1 | S1′ Tier 1, 8 conditions (C2, C5, C13, C14, C16, C17, C9′, C20) + conditional C19; 9 conditions in Tier 2 | §5 |
| Tier 1 | S1 24 + S5 24 = 48 runs | S1′ 24 + S5′ 24 = 48 runs (C1 reuses R0), about 60 h | 05 budget |
| Pilots | P0-1 – P0-5 | + P0-6 (done), P0-7a–d, P0-6v, P0-5′, P0-8 | §6.1 |
| Mechanism analysis | Band CAM, band occlusion, prior substitution | Region knockout, region occlusion, region CAM, manipulation × region matrix | §6.2 |
| Temporal cue | None | Excluded from the first round; Tier 2 C26 (conditional on P0-8) | Budget, AS7′ |
| Closest prior work | LAA-Net | LAA-Net + ADDNet | §7 |
| Branch G | Open | Resolved if this amendment is adopted ((A)+(C) extended, (B) in Tier 3, (D) kept as path (C) of D1) | 04 §6 |
| Unchanged | – | Evaluation protocol (02 Step 4), DeepfakeBench recipe (Adam 2e-4, 10 epochs, batch 32, bf16), data and splits, ethics, statistical units, H3b, H5 | – |

## 9. Items requiring user confirmation

> **2026-10-18 user decision**: all 12 items adopted as recommended (07 §7). The band uses the P0-7c finalized values (o, d) = (−4, 12). The prior shape follows the AS4′ result: template regions (07 §1).
> **2026-10-18 22:40 mechanism revision (08, user decision 07 §8)**: in the first runs, the (1−c)⊙P̃_k gate of §3 closed (c → 1 on FF++ train), the late "f8 + HF" fusion buried the HF term, and Adam's coupled L2 drove φ_k and tail to zero. C13 was changed to G_k = P̃_k (C9′ type) + tail (HF term only) + L2 of 0 outside the backbone, and the (1−c) form remains as the confidence-gate ablation C13IB. C11′ (inverse gate) was removed. AS8′ is added to §4.1 (mean gate G ≥ mean P̃ / 3, \|w\| of φ_k and tail ≥ initial value / 10, ΔAUC of full HF knockout ≠ 0).

1. **Adopt the amendment and resolve branch G**: change the main model from C12 (band) to C13 (5-region RP-Gate). This path extends (A)+(C) of 04 §6; (B) B4 goes to Tier 3, and (D), the measurement paper, remains as path (C) of D1. [Recommended: adopt]
2. **Channel set**: K = 5 {band, eyes, nose, mouth, skin}. Alternatives are K = 6 (forehead separated from skin; FaceSwap forehead 12.6) or K = 4 (band excluded). [Recommended: K = 5, with K = 6 in S2′]
3. **Band relocation rule** (§2.2): train-split masks, median o with equal weight per manipulation, smallest d exceeding 0.70 recall. If mask processing is not finished by the start of Tier 1, may we start with the interim values (o = −8, d = 16)? [Recommended: approve the rule; allow starting with interim values, with a record]
4. **Gate combination**: sum of per-region projections φ_k (recommended) vs. shared projection + w_k (easier to interpret but cannot capture per-region differences in frequency sign)
5. **Form of the region loss**: MIL (log-mean-exp, τ = 1, recommended) vs. per-region CE with the video label as literally stated in the instruction (compared as C27 in Tier 2)
6. **Mask supervision C19**: keep it as a conditional Tier 1 extension (+3 runs, about +4.5 h, total 51 runs and about 65 h), or defer it to the top of Tier 2? [Recommended: conditional extension]
7. **Tier 1 composition** (48 runs, about 60 h): C5 (ADDNet) and C9′ in Tier 1; C11′, C15, C18, C21, C22 (B-T′) and C23 (B-U′) in Tier 2. [Recommended: approve]
8. **Temporal cue**: the first round is frame-level; C26 enters Tier 2 only if P0-8 exceeds its criterion. [Recommended: approve]
9. **Primary comparisons and endpoint**: P1–P4, CDF-v2 frame AUC (A_val), Holm. Secondary: FSh and the 19-point average. To be finalized together with the pending decision of the 05 report (keep A_val + trajectory average as auxiliary)
10. **Approval of pilot runs**: P0-7a–d, P0-6v, P0-5′ (mostly CPU; only P0-7a uses a few GPU-minutes), optional P0-8. Includes the rule to switch to a shape-free prior and re-test if AS4′ fails
11. **Substitution in the D1 rule**: C12 → C13, "AS1 passed" → "AS1′ and AS4′ passed"
12. **Prior decisions (pending)**: handling of G0 from 05 (satisfied by explaining and recording the difference) and completion of the download of all four mask sets (as of 10:45, DF 375/1,000, others 0). These are prerequisites for starting Tier 1

## 10. Summary for the team

- **Experiment manager**: code changes in §3.7 (especially partition, blur and 64² in `priors.py`, and the LM1-T path in `dataset.py`), pilots in §6.1, execution order in §5.2 and the C13 smoke test (M2 reserved ≤ 7.0 GiB, M4 ≥ 1.5 × v_train). The remaining P0-3 results (around 13:30) serve only as a reference for the §2.2 rule; the prior is not finalized with test-split values
- **Statistical analyst**: P1–P4 and Holm in §4.4, manipulation × region matrix comparison (H4c′), AS7′ regression, 5-seed extension rule
- **Paper writer**: change the narrative from "the boundary" to "where to look, region by region". Related Work 2.3 (landmark priors) becomes the direct-comparison section, and a paragraph on the difference from ADDNet is needed
- **Literature surveyor**: search for precedents of region-level MIL and per-region HF gating (§7, overlap with prior work)
