# 07. Protocol Amendment: Incorporating Design Amendment 06 (RP-Gate) and Pilot Results P0-6 and P0-7

*English translation of the original Korean research note; numbers and section numbering are unchanged.*

- Written: 2026-10-18 12:00 KST (experiment-manager role) · Scope: `02_experiment_protocol.md` Step 3 (model, conditions, budget), measurement-instrument table (P0), gate G1, rule D1 · Basis: `06_design_amendment.md`, `results/p0/p06_*`, `p07a_*`, `p07b_*`, `p07c_*`, `p07d_*`, `p03_*`
- Notation: the numbering scheme of 06. The processing of the four mask types (P0-3, P0-7c) was completed at 10-18 15:40 and is included here. All numbers in this document are copied from the outputs in `results/p0/`. Mask-related files are distinguished by the suffix `_t1` (mask ≠ 0, final) or `_t127` (pre-registered >127, discarded).

**One-line summary**: Among the assumptions of 06, AS1′ (region concentration), AS2′ (regional high frequency), and AS5′ (survival under compression) held in the pilots. AS6′ (Dice) showed that "the organ regions are nearly identical to the mean shape (Dice 0.91–0.95)", so, as the rule prescribes, **the template region prior is promoted to Tier 1**. AS4′ (no leakage) failed the pre-registered criterion: the prior built from per-frame landmarks **leaks weakly in every variant** (prior-only CNN FF++ AUC 0.57–0.60, upper CI bound 0.61–0.64). Taken together, the cleanest choice is **to define the prior of RP-Gate (C13) as a template region layout on the aligned crop (B-T′), and to move the per-frame landmark correction to the ablation C13-L** (zero leakage; information loss of 5–9% in terms of Dice). The number of runs is 9 S1′ conditions × 3 seeds + 24 LOMO = 51 runs (about 64 h), plus 3 conditional runs for C19. **Results of processing the four mask types (P0-3, P0-7c, §1.1)**: in FF++ (FaceForensics++), only the DF masks are binary; the F2F and NT masks are 3D face renders (shaded), and the FaceSwap masks are the source-face texture. We therefore replaced the pre-registered ">127 binarization" with "nonzero pixels" for the measurements (declared as a deviation from the measurement protocol). As a result, AS3′ holds (organ regions covered 0.85–1.00), the band rule is fixed at **o = −4, d = 12 (s ∈ [−16, 8])**, and the masks confirm that the residuals concentrate **inside the mask** rather than at the actual blending boundary (boundary/interior ratio 0.14–0.71), which supports the region design of 06. Gate G1′ is passed (subject to the decision in §5).

## 0. Terminology (only additions to 06 §0)

| Term | Meaning |
|---|---|
| Prior shape | Where the region shape comes from. `landmark` = the 81-point shape of the frame as is; `free` = the region shapes of the mean face (template), moved by the frame's similarity transform (position, scale, rotation) and organ centers; `centres` = the template pose kept as is, with only the organ centers moved; `template` (B-T′) = the same template regions for every frame |
| Prior-only CNN | A small CNN that receives only the prior map, without the image. The amount by which its AUC exceeds 0.5 measures how much label information leaks into the prior shape (AS4′ test) |
| C13-L | Same as C13, but with the `free` (per-frame) prior shape; an ablation (per-frame landmarks, C13L) |
| Region/cheek residual ratio | Mean residual in an organ region ÷ mean residual in the cheek/jaw region. A value of 1.5 or more means that manipulation concentrates in that region (AS1′) |
| κ_k-AUC | The AUC of separating real from fake by the high-frequency ratio κ_k of region k measured on a single image. The farther from 0.5, the stronger the single-image cue (AS2′) |

## 1. Summary of Pilot Results (Gate G1′ Before Starting Tier 1)

| Assumption | Pilot | Result | Pre-registered criterion | Verdict |
|---|---|---|---|---|
| AS1′ region concentration | P0-6 (test, 700 pairs), **P0-6v (val, 140 IDs)** | Main region/cheek residual ratio — test: DF nose 2.2, mouth 2.2; F2F mouth 4.0; FaceSwap nose 3.1, eyes 3.0; NT mouth 5.2; val: DF 2.2, F2F 4.0 (for FaceSwap and NT see the table `p06_tables_c23val.md`) | Rejected if the lower CI bound of the maximum ratio is < 1.5 in two or more of the four manipulations | **Holds** (reproduced on val) |
| AS5′ survival under compression | P0-5′ (c40, 98 IDs) | c40: DF 2.1, F2F 4.3, FaceSwap 3.2, NT 5.9. However, the high-frequency excess in the FaceSwap mouth (c23 SRM ×1.86) vanishes at c40 (×1.06) | If the ratio converges to 1, H3a′ is downgraded | **Holds** (spatial residual); the frequency cue is fragile under compression |
| AS2′ regional high frequency (single image) | P0-7b | κ_k-AUC (SRM/DCT): DF mouth 0.23/0.21 (loss direction), FaceSwap mouth 0.67/0.75 (excess), F2F band 0.59/0.67, NT mouth 0.38/0.37; **CDF-v2 maximum \|AUC−0.5\| = 0.065** (band DCT 0.56) | Weakened if fewer than 2 of the 4 FF++ manipulations; not a cross-dataset cue if all CDF values are < 0.05 | **Holds** (FF++ 4/4); CDF-v2 (Celeb-DF v2) is borderline (C24 is low priority in Tier 2) |
| AS6′ information content | P0-7d | Dice between per-image regions and template regions (FF++ test): eyes 0.909, nose 0.947, mouth 0.921, band 0.825, skin 0.722; CDF-v2: 0.873/0.919/0.898/0.720/0.604 | Organ Dice ≥ 0.90 → B-T′ (C22) promoted to Tier 1 | **Rule triggered**: template prior promoted to Tier 1 |
| AS4′ no leakage | P0-7a (prior-only CNN, 3 epochs) | Ladder table below | Upper CI bound < 0.60 (both sets), < 0.65 per manipulation | **All per-frame shapes fail** → switch to the template prior (zero leakage) |
| AS3′ region alignment | P0-7c (train masks, 2,874 videos × 32 frames), P0-3 (test, 558 videos) | Fraction of each organ region covered by the manipulation support (mask ≠ 0) (per-video median): DF eyes 0.85, nose 1.00, mouth 1.00, skin 0.74; F2F and NT eyes 0.99, nose 1.00, mouth 1.00, skin 1.00; FaceSwap eyes 0.98, nose 1.00, mouth 0.89, skin 1.00; band 0.30–0.53 (straddles the mask boundary). Same on the val split | Weakened if the median coverage of the main region is < 0.5 | **Holds** |
| Band relocation (o, d) | P0-7c (train) | Median mask-boundary s per manipulation: DF −10, F2F −2, FaceSwap −6, NT −2 → o = −4; mean recall over the 4 manipulations by d: 8: 0.60, 12: 0.75, 16: 0.85, 24: 0.92 → d = 12 (0.80 excluding DF). The val split also gives (−4, 12) | Rule of 06 §2.2 (smallest d with mean recall ≥ 0.70) | **Fixed: o = −4, d = 12 (s ∈ [−16, 8])** — applied in `C13.yaml` and `C05.yaml` |

**AS4′ ladder** (prior-only CNN frame AUC [video-clustered bootstrap 95% CI], FF++ test, 4 manipulations / CDF-v2; per-manipulation point estimates for DF and F2F):

| Prior shape | Channels | FF++ (4 types) | DF | F2F | CDF-v2 | Verdict |
|---|---|---|---|---|---|---|
| One-channel band of 01 [P_8, SDF] (P0-4, reference) | 2 | 0.546 [0.508, 0.581] | 0.602 | 0.592 | 0.536 | Pass |
| `landmark` BO | 5 | 0.597 [0.558, 0.635] | 0.644 | 0.644 | 0.613 [0.581, 0.645] | Fail |
| `landmark` O (organs + skin) | 4 | 0.597 [0.557, 0.636] | 0.642 | 0.651 | 0.603 [0.569, 0.634] | Fail |
| `landmark` F (one face channel) | 1 | 0.576 [0.536, 0.617] | 0.640 | 0.605 | 0.542 [0.508, 0.578] | Fail (FF++ upper bound) |
| `free` BO (similarity transform + organ centers) | 5 | 0.589 [0.552, 0.624] | 0.658 | 0.602 | 0.557 [0.525, 0.589] | Fail (FF++ upper bound, DF) |
| `free` F (similarity transform only) | 1 | 0.571 [0.533, 0.607] | 0.634 | 0.591 | 0.526 [0.492, 0.563] | Fail (FF++ upper bound) |
| `centres` BO (organ centers only; shape and similarity transform removed) | 5 | 0.584 [0.548, 0.619] | 0.647 | 0.597 | 0.553 [0.521, 0.584] | Fail (FF++ upper bound, DF at the 0.65 boundary) |
| `free` BO, fixed band (−4, 12) | 5 | 0.588 [0.551, 0.625] | 0.657 | 0.601 | 0.559 [0.525, 0.592] | Fail (independent of band width) |
| `template` B-T′ (identical for all frames) | 5 | 0.5 (no information by construction) | – | – | 0.5 | Pass |

Interpretation: the leakage comes not so much from the "shape" of the organs as from **the way the landmark detector responds to manipulated faces** (on DF, the four degrees of freedom of the similarity transform alone give 0.63, and keeping only the organ-center coordinates gives 0.65). That all per-frame variants of the ladder yield nearly the same value (0.57–0.60) indicates that the leakage is carried not by a specific shape component but, in common, by "landmark positions that differ slightly from frame to frame". The aligned crop is already registered by a five-point similarity transform, so the information that the per-frame 81 points add to the template is small (Dice 0.91–0.95), and this small difference correlates with the label. Conditions that use a per-frame prior therefore risk learning the "landmark response" as a shortcut, whereas the template prior carries no such risk. The size of the leakage (AUC 0.59) is small compared with detector performance (0.98) and would not overturn the results, but we follow the pre-registered rule.

### 1.1 Facts Revealed by Processing the Four Mask Types, and a Deviation from the Measurement Protocol (P0-3 · P0-7c)

**What the FF++ "mask" videos actually contain** (verified directly on the original frames, `results/p0/fig/p03_sheet_t1.png`):

| Manipulation | Content of the mask video | Pixel values | Binarization to use as the manipulated region |
|---|---|---|---|
| DF | Autoencoder output rectangle (rotated with the face tilt) | Binary 0 / 255 | Threshold irrelevant |
| F2F, NT | Render (shaded image) of the Face2Face 3D face model. The NT mask is the same file as the F2F mask | Continuous 32–254 (shading) | Nonzero pixels = render support |
| FaceSwap | Grayscale texture of the pasted source face | Median of the maximum 184; 85% of nonzero pixels below 128 | Nonzero pixels |

The pre-registration (02 P0-3) assumed ">127 binarization". This convention fits only DF. On FaceSwap it discards 85% of the manipulation support (mask area 0.07 vs. 0.27), so the boundary scatters into fragments around the organs; on F2F and NT the dark shaded parts are cut off, so the boundary is placed inward at −14. Applying the rule of 06 §2.2 in that state yields o = −16, d = 24 (s ∈ [−40, 8]), and this band shrinks the skin channel of the template partition to 496 px (< 512), creating an **invalid channel**. We therefore **changed the binarization to "mask ≠ 0"** (the same as the mask processing in DeepfakeBench) and repeated all mask measurements. This is a post hoc change to the pre-registered measurement protocol, and we declare it here before Tier 1 training. The discarded >127 outputs are kept with the suffix `_t127`.

**Corrected measurements** (test masks, P0-3, `p03_tables_c23_t1.md`):

| Manipulation | Median mask boundary s (p10 / p90) | Mask–hull IoU | Band recall \|s\| ≤ 8 / ≤ 16 | Rule of 02 P0-3 (≥ 0.7 at d ≤ 16) |
|---|---|---|---|---|
| DF | −10 (−34 / 7) | 0.64 | 0.39 / 0.66 | Not met (the rectangle edges cross the forehead and cheeks) |
| F2F, NT | −2 (−16 / 8) | 0.83 | 0.65 / 0.89 | Met |
| FaceSwap | −6 (−31 / 3) | 0.85 | 0.63 / 0.84 | Met |

s = signed distance to the landmark hull (px, negative = inside); IoU = overlap ratio between the mask and the landmark hull. Recall = fraction of mask-boundary pixels that fall inside the band.

**Residuals concentrate inside the mask, not at the blending boundary** (P0-3 Table D, based on the mask signed distance s_m; ρ_in = boundary (\|s_m\| ≤ 8) residual ÷ interior (s_m < −8) residual, ρ_out = boundary ÷ exterior (8 < s_m ≤ 24)):

| Manipulation | ρ_in [95% CI] | ρ_out [95% CI] | Meaning |
|---|---|---|---|
| DF | 0.14 [0.13, 0.14] | 6.5 [5.7, 7.4] | The whole inside of the rectangle is replaced; the edges are quiet |
| F2F | 0.46 [0.45, 0.48] | 6.3 [5.7, 7.0] | The interior (mouth, nose) is twice the boundary |
| FaceSwap | 0.25 [0.23, 0.28] | 6.1 [5.3, 6.9] | The interior is four times the boundary |
| NT | 0.71 [0.68, 0.75] | 2.4 [2.2, 2.5] | The interior (mouth) is slightly larger than the boundary |

For all four manipulations, ρ_in < 1 (Wilcoxon p < 10⁻¹⁶). That is, the original H1 (01), "the boundary seam is the strongest trace", does not hold even when measured with the real masks; the strongest trace lies **inside the manipulated region (the organs)**. This reconfirms the rejection of AS1 in P0-1 with ground-truth masks and supports the reason why 06 added organ regions to the band. The band remains as "the channel that covers the seam" (84–89% of the F2F, NT, and FaceSwap seams lie within \|s\| ≤ 16).

**Implications for C19 (mask-label supervision)**: measured with the correct support, every organ region is covered ≥ 0.85 for all four manipulations, so the region label y_k becomes almost always 1 on fake frames and is **effectively the same as the video label** (exceptions: DF eyes 0.85 and skin 0.74; band 0.30–0.53). The only remaining information is the 16² location label (DF rectangle vs. face-shaped support). We reinterpret C19 narrowly as a "mask-location supervision" condition and keep it as conditional (+3) with the lowest priority. The labels were regenerated with the mask ≠ 0 criterion (`data/mask_region_labels_{train,val}.csv`, per-video `mask_labels.npz`, recorded as `thr=0`).

**Partition check for the fixed band** (template, 256²): band 10,909 · skin 4,777 · eyes 4,489 · nose 2,184 · mouth 2,008 px; all five channels are valid (≥ 512). AS4′: the template prior is 0.5 by construction. The leakage of the C13-L (per-frame `free`) prior was re-measured with the fixed band (−4, 12): FF++ 0.588 [0.551, 0.625], DF 0.657, CDF-v2 0.559 [0.525, 0.592] — the same as with the band −8/16 (0.589) (`p07a_tables_free_b4_12.md`). The interpretation that the leakage is carried by the per-frame landmarks regardless of band width is maintained.

## 2. Items Changed from Protocol 02

| Item in 02 | Change | Basis |
|---|---|---|
| Step 3.1 prior definition (B1 one-channel band) | Five-channel region partition of 06 §2.1 (band, eyes, nose, mouth, skin), 64² output, partition blur σ = 4. **Default shape = template (B-T′)**; per-frame shape as an ablation | 06, P0-7a, 7d |
| Band position | **o = −4, d = 12 (s ∈ [−16, 8])** — train-mask rule (06 §2.2), based on the mask ≠ 0 support (§1.1). Applied in `C13.yaml` and `C05.yaml`; the other conditions inherit from C13 | P0-7c |
| Step 3.2 model | C13: channel-wise gate (1−c)⊙P̃_k, region-wise HF (high-frequency) projection φ_k (1×1, 56→56K, initialized by copying φ), HF auxiliary head a^F, loss CE + CE_dense + MIL_RGB + MIL_HF (all λ = 1, τ = 1). Implementation `src/models/detector.py` | 06 §3 |
| Step 3.3 condition table (S1) | Replaced by the S1′ table in §3 | 06 §5, §1 |
| Step 3.4 budget | 1.05–1.46 GPU-h per run (measured in R0, under contention); C13 smoke test: 5.37 GiB reserved, 344 img/s, loader 763 img/s. Tier 1, 51 runs ≈ 64 h (+3 runs for C19) | 05, smoke test |
| Measurement-instrument table P0 | Added P0-6, P0-6v, P0-5′, P0-7a–d (§1); P0-3 downgraded to "band reference". **Mask binarization in P0-3 and P0-7c changed from >127 to ≠ 0** (§1.1, declared as a post hoc change) | 06 §6, §1.1 |
| Gate G1 | G1′ = AS1′ holds ∧ AS4′ passes (for the prior used) ∧ P0-7c band fixed. Current status: AS1′ ✓, AS4′ ✓ (template prior), AS3′ ✓, band ✓ (−4/12) → **G1′ passed** (subject to the user decision in §5) | 06 §4.1 |
| Rule D1 | C12 → C13, "AS1 passed" → "AS1′ and AS4′ passed" (06 §9-11) | 06 |
| Evaluation metrics | Keep A_val, plus the mean AUC over 19 checkpoints as an auxiliary metric (recommended in 05); add region-knockout ΔAUC and region CAM concentration ratio (06 §6.2). Region knockout via the evaluation option `--knockout k` (to be implemented) | 05, 06 |
| Landmark fallback ladder | Not needed with the template prior (detection failures affect only the alignment stage). Only C13-L, C5, and C20 use LM1 → LM1-T → template | §1 |

## 3. Tier 1 Condition Table (S1′, Training T1, EfficientNet-B4, 3 Seeds)

| ID | Plain description | Prior | Shape | Gate | HF mapping | Region loss | Comparison |
|---|---|---|---|---|---|---|---|
| C1 | RGB baseline | – | – | – | – | – | Reuse R0 |
| C2 | HF branch, no gate (plain fusion) | – | – | 1 | φ | – | Effect of HF alone |
| **C13** | **Detector under study: template-region RP-Gate** | P^BO | template | (1−c)⊙P̃_k | φ_k | MIL/MIL | P1 (vs. C1) |
| C13-L | C13 + per-frame landmark correction (per-frame landmarks) | P^BO | free | (1−c)⊙P̃_k | φ_k | MIL/MIL | Value of per-frame information (= the role of C22 in 06, reversed) |
| C14 | Band only (template; boundary-only) | P^B | template | (1−c)⊙P | φ | Band pooling | P2 (additional contribution of the organs) |
| C16 | One face channel (template; whole-face mask) | P^F | template | (1−c)⊙P | φ | Face pooling | P3 (need for decomposition) |
| C23 | Uniform prior (no spatial information; uniform map) = (1−c) only | B-U′ | – | (1−c)/K | φ_k | Global | P4′ (is the layout needed?; replaces C20 of 06) |
| C17 | C13 with the region loss removed (without region MIL) | P^BO | template | (1−c)⊙P̃_k | φ_k | – | Contribution of the region loss |
| C9′ | Confidence ignored (P̃_k only) | P^BO | template | P̃_k | φ_k | MIL/MIL | Role of the confidence c |
| C5 | ADDNet-style organ attention (face + organ mask multiplication, RGB only) | Face + organs | free | – | – | – | Closest prior method |
| C19 | C13 + mask-label supervision | P^BO | template | (1−c)⊙P̃_k | φ_k | Region labels | Conditional (+3) |
| Moved to Tier 2 | C20 (B-R′, per-frame-specific control), C15, C18, C21, C11′, C27, C24 (weak CDF signal), C26 (conditional on P0-8) | | | | | | |

- Primary comparisons (pre-registered primary comparisons, Holm adjustment): P1 C13−C1, P2 C13−C14, P3 C13−C16, P4′ C13−C23. Secondary: C13−C13-L, C13−C2, C13−C17, C13−C9′, C13−C5, C19−C13
- Number of runs: 9 S1′ conditions (C2, C13, C13-L, C14, C16, C23, C17, C9′, C5) × 3 = 27 + LOMO {C1, C13} × 4 × 3 = 24 → **51 runs ≈ 64 h** (1.25 h/run). C19 +3 runs → 54 runs ≈ 68 h. The +3 relative to the 48 runs of 06 is C13-L (the ablation made necessary by the switch to the template)
- Execution order: `scripts/run_tier1.sh seed0` (9 runs, about 12 h, for fault detection) → `seeds12` → `lomo` → `c19`. Conditions are not changed based on interim results. The budget table is produced by `scripts/update_budget.py` → `results/budget.md`

## 4. Code and Output Status

| Item | Status |
|---|---|
| Region prior (`src/data/priors.py`: `region_prior`, kinds BO/B/O/F/U, shapes landmark/free/centres; template via `boundary: B-T`) | Done, committed |
| Dataset region path (`prior_valid`, LM1-T handling, B-R′, B-U′) | Done |
| Model (`src/models/detector.py`: K-channel gate, φ_k, HF head, MIL/region-label losses, ADDNet mask multiplication) | Done; forward and backward passes verified on CPU for all conditions; K=1 MIL verified to match A4′ |
| Condition YAMLs (C13, C13L, C14, C16, C17, C09p, C20, C19, C05, C15, C18, C21, C11p, C22, C23, C27) | Done |
| C13 smoke test (M2, M4, band −8/16) | 5.37 GiB reserved, 344 img/s, loader 763 img/s, 0.4% wait |
| C13 smoke test (fixed band −4/12, probe 300) | 5.37 GiB reserved (max allocated 5.31), 372 img/s (under contention), loader wait 0.4%, 0 OOM, loss 4.22 → 1.12 (`runs/smoke_M2_C13_b4_12`) |
| C19 mask labels (`data/mask_region_labels_{train,val}.csv`, per-video `mask_labels.npz`, mask ≠ 0 criterion) → dataset loading | Done (commit 15706fb; labels regenerated 10-18 15:37). Note the information-content caveat in §1.1 |
| Evaluation `--knockout`, region CAM, region occlusion | Not implemented (to be written during Tier 1 training) |
| Tier 1 queue `scripts/run_tier1.sh`, budget `scripts/update_budget.py` | Done |

## 5. Items for User Confirmation (in addition to / instead of 06 §9)

1. **Prior shape**: C13 = template regions (recommended; zero leakage; justified by Dice) / alternative = use the `free` per-frame prior as the main model and relax the AS4′ criterion to "point estimate < 0.60, upper CI bound < 0.65" (passes with the current results). If the recommendation is chosen, 06 §9-1, 2, 4, 5, 7, and 10 can be approved as they are
2. **Replace P4 with C20 (B-R′) → C23 (B-U′), switch the role of C22 → C13-L**; approve 51 runs (+3 runs for C19)
3. Start with the **fixed values (o, d) = (−4, 12)** for the band (no provisional values needed). Agree to record, as a post hoc change, the deviation from the measurement protocol in which the mask binarization of P0-3 and P0-7c was changed from the pre-registered >127 to ≠ 0 (§1.1)
4. Order the start of Tier 1 together with the decisions of 05 (handling of G0, keeping A_val for checkpoint selection)
5. **Handling of C19**: since the region labels become nearly identical to the video labels (§1.1), either reinterpret it narrowly as a "mask-location supervision" condition and keep it as conditional +3 runs with the lowest priority (recommended), or exclude it from Tier 1

## 7. User Decision (2026-10-18 16:06 KST)

User instruction: "Please proceed as recommended." → The 5 items of §5 and the 12 items of 06 §9 are finalized as recommended.

| Item | Decision |
|---|---|
| 1. Prior shape | C13 = template regions on the aligned crop (B-T′, zero leakage). Per-frame landmark correction as the ablation C13-L (`free`) |
| 2. Condition set | C20 (B-R′) → C23 (B-U′) replaces P4′; C22 is identical to C13 and is therefore dropped (its role is taken by C13-L). 9 S1′ conditions × 3 seeds + 24 LOMO = 51 runs; C19 +3 runs = 54 runs (about 68 h) |
| 3. Band and measurement protocol | Start with the fixed band (o, d) = (−4, 12), s ∈ [−16, 8]. Record the change of the P0-3 and P0-7c mask binarization from >127 to ≠ 0 as a post hoc change (§1.1) |
| 4. G0, selection rule, start | G0 is satisfied by "explaining and recording the excess over the upper bound" (05 §6 amendment 1, one-sided verdict statement). Checkpoint selection keeps A_val, with the mean AUC over 19 checkpoints reported as an auxiliary metric. Start Tier 1 |
| 5. C19 | Interpreted as a "mask-location supervision" condition; kept as conditional +3 runs with the lowest priority |
| 12 items of 06 §9 | All as recommended: adopt the amendment and resolve branch G, K = 5, approve the band rule, sum over φ_k, MIL (τ = 1), and the recommendations of §9-6 to 12 |

Start: `scripts/run_tier1.sh all` (started 2026-10-18 16:06) — order: seed 0 batch (9 runs) → seeds 1 and 2 (18 runs) → LOMO (24 runs) → C19 (3 runs). Queue log `logs/tier1_queue.log`, per-run logs `logs/S1_*.log` and `logs/S5_*.log`, results `runs/{run_id}/` and `results/metrics.csv`, budget `results/budget.md`. As pre-registered, conditions are not changed after looking at interim results. When the first run (S1_C13_FFc23_s0) finishes, only a fault check is performed.

## 6. Change Log

| Date | Change | Basis |
|---|---|---|
| 2026-10-18 | Incorporated 06: five-channel region prior, C13 model, S1′ condition table, budget, additional pilots | User instruction, 06 |
| 2026-10-18 | AS4′ failed → C13 prior switched to template regions, per-frame version as C13-L; C20 → C23, C22 → C13-L | P0-7a ladder, P0-7d |
| 2026-10-18 15:40 | Processing of the four mask types: deviation from the binarization protocol (>127 → ≠ 0), AS3′ holds, band fixed at (−4, 12), residuals inside the mask (AS1 rejection reconfirmed), C19 labels regenerated and narrowly reinterpreted, `centres` row added to the ladder | P0-3 `p03_*_c23_t1`, P0-7c `p07c_*_t1`, P0-7a `_centres` |
| 2026-10-18 | User decision: 5 items of §5 and 12 items of 06 §9 finalized as recommended; Tier 1 started (§7) | User instruction |
| 2026-10-18 17:35 | **First-run fault (08)**: (1−c) gate closure + Adam coupled L2 drove the φ_k and tail weights to 0 → HF path inactive. Queue stopped; five pilots P0-9/9b | 08 §2–§5 |
| 2026-10-18 17:30 | Oracle logging (test AUC at 19 checkpoints) had been omitted at the start → `base.yaml` `oracle_eval: true` (except S1_C13IBlate_s0; about +16 min per run) | 05 §6 recommendation 3, 08 §7 |
| 2026-10-19 00:40 | Corrected C13 s0 passes AS8′ (08 §10): G 0.074, φ_k and tail grow, full HF knockout ΔAUC on CDF −0.003. Queue continues. Interpretation of the observation that the HF dependence is weak is deferred (Tier 2 agenda item) | 08 §10 |
| 2026-10-19 | Check of the discriminative power of the HF stream itself (08 §10.1): MIL_HF training loss stays at 0.34; HF head alone AUC FF++ 0.596, CDF 0.553; upper bound of post hoc combination +0.003 → the primary cause of the weak HF is insufficient representation and capacity. Sample selection and reweighting recorded as stage 2 of Tier 2. No change to Tier 1 | 08 §10.1 |
| 2026-10-21 07:48 | Fault fix 2: all three seeds of C19 (mask-label supervision) failed 12 times each at the first iteration because of a device mismatch (mask_dense remained on the CPU) (01:44–07:40, no checkpoints). Moved region_label, mask_dense, and prior_valid to the GPU in the training loop (commit 84d73c9); after a 20-iteration probe passed, deleted the empty run folders and resumed `run_tier1.sh all` (C19 ×3, about 4 h). No change to the condition or loss definitions. The other 51 runs are complete (S1_C16 s1 was resumed once from ckpt_last after a host OOM at 10-19 13:12) | src/train.py |
| 2026-10-18 22:40 | **User decision (08 §6 A)**: C13 = P gate (G_k = P̃_k) + F1 fusion (`fusion: hf_only`, the tail receives only the HF term) + `weight_decay_aux: 0`; C14, C16, C23, C13L, C17, C19, C02 inherit; the old (1−c) form becomes the C13IB ablation with 3 seeds (in place of C09p); C11′ deleted. The faulty run is preserved as S1_C13IBlate_FFc23_s0. Number of conditions (9), total of 54 runs, hypotheses, verdicts, and analysis plan unchanged. Recorded as a post hoc mechanism fix | 08 §5 pilots, user instruction |

## 8. User Decision 2 (2026-10-18 22:40 KST, Decision on the Fault Report 08)

User instruction: "Adopt recommendation A (all three fixes); keep the C13IB ablation with 3 seeds."

| Item | Decision |
|---|---|
| C13 mechanism fix | P gate + F1 fusion (hf_only) + wd_aux 0 — all three fixes (08 §5.3 pilots: the HF path learns and responds only when the three are applied together) |
| Gate ablation | Keep C13IB ((1−c)⊙P̃_k, otherwise identical to C13; confidence gate) with 3 seeds, taking the place of C09p (C09p = new C13) |
| Handling of completed runs | S1_C13_FFc23_s0 → S1_C13IBlate_FFc23_s0 (old form, kept as a record and as evidence for 08; excluded from the Tier 1 tables); S1_C14_FFc23_s0 (partial) deleted; the 3 seeds of C05 and the C01 LOMO runs remain valid |
| Resumption | `scripts/run_tier1.sh all` (skips completed runs) — starts automatically right after the running S5_C01_LOMO-DF_s0 finishes. Order: seed 0 batch (C13 C14 C16 C23 C13L C17 C13IB C02; C05 skipped) → seeds 1 and 2 → LOMO (12 runs of C13, the rest of C01) → C19 |
| Fault check of the new C13 s0 (AS8′) | At completion: `[w k]` log (gate G, φ_k and tail \|w\|), `eval_regions.py --ko-all` (full HF knockout ΔAUC ≠ 0), region-wise knockout and prior swap. If it does not pass, stop again and report |

