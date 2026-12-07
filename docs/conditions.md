# Control and Ablation Configurations

Every configuration is built from `configs/base.yaml` (shared training recipe) overlaid with
`configs/conditions/<code>.yaml`. A configuration file inherits from another configuration with `inherit:` and lists only
the keys that change; for example, `C14.yaml` inherits from `C13.yaml` and changes only the region masks.

## Shared Training Recipe (DeepfakeBench)

| Item | Value |
|---|---|
| Training data | FF++ c23 training split: 720 original videos + four manipulations (Deepfakes, Face2Face, FaceSwap, NeuralTextures) × 720 = 3,600 videos, 32 frames per video |
| Input | 256×256 RGB face aligned and cropped with facial landmarks |
| Backbone | EfficientNet-B4 (timm `tf_efficientnet_b4.aa_in1k`, ImageNet-pretrained) |
| Optimization | Adam, learning rate 2×10⁻⁴, weight decay 5×10⁻⁴ (backbone only for HF configurations), batch size 32, 10 epochs, bf16 |
| Checkpoint selection | 19 validations during training; the checkpoint with the highest FF++ validation frame AUC (validation selection) |
| Evaluation | FF++ test, FaceShifter (manipulation not used for training), CDF-v2 test (cross-dataset), FF++ c40, seven image degradations |
| Repetitions | Seeds 0, 1, and 2 for every configuration |

## EfficientNet-B4 Configurations

A check mark indicates that the component is used.

| Code | Name in the paper | HF stream | Region weighting | Auxiliary loss | Region MIL | Region masks / remark |
|:-:|:--|:-:|:-:|:-:|:-:|:--|
| C01 | RGB baseline | | | | | |
| C01A | Auxiliary-loss control | | | ✓ | | |
| C02 | Plain fusion | ✓ | | | | |
| C05 | Organ attention | | | | | Organ masks applied to the RGB features (ADDNet re-implementation) |
| **C13** | **RP-Gate** | ✓ | ✓ | ✓ | ✓ | Five regions, mean-face template |
| C14 | Boundary-only | ✓ | ✓ | ✓ | ✓ | Boundary band only |
| C16 | Whole-face mask | ✓ | ✓ | ✓ | ✓ | Single face mask |
| C23 | Uniform map | ✓ | ✓ | ✓ | ✓ | Constant map (no spatial layout) |
| C13L | Per-frame landmarks | ✓ | ✓ | ✓ | ✓ | Five regions detected in each frame |
| C17 | Without region MIL | ✓ | ✓ | ✓ | | Five regions, template |
| C13IB | Confidence gate | ✓ | ✓ | ✓ | ✓ | Template masks scaled by one minus the RGB auxiliary confidence (originally specified gate) |
| C19 | Mask-label supervision | ✓ | ✓ | ✓ | ✓ | Region MIL labels derived from manipulation masks |

- **Auxiliary loss**: dense cross-entropy at every position of the 16×16 RGB feature map. **Region MIL**: region-level
  multiple-instance losses that require at least one region score to carry evidence of manipulation.
- The four pre-registered primary comparisons are RP-Gate vs. RGB baseline and RP-Gate vs. each layout control
  (boundary-only, whole-face mask, uniform map).
- **Leave-one-manipulation-out (LOMO)**: RP-Gate and the RGB baseline are trained without one of the four FF++
  manipulations and evaluated on the held-out manipulation. Run names: `S5_<code>_LOMO-<manipulation>_s<seed>`.
- Run names: `S1_<code>_FFc23_s<seed>` (EfficientNet-B4) and `R0_C01_FFc23_s<seed>` (reproduction of the RGB baseline).

## Additional Backbones

Only the RGB backbone changes; the HF stream, region masks, losses, and training recipe remain identical. Suffixes:
X = Xception, R50 = ResNet-50, CNX = ConvNeXt-T.

| Code | Name in the paper | Xception | ResNet-50 | ConvNeXt-T |
|:-:|:--|:-:|:-:|:-:|
| C01 | RGB baseline | C01X | C01R50 | C01CNX |
| C01A | Auxiliary-loss control | C01AX | C01AR50 | C01ACNX |
| C02 | Plain fusion | C02X | | |
| C13 | RP-Gate | C13X | C13R50 | C13CNX |
| C16 | Whole-face mask | C16X | | |
| C23 | Uniform map | C23X | C23R50 | C23CNX |

- Run names: `E3_<code>_FFc23_s<seed>` (Xception, except C01AX) and `E8_<code>_FFc23_s<seed>` (C01AX, ResNet-50, ConvNeXt-T).
- ConvNeXt-T uses a learning rate of 5×10⁻⁵ (`configs/conditions/*CNX.yaml`); with the shared rate, its baseline did not
  fit the training data. The failed first runs are in `runs_failed/`.

## Region Mask Settings

`data.prior` in `configs/conditions/C13.yaml` defines the masks.

| Key | Meaning | RP-Gate value |
|---|---|---|
| `kind` | Region composition. BO = boundary band + organs (eyes, nose, mouth) + skin, B = band only, F = whole face | BO |
| `boundary` | B-T = mean-face template, B1 = per-frame landmarks, B-U = uniform | B-T |
| `band` | Position of the boundary band: from 16 px inside to 8 px outside the face contour (o = −4, d = 12) | o −4, d 12 |
| `r` | Dilation of the eye, nose, and mouth regions in pixels | 10 |
| `sigma` | Gaussian σ that softens the mask boundaries | 4 |
| `out_size` | Stored resolution; resized to 32×32 inside the model | 64 |
