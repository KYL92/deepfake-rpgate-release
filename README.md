# RP-Gate: Region-Weighted RGB–High-Frequency Fusion for Cross-Dataset Deepfake Detection

This repository contains the code, configurations, training logs, and per-frame test scores of a controlled study on
facial region priors for deepfake detection. Every table and figure of the accompanying paper (Section 7) can be
regenerated from the files and scripts in this repository.

- **Detector under study: RP-Gate (Region-Prior Gate, code C13).** An RGB stream (EfficientNet-B4) processes the aligned
  face image, and a high-frequency (HF) stream processes its SRM noise residual. Five fixed region masks drawn from the
  mean face (boundary band, eyes, nose, mouth, and skin) weight the HF features region by region before they are fused
  with the RGB features.
- **Scale.** 102 training runs on FaceForensics++ (FF++) c23: eleven EfficientNet-B4 configurations × three seeds,
  three reproductions of the RGB baseline, 24 leave-one-manipulation-out (LOMO) runs, six Xception configurations, and
  four configurations each on ResNet-50 and ConvNeXt-T (all with three seeds). The twelve failed first ConvNeXt-T runs
  are disclosed in `runs_failed/`.
- **Evaluation.** Frame-level AUC on Celeb-DF v2 (CDF-v2, cross-dataset, primary metric), FaceShifter (a manipulation not
  used for training), FF++ c40 (heavier compression), and seven image degradations (JPEG, blur, noise, and resampling).

![Figure 1](results/paper_figures/fig1_overview.png)

*Figure 1. Overview of the RP-Gate architecture. The HF feature map H is projected per region (φk), weighted by the five
template region masks Mk, summed, processed by the fusion block T, and concatenated with the pooled RGB features.*

## 1. Results at a Glance

Frame-level AUC of the EfficientNet-B4 models trained on FF++ c23 (mean ± standard deviation over three seeds,
validation selection). An AUC of 0.5 corresponds to chance and 1.0 to perfect separation.

| Model (code) | Configuration | CDF-v2 | FaceShifter | FF++ |
|:--|:--|:-:|:-:|:-:|
| RGB baseline (C01) | RGB stream only | 0.704 ± 0.016 | 0.609 ± 0.012 | 0.982 |
| Auxiliary-loss control (C01A) | RGB baseline + dense auxiliary loss | 0.732 ± 0.003 | 0.660 ± 0.039 | 0.982 |
| Plain fusion (C02) | HF stream without region weighting or auxiliary losses | 0.724 ± 0.046 | 0.620 ± 0.035 | 0.979 |
| **RP-Gate (C13)** | **HF features weighted by five region masks** | **0.741 ± 0.020** | **0.651 ± 0.019** | **0.983** |
| Whole-face mask (C16) | Single face mask | 0.759 ± 0.006 | 0.666 ± 0.035 | 0.983 |
| Uniform map (C23) | Constant map without spatial layout | 0.754 ± 0.013 | 0.675 ± 0.010 | 0.984 |

All configurations and backbones are listed in [docs/results.md](docs/results.md) and
`results/summary/journal_condition_means.csv`.

**Main findings**

1. **Q1.** RP-Gate improved the CDF-v2 AUC over the RGB baseline by 0.037 (hierarchical bootstrap, Holm-adjusted
   p = 0.028) without degrading in-distribution performance on FF++.
2. **Q2.** The gain does not depend on the region layout. The boundary-only variant, the whole-face mask, and the
   uniform map did not differ from RP-Gate (Holm-adjusted p ≥ 0.6), and both layout-free controls yielded higher point
   estimates. The same held on the three other backbones.
3. **Q2–Q3.** The auxiliary-loss control, which has no HF stream, recovered approximately three-quarters of the gain
   (+0.028). Disabling the entire HF pathway of a trained RP-Gate reduced the AUC by only 0.005, whereas blurring the
   mouth region of the input reduced it by 0.126; the decision relies primarily on the RGB stream.
4. **Q5.** The gain and its source depend on the backbone. On Xception, ResNet-50, and ConvNeXt-T, the gain over the
   baseline was not statistically significant, and on ResNet-50 and ConvNeXt-T the auxiliary loss alone yielded no
   improvement.
5. **Q4.** Selecting the checkpoint with the highest test AUC (oracle selection) inflated the AUC by 0.047 on average and
   reduced the EfficientNet-B4 gain from 0.037 to 0.007. Cross-dataset results should therefore state the
   checkpoint-selection protocol.

The study did not confirm its initial hypothesis, and this repository documents the full process, including the design
fault that was found and corrected before the main experiments
([docs/research_notes/08_gate_fault_report.md](docs/research_notes/08_gate_fault_report.md)).

## 2. Repository Structure

```
src/                     model, data, and training code (start here)
  models/detector.py       complete RP-Gate model (RGB stream, HF stream, region weighting, losses)
  models/hf_branch.py      SRM filters and HF CNN
  data/priors.py           construction of the region masks
  data/dataset.py          frame dataset and mask loading
  train.py                 training loop (19 validations, checkpoint with the highest validation AUC)
  evaluate.py, metrics.py  evaluation, AUC, and EER
  interpret.py             region ablation, occlusion, and Grad-CAM experiments
configs/                 experiment configurations (base.yaml + conditions/C*.yaml per configuration)
scripts/                 preprocessing, batch training, statistics, figures, and tables
runs/                    configurations, logs, and per-frame scores of the 102 runs (no checkpoints)
runs_failed/             configurations and logs of the 12 failed first ConvNeXt-T runs
results/summary/         per-configuration means, statistical tests, LOMO, and intervention results (CSV)
results/paper_figures/   the three figures of the journal manuscript
results/figures/         figures and tables of the earlier conference version
docs/                    documentation (model, configurations, reproduction, results, research notes)
tests/                   tests of the metric implementation
```

## 3. Quick Start (without the datasets)

The analyses can be repeated without the datasets because `runs/` contains the per-frame scores.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q tests/                      # checks that AUC and EER match the DeepfakeBench implementation
python scripts/collect_results.py               # rebuilds results/summary/*.csv from runs/
python scripts/journal_analysis.py --stats      # per-run AUC, checkpoint-selection comparison, per-backbone bootstrap tests
python scripts/fig_journal.py --plain --out results/paper_figures   # Figure 2 (test-time interventions), Figure 3 (backbones)
```

A forward pass with random inputs checks that the model builds:

```bash
python scripts/demo_forward.py                  # builds RP-Gate and runs two random images (CPU is sufficient)
```

## 4. Full Reproduction

[docs/reproduce.md](docs/reproduce.md) describes data preparation, preprocessing, training, evaluation, and statistics
step by step. In brief:

1. Obtain FaceForensics++ and Celeb-DF v2 under their respective terms of use and place them in `datasets/`.
2. Place the three facial-landmark models in `models/`.
3. Align and crop the faces and build the frame manifests with `scripts/preprocess.py`.
4. Build the mean-face template with `scripts/build_template.py`.
5. Train with `python -m src.train --config configs/base.yaml configs/conditions/C13.yaml --set run.seed=0`.
   The complete experiment set is run with `scripts/run_tier1.sh all`, `scripts/run_e3.sh`, `scripts/run_e7.sh`,
   `scripts/run_e8.sh`, and `scripts/run_e12.sh`.

One training run used approximately 5 GB of GPU memory and 1.2 h on an RTX 5090 (bf16, batch size 32, 10 epochs).

## 5. Further Reading

| Document | Content |
|---|---|
| [docs/model.md](docs/model.md) | Architecture, Equation (1), losses, and a suggested reading order of the code |
| [docs/conditions.md](docs/conditions.md) | Configuration codes (C01, C13, …), their names in the paper, and the configuration files |
| [docs/results.md](docs/results.md) | Full results, statistical tests, LOMO, test-time interventions, backbones, checkpoint selection |
| [docs/reproduce.md](docs/reproduce.md) | From data preparation to training, evaluation, statistics, figures, and tables |
| [docs/research_notes/](docs/research_notes/) | Records of the research process: design amendment, protocol amendment, fault report, analysis report |

## 6. Notes

- **Datasets are not included.** FaceForensics++ and Celeb-DF v2 require the consent of their providers. The score
  files in `runs/` contain only video identifiers and model scores.
- **Trained checkpoints are not included.** They are available from the corresponding author on reasonable request.
- References of the form "06 §3" or "08 §6" in the documentation and code comments point to the corresponding section
  of the documents in `docs/research_notes/`.
- All numbers are based on three seeds per configuration; differences smaller than approximately 0.03 AUC cannot be
  resolved reliably at this scale.
- Score files of the degraded test sets are not included because of their size; their per-run AUCs are in
  `results/summary/journal_per_run.csv`, which `scripts/journal_analysis.py` carries over.
- License: the code and documentation are released under the [MIT License](LICENSE). The datasets are not covered by
  this license and remain subject to the terms of their providers.

## 7. Paper and Citation

- Journal manuscript: K. Jung and K. Lee, "Evaluating Human-Inspired Facial Priors for Cross-Dataset Deepfake
  Detection: A Controlled Study on Region-Weighted High-Frequency Fusion," submitted to *Biomimetics* (MDPI), under
  review (December 2026). The bibliographic details will be added upon publication.
- Preliminary conference version (in Korean): H. Choi, H. Wang, K. Jung, S. Lim, and K. Lee, "A Study on a Deepfake
  Detection Method Using RGB–High-Frequency Fusion with Facial Region Priors," in *Proceedings of the 2026 Fall
  Conference of the Korea Society of Industrial Information Systems*, Jeju, Republic of Korea, 26–28 November 2026,
  Poster E3(P)-11.

The paper refers to configurations by name rather than by code; the correspondence is given in
[docs/conditions.md](docs/conditions.md).
