# Full Reproduction

## 0. Environment

- Linux, Python 3.12, an NVIDIA GPU with bf16 support and at least 8 GB of memory. Environment used: RTX 5090, CUDA 12.8,
  PyTorch 2.11, timm 1.0.30.
- `pip install -r requirements.txt`; use `requirements-lock.txt` for the exact versions.
- `scripts/verify_env.sh` checks the installation and the GPU.

## 1. Data Preparation

Download the datasets after obtaining the consent of their providers. The default location is `datasets/` in this
repository; set the environment variable `DF_DATA_ROOT` to use another location.

```
datasets/
  FF++/
    splits/{train,val,test}.json                       official splits (720/140/140 identities)
    original_sequences/youtube/c23/videos/*.mp4
    manipulated_sequences/{Deepfakes,Face2Face,FaceSwap,NeuralTextures,FaceShifter}/c23/videos/*.mp4
    manipulated_sequences/<manipulation>/masks/videos/*.mp4   needed only for mask-label supervision (C19)
  Celeb-DF-v2/
    List_of_testing_videos.txt
    Celeb-real/  Celeb-synthesis/  YouTube-real/
  derived/                                              preprocessing output (change with DF_DERIVED_ROOT)
```

Check the splits: `python scripts/check_ffpp_splits.py datasets/FF++ c23`

## 2. Facial-Landmark Models

Place three files in `models/` (another location can be set with `DF_MODELS_DIR`).

| File | Source | First 16 characters of sha256 |
|---|---|---|
| `shape_predictor_81_face_landmarks.dat` | github.com/codeniko/shape_predictor_81_face_landmarks | 8cae4375589dd915 |
| `shape_predictor_68_face_landmarks.dat` | dlib.net model files | fbdc2cb80eb9aa7a |
| `face_landmarker.task` | Google MediaPipe Face Landmarker | 64184e229b263107 |

## 3. Preprocessing

The videos are decoded sequentially, faces are detected, and DeepfakeBench-style crops (five-point alignment, 256×256)
are produced from 81 facial landmarks. Crops are written to `datasets/derived/` and the frame manifests to
`data/manifests/`. Videos that have already been processed are skipped.

```bash
python scripts/preprocess.py --set FFc23 --workers 12
python scripts/preprocess.py --set CDFv2 --workers 12
python scripts/build_template.py --manifest data/manifests/ffc23.csv   # mean-face template (datasets/derived/templates/sdf_BT.npy)
python scripts/qa_data.py --manifests data/manifests/ffc23.csv data/manifests/cdfv2_test.csv --tag full   # optional data report
python scripts/p0_mask_regions_train.py --split train --band-o -4 --band-d 12 --thr 0   # C19 only: region labels from manipulation masks
python scripts/p0_mask_regions_train.py --split val --band-o -4 --band-d 12 --thr 0
```

For a small trial, preprocess with `--subset smoke` (a few videos per manipulation) and run `scripts/run_smoke.sh`.

## 4. Training

```bash
# one configuration, one seed
python -m src.train --config configs/base.yaml configs/conditions/C13.yaml --set run.seed=0 --run-id S1_C13_FFc23_s0

# RGB baseline
python -m src.train --config configs/base.yaml configs/conditions/C01.yaml --set run.seed=0 --run-id R0_C01_FFc23_s0

# EfficientNet-B4 configurations and LOMO (54 runs, one at a time; finished runs are skipped)
scripts/run_tier1.sh all

# additional experiments of the journal manuscript (three seeds each; finished runs are skipped)
scripts/run_e3.sh      # Xception: RGB baseline, plain fusion, RP-Gate, whole-face mask, uniform map (15 runs)
scripts/run_e7.sh      # auxiliary-loss control on EfficientNet-B4 (3 runs)
scripts/run_e8.sh      # auxiliary-loss control on Xception; RGB baseline, auxiliary-loss control, RP-Gate,
                       # and uniform map on ResNet-50 and ConvNeXt-T (27 runs)
scripts/run_e12.sh     # FF++ c40 and seven image degradations (evaluation only)
```

- With the shared learning rate (2×10⁻⁴), the ConvNeXt-T baseline did not fit the training data; ConvNeXt-T was
  therefore retrained with 5×10⁻⁵. The twelve first runs are kept in `runs_failed/`.
- Each run is written to `runs/<run_id>/`: `config.yaml` (configuration actually used), `val_log.csv` (validation AUC),
  `ckpt_best.pth`, `scores/` (evaluation scores), `perf.json` (speed and memory), and `tb/` (TensorBoard).
- An interrupted run resumes from `ckpt_last.pth` when the same command is repeated.
- `system.mem_fraction` in `configs/base.yaml` caps the memory on a shared GPU and can be raised on a dedicated GPU.

## 5. Test-Time Interventions and Result Collection

```bash
scripts/eval_all.sh                        # region ablation, prior swap, occlusion, and Grad-CAM for every run
python scripts/collect_results.py          # results/summary/*.csv
python scripts/stats_tier1.py --pair "P1=S1_C13_FFc23_s*:R0_C01_FFc23_s[0-2]" \
    --pair "P2=S1_C13_FFc23_s*:S1_C14_FFc23_s*" --pair "P3=S1_C13_FFc23_s*:S1_C16_FFc23_s*" \
    --pair "P4=S1_C13_FFc23_s*:S1_C23_FFc23_s*" --sets CDFv2-test FFc23-test FSh-test --tag primary
```

## 6. Figures and Tables

Journal manuscript (submitted to *Biomimetics*):

```bash
python scripts/journal_analysis.py --stats          # results/summary/journal_*.csv and stats_journal_*.csv
                                                    # (per-run AUC; validation, checkpoint-average, and oracle selection;
                                                    #  Holm families per backbone)
python scripts/journal_tables_tex.py                # numbers of Tables 2-4 (LaTeX drafts)
python scripts/fig_journal.py --plain --out results/paper_figures   # Figure 2 (test-time interventions), Figure 3 (backbones)
python scripts/fig_prior_assets.py                  # region outlines and greyscale masks (requires the data)
python scripts/fig_teaser.py --journal --plain      # architecture diagram (requires the output of fig_teaser_assets.py)
```

- The manuscript refers to configurations by name rather than by code (e.g., C13 → RP-Gate); see
  [conditions.md](conditions.md).
- The figure scripts check text overlaps automatically and exit with an error if any are found.
- The Figure 1 file in `results/paper_figures/` is the version of the submitted manuscript.

Earlier conference version:

```bash
python scripts/fig_tier1.py                # AUC per configuration
python scripts/table_ablation.py           # ablation table
python scripts/table_comparison.py         # comparison table
python scripts/fig_teaser_assets.py        # inputs of Figure 1 (requires a trained RP-Gate checkpoint and the data)
python scripts/fig_teaser.py               # Figure 1 (PNG/PDF/PPTX) and its guide
python scripts/fig_architecture_pptx.py    # architecture diagram (PPTX)
```

## Approximate Run Times (RTX 5090 shared with other users)

| Task | Time |
|---|---|
| Preprocessing of FF++ c23 and CDF-v2 | several hours (12 CPU cores) |
| One training run (10 epochs) | approximately 1.0–1.5 h |
| EfficientNet-B4 configurations and LOMO (54 runs) | approximately 63 GPU hours |
