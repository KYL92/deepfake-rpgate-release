# RP-Gate Model

![Figure 1](../results/paper_figures/fig1_overview.png)

## Summary

RP-Gate processes the aligned face with an **RGB stream** (EfficientNet-B4) and a **high-frequency (HF) stream** (SRM
filters followed by a small CNN). The HF features are weighted region by region with **five fixed region masks** drawn
from the mean face, fused, and concatenated with the pooled RGB features to classify the face as real or fake.

## Equation (1)

$$y = \mathbf{W}\left[\,\mathrm{GAP}(F)\,;\,\mathrm{GAP}\!\left(T\!\left(\sum_{k=1}^{5}M_{k}\odot\varphi_{k}(H)\right)\right)\right]$$

| Symbol | Meaning | Size | Code |
|---|---|---|---|
| F | Last feature map of EfficientNet-B4 | 8×8×1792 | `src/models/detector.py` `_rgb_forward` |
| H | SRM residual passed through the HF CNN (four convolution blocks + 1×1 projection) | 32×32×56 | `src/models/hf_branch.py` |
| Mk | k-th region mask (boundary band, eyes, nose, mouth, skin), values in [0, 1] | 32×32 | `src/data/priors.py` |
| φk | 1×1 convolution of region k | 56→56 | `detector.py` `phi_k` |
| ⊙, Σ | Element-wise product, sum over the five regions | | `detector.py` `forward` |
| T | Fusion block of two stride-2 convolution blocks | 8×8×128 | `detector.py` `tail` |
| GAP | Global average pooling | | |
| W | Linear classifier (1792 + 128 → 2) | | `detector.py` `classifier` |
| y | Predicted fake score | | |

In the code and in the research notes, the region masks are written P̃k.

## Training Loss

Total loss = classification cross-entropy + dense auxiliary loss + region MIL loss (RGB) + region MIL loss (HF); all
weights are 1.

- **Dense auxiliary loss**: a 1×1 head on the 16×16 RGB feature map predicts the video label at every spatial position.
- **Region MIL loss**: the scores inside each region are averaged into a region score zk, the region scores are combined
  with log-mean-exp so that at least one region must carry evidence of manipulation, and a binary cross-entropy is
  applied. The loss is applied to the RGB and HF auxiliary heads.
- The auxiliary heads are used only during training and are discarded at inference.

## Suggested Reading Order

1. `src/models/hf_branch.py` (40 lines): SRM filters and HF CNN
2. `region_partition` and `region_prior` in `src/data/priors.py`: construction of the region masks
3. `forward` and `losses` in `src/models/detector.py`: the complete model
4. `main` in `src/train.py`: training loop

The elements of the conference version of Figure 1 are explained in numbered order in
[figure1_guide.md](figure1_guide.md).

## A Fault Found During Development

The originally specified gate opened only where the RGB auxiliary head was uncertain. During training, the gate closed,
and weight decay drove the weights of the HF pathway to zero, so that the HF stream contributed nothing. Five one-epoch
pilots separated three causes, and the gate was replaced by the fixed region masks before any main result was observed.
The process is documented in [research_notes/08_gate_fault_report.md](research_notes/08_gate_fault_report.md); it shows
how to detect a model that trains successfully while the designed pathway is not actually used.
