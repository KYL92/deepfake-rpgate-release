# RP-Gate 모델 설명

![모델 구조도](../results/figures/fig2_architecture_ko.png)

## 한 문장 요약

얼굴 영상을 **RGB 스트림**(EfficientNet-B4)과 **고주파(HF) 스트림**(SRM 필터 → 작은 CNN)으로 동시에 보고,
HF 특징은 평균 얼굴로 미리 만든 **5개 부위 마스크**로 부위별로 가중해 합친 뒤, 두 스트림의 벡터를 이어 붙여 진짜/가짜를 판정합니다.

## 식

$$\hat{y} = \mathbf{W}\left[\,\mathrm{GAP}(F)\,;\,\mathrm{GAP}\!\left(T\!\left(\sum_{k=1}^{5}\tilde{P}_{k}\odot\varphi_{k}(H)\right)\right)\right]$$

| 기호 | 뜻 | 크기 | 코드 위치 |
|---|---|---|---|
| F | EfficientNet-B4 마지막 특징 맵 | 8×8×1792 | `src/models/detector.py` `_rgb_forward` |
| H | SRM 잔차를 HF CNN(합성곱 블록 4개 + 1×1)에 통과시킨 특징 맵 | 32×32×56 | `src/models/hf_branch.py` |
| P̃ₖ | k번째 부위 마스크(경계 밴드·눈·코·입·피부), 0–1 값 | 32×32 | `src/data/priors.py` |
| φₖ | 부위 k 전용 1×1 합성곱 | 56→56 | `detector.py` `phi_k` |
| ⊙, Σ | 원소별 곱, 5개 부위 합 | | `detector.py` `forward` |
| T | 융합 합성곱 블록 2개(stride 2) | 8×8×128 | `detector.py` `tail` |
| GAP | 전역 평균 풀링 | | |
| W | 선형 분류기 (1792 + 128 → 2) | | `detector.py` `classifier` |

## 학습 손실

전체 손실 = 분류 교차 엔트로피 + 밀집 보조 손실 + 부위 MIL 손실(RGB) + 부위 MIL 손실(HF). 가중치는 모두 1입니다.

- **밀집 보조 손실**: RGB 16×16 특징 위치마다 1×1 합성곱으로 진위를 예측하게 합니다(영상 라벨 사용).
- **부위 MIL 손실**: 각 부위 안의 점수를 평균 내어 부위 점수 zₖ를 만들고, 그중 하나라도 "가짜" 증거를 담도록
  log-mean-exp로 합친 점수에 이진 교차 엔트로피를 겁니다. RGB 보조 헤드와 HF 보조 헤드에 각각 적용합니다.
- 보조 헤드는 학습 때만 쓰고 추론에는 쓰지 않습니다.

## 읽는 순서 추천

1. `src/models/hf_branch.py` (40줄): SRM 필터와 HF CNN
2. `src/data/priors.py`의 `region_partition`, `region_prior`: 부위 마스크 만들기
3. `src/models/detector.py`의 `forward`와 `losses`: 모델 전체
4. `src/train.py`의 `main`: 학습 루프

그림 1의 요소를 번호 순서로 설명한 문서: [figure1_guide.md](figure1_guide.md)

## 개발 중 겪은 문제 (꼭 읽어 보세요)

처음 설계에서는 가중값을 "RGB 보조 헤드가 확신하지 못하는 곳만 열리게" 만들었습니다. 그런데 학습이 진행되면서
가중값이 0으로 닫히고, 가중치 감쇠가 HF 경로의 가중치까지 0으로 만들어 HF 스트림이 아무 일도 하지 않는 결함이 생겼습니다.
1 epoch 파일럿 다섯 개로 원인을 세 가지로 나눠 찾고 고친 과정이
[research_notes/08_gate_fault_report.md](research_notes/08_gate_fault_report.md)에 있습니다.
"모델이 학습은 되는데 설계한 경로는 실제로 쓰이지 않는" 경우를 어떻게 찾아내는지 보여 주는 사례입니다.
