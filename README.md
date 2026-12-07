# RP-Gate: 얼굴 부위 사전정보를 이용한 RGB·고주파 융합 딥페이크 탐지

얼굴 영상에서 딥페이크(조작 영상)를 찾아내는 이중 스트림 탐지 모델의 학습 코드와 실험 결과입니다.
연구실 학부생이 코드를 읽고, 직접 돌려 보고, 결과를 다시 계산해 볼 수 있도록 정리했습니다.
논문(아래 7절)의 모든 표와 그림은 이 저장소의 점수 파일과 스크립트로 다시 만들 수 있습니다.

- **모델 RP-Gate(Region-Prior Gate, 실험 코드 C13)**: EfficientNet-B4로 컬러(RGB) 영상을 보는 갈래와,
  SRM 필터로 뽑은 고주파 잔차를 보는 갈래를 함께 씁니다. 고주파 특징은 평균 얼굴로 미리 만든
  5개 부위(경계 밴드·눈·코·입·피부) 마스크로 부위별로 가중한 뒤 RGB 특징과 합칩니다.
- **실험 규모**: FaceForensics++(c23)로 학습한 실행 102회.
  EfficientNet-B4 11개 구성 × 시드 3개, 기준 모델 재현 3회, 제외 조작 교차 검증(LOMO) 24회,
  Xception 6개 구성, ResNet-50·ConvNeXt-T 각 4개 구성(모두 시드 3개)입니다.
  학습이 실패한 ConvNeXt-T 첫 시도 12회도 `runs_failed/`에 공개합니다.
- **평가**: 학습에 쓰지 않은 데이터셋 Celeb-DF v2(주 지표), 학습에 쓰지 않은 조작 FaceShifter, 더 강한 압축 FF++ c40,
  7가지 화질 저하(JPEG·블러·잡음·축소)에서 프레임 단위 AUC.

![그림 1](results/paper_figures/fig1_overview.png)

## 1. 결과 한눈에 보기

FF++ c23으로 학습한 EfficientNet-B4 모델의 프레임 단위 AUC(3개 시드 평균 ± 표준편차, 검증 기준 체크포인트 선택)입니다.
AUC는 0.5가 무작위, 1이 완벽한 판별입니다.

| 코드 | 논문 이름 | 적용 방법 | Celeb-DF v2 | FaceShifter | FF++ |
|:-:|:--|:--|:-:|:-:|:-:|
| C01 | RGB baseline | 기준 모델(RGB만) | 0.704 ± 0.016 | 0.609 ± 0.012 | 0.982 |
| C01A | Auxiliary-loss control | 기준 모델 + 밀집 보조 손실만 | 0.732 ± 0.003 | 0.660 ± 0.039 | 0.982 |
| C02 | Plain fusion | HF 스트림만 추가(가중·보조 손실 없음) | 0.724 ± 0.046 | 0.620 ± 0.035 | 0.979 |
| **C13** | **RP-Gate** | **5개 부위 마스크로 부위별 가중** | **0.741 ± 0.020** | **0.651 ± 0.019** | **0.983** |
| C16 | Whole-face mask | 얼굴 전체 마스크 1장 | 0.759 ± 0.006 | 0.666 ± 0.035 | 0.983 |
| C23 | Uniform map | 위치 정보 없는 균일 마스크 | 0.754 ± 0.013 | 0.675 ± 0.010 | 0.984 |

전체 구성과 백본별 결과는 [docs/results.md](docs/results.md)와 `results/summary/journal_condition_means.csv`에 있습니다.

**무엇을 알 수 있나 (정직한 요약)**

1. RP-Gate는 기준 모델보다 Celeb-DF v2에서 AUC가 0.037 높았습니다(계층적 부트스트랩, Holm 보정 p = 0.028).
2. 그러나 **얼굴 부위를 나눈 효과는 확인되지 않았습니다.** 경계 밴드만, 얼굴 전체 한 장, 균일 마스크로 바꿔도
   차이가 없었고(Holm 보정 p ≥ 0.6), 평균은 오히려 C16·C23이 높았습니다. 다른 백본 3개에서도 같았습니다.
3. HF 스트림 없이 보조 손실만 더한 C01A가 향상의 약 3/4(0.028)을 냈습니다. 학습된 RP-Gate에서 HF 스트림을 꺼도
   AUC는 0.005만 줄었지만, 입력의 입 부위를 흐리면 0.126 줄었습니다. 판단은 주로 RGB 스트림이 합니다.
4. 향상과 그 원천은 백본에 따라 달랐습니다. Xception·ResNet-50·ConvNeXt-T에서는 기준 대비 향상이 유의하지 않았고,
   ResNet-50·ConvNeXt-T에서는 보조 손실만으로는 향상이 없었습니다.
5. 테스트 세트에서 가장 좋은 체크포인트를 고르면(오라클 선택) AUC가 평균 0.047 부풀고,
   EfficientNet-B4의 향상은 0.037에서 0.007로 줄었습니다. 체크포인트 선택 규칙을 밝혀야 하는 이유입니다.

연구가 처음 가설대로 되지 않은 사례이고, 그 과정을 숨기지 않고 남겼습니다.
설계 결함을 찾아 고친 기록([docs/research_notes/08_gate_fault_report.md](docs/research_notes/08_gate_fault_report.md))도 좋은 공부 자료입니다.

## 2. 폴더 구조

```
src/                 모델·데이터·학습 코드 (여기부터 읽으세요)
  models/detector.py   RP-Gate 모델 전체 (RGB 스트림, HF 스트림, 부위별 가중, 손실)
  models/hf_branch.py  SRM 필터 + 고주파 CNN
  data/priors.py       얼굴 부위 마스크(사전정보) 만들기
  data/dataset.py      프레임 데이터셋, 마스크 불러오기
  train.py             학습 루프 (19회 검증, 최고 검증 AUC 시점 저장)
  evaluate.py, metrics.py   평가와 AUC·EER 계산
  interpret.py         부위 차단·폐색·Grad-CAM 같은 해석 실험
configs/             실험 설정 (base.yaml + 조건별 conditions/C*.yaml)
scripts/             전처리, 일괄 학습, 통계, 그림·표 생성
runs/                실행 102개의 설정·로그·프레임별 점수 (체크포인트는 미포함)
runs_failed/         학습이 실패한 ConvNeXt-T 첫 시도 12회의 설정·로그 (공개 기록용)
results/summary/     조건별 평균, 통계 검정, LOMO, 해석 실험 결과 CSV
results/figures/     학술대회 발표본 그림·표 이미지
results/paper_figures/  저널 투고 원고의 그림 3장
docs/                설명 문서 (모델, 조건, 재현 방법, 결과, 연구 노트)
tests/               지표 구현 검증 테스트
```

## 3. 빠르게 해 보기 (데이터 없이)

데이터셋이 없어도 결과 분석은 다시 해 볼 수 있습니다. `runs/`에 프레임별 점수가 들어 있기 때문입니다.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q tests/                      # AUC·EER 구현이 DeepfakeBench와 같은지 검증
python scripts/collect_results.py               # runs/ → results/summary/*.csv 다시 만들기
python scripts/stats_tier1.py --pair "P1=S1_C13_FFc23_s*:R0_C01_FFc23_s[0-2]" --tag mytest
                                                # RP-Gate 대 기준 모델 계층적 부트스트랩 검정
python scripts/table_comparison.py              # 성능 비교표 (docs/13_model_method_comparison.md)
python scripts/table_ablation.py                # 절제 실험 표 미리보기
python scripts/fig_tier1.py                     # 조건별 AUC 그림
python scripts/fig_architecture_pptx.py         # 모델 구조도 PPT
```

저널 원고의 표와 그림은 다음 순서로 다시 만듭니다(자세한 설명은 [docs/reproduce.md](docs/reproduce.md) 6절).

```bash
python scripts/journal_analysis.py --stats      # 실행별 AUC, 체크포인트 선택 비교, 백본별 부트스트랩 검정
python scripts/fig_journal.py --plain --out results/paper_figures   # 그림 2(시험 시 개입)·그림 3(백본 비교)
```

모델이 실제로 도는지만 보려면 무작위 입력으로 순전파를 해 볼 수 있습니다.

```bash
python scripts/demo_forward.py                  # C13 모델을 만들고 가짜 입력 2장으로 출력 크기 확인 (CPU 가능)
```

## 4. 처음부터 재현하기

데이터 준비, 전처리, 학습, 평가의 전체 순서는 [docs/reproduce.md](docs/reproduce.md)에 단계별로 있습니다. 요약하면 다음과 같습니다.

1. FaceForensics++와 Celeb-DF v2를 각 데이터셋의 사용 동의 절차에 따라 받아 `datasets/`에 둡니다.
2. 얼굴 랜드마크 모델 3개를 `models/`에 둡니다.
3. `scripts/preprocess.py`로 얼굴을 정렬해 자르고 매니페스트를 만듭니다.
4. `scripts/build_template.py`로 평균 얼굴 템플릿을 만듭니다.
5. `python -m src.train --config configs/base.yaml configs/conditions/C13.yaml --set run.seed=0`으로 학습합니다.
   전체 실험은 `scripts/run_tier1.sh all`입니다.

학습 1회는 RTX 5090에서 GPU 메모리 약 5 GB, 약 1.2시간이 걸렸습니다(bf16, 배치 32, 10 epoch).

## 5. 더 읽을거리

| 문서 | 내용 |
|---|---|
| [docs/model.md](docs/model.md) | 그림 1의 요소와 데이터 흐름을 번호 순서로 설명 |
| [docs/conditions.md](docs/conditions.md) | 실험 조건 코드(C01, C13 등)의 뜻과 설정 파일 |
| [docs/results.md](docs/results.md) | 전체 결과표, 절제 실험, LOMO, 해석 실험 |
| [docs/reproduce.md](docs/reproduce.md) | 데이터 준비부터 학습·평가·통계까지 |
| [docs/research_notes/](docs/research_notes/) | 실제 연구 과정 기록: 설계 수정안, 실험 프로토콜, 결함 보고서, 분석 보고서 |

## 6. 알아 둘 점

- **데이터셋은 포함하지 않습니다.** FaceForensics++와 Celeb-DF v2는 각 제공처의 이용 동의를 받아야 쓸 수 있습니다.
  `runs/`의 점수 파일에는 영상 ID와 모델 점수만 있습니다.
- **학습된 가중치(체크포인트)는 포함하지 않습니다.** 필요하면 연구실에 따로 요청하세요.
- 설명 문서와 코드 주석의 "06 §3", "08 §6" 같은 표기는 `docs/research_notes/`의 해당 문서 절을 가리킵니다.
- 모든 숫자는 시드 3개 실험입니다. 0.03 미만의 차이는 이 실험 규모로 가려내기 어렵습니다.
- 라이선스: 코드와 문서는 [MIT 라이선스](LICENSE)로 공개합니다. 데이터셋(FaceForensics++, Celeb-DF v2)은 이 라이선스에 포함되지 않으며 각 제공처의 이용 약관을 따릅니다.

## 7. 논문과 인용

- 학술대회 발표본(국문): 최희림, 왕휘도, 정규상, 임상민, 이건영. 얼굴 부위 사전 정보를 이용한 RGB·고주파 융합 딥페이크 탐지
  방법에 관한 연구. 2026 한국산업정보학회 추계학술대회, 제주, 2026년 11월 26–28일, 포스터 E3(P)-11.
- 저널 원고: K. Jung, K. Lee. *Evaluating Human-Inspired Facial Priors for Cross-Dataset Deepfake Detection:
  A Controlled Study on Region-Weighted High-Frequency Fusion.* MDPI *Biomimetics*에 투고, 심사 중(2026년 12월).
  게재되면 서지 정보를 추가합니다.

논문은 실험 코드 대신 이름을 씁니다. 대응은 [docs/conditions.md](docs/conditions.md)의 표에 있습니다.
