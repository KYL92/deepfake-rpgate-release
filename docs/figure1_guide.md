# 12. 그림 1(대표 그림)의 구성 요소와 흐름

> 이 문서는 `scripts/fig_teaser.py`가 그림·PPT와 함께 생성한다(설명 내용은 `scripts/fig_teaser_guide.py`). 그림을 고치면 같은 명령으로 다시 만든다.
> 대상: 논문 그림 1 `results/figures/fig_teaser.png`·`.pdf`, 편집용 `results/paper/fig_teaser.pptx`(슬라이드 1 그림, 2–3 이 문서의 요약).

## 0. 한눈에 보기

- **(a) 모델 흐름.** 정렬된 얼굴 영상이 RGB 스트림과 고주파(HF) 스트림에 동시에 들어간다. HF 특징은 얼굴 5개 영역의 사전 맵으로 게이팅된 뒤 128차원 벡터로 요약되고, RGB 1792차원 벡터와 이어 붙여 선형 분류기가 조작 점수를 낸다.
- **(b) 테스트 시 개입.** 학습이 끝난 모델에서 HF 스트림을 끄면 Celeb-DF v2 AUC가 0.005 줄지만, 입력의 입 영역을 흐리면 0.126 줄어든다.
- **(c) 성능.** FF++ c23으로 학습했을 때 제안 모델(C13)은 기준 모델(C01)보다 Celeb-DF v2에서 0.037, FaceShifter에서 0.043 높다.

![그림 1 번호판: 번호는 1절 표와 대응한다](../results/figures/fig_teaser_numbered.png)

## 1. (a) 모델 흐름: 번호 순서

| 번호 | 그림 표기 | 하는 일 | 출력 크기 |
|---|---|---|---|
| ① | Input face crop | 얼굴 랜드마크로 정렬해 자른 RGB 프레임. 같은 영상이 두 스트림에 들어간다 | 256×256×3 |
| ② | EfficientNet-B4 (RGB stream) | ImageNet으로 사전학습한 합성곱 신경망. 색·질감·형태 단서를 담은 특징 맵 F를 만든다 | F: 8×8×1792 |
| ③ | GAP → 1792-d | 전역 평균 풀링(GAP)으로 모든 위치를 평균 내어 벡터로 줄인다 | 1792 |
| ④ | SRM residual (9 channels) | 고정 SRM 고역통과 필터 3종을 R·G·B 각 채널에 적용해 미세한 질감·잡음(고주파 잔차)만 남긴다. 그림은 9채널 절댓값 평균 | 256×256×9 |
| ⑤ | HF CNN → H | 합성곱 블록 4개(stride 1·2·2·2, 16→32→48→56채널)와 1×1 합성곱으로 고주파 특징 맵 H를 만든다 | H: 32×32×56 |
| ⑥ | Region prior P̃ₖ (template) | 평균 얼굴에서 만든 5개 영역(경계 밴드·눈·코·입·피부)의 소프트 마스크. 모든 프레임에 같은 템플릿을 쓰고 32×32로 줄여 쓴다. 왼쪽 사진은 이 영역을 샘플 얼굴에 겹친 것 | 5×32×32 |
| ⑦ | ⊙ → Gated HF map, Σₖ P̃ₖ ⊙ φₖ(H) | 영역마다 1×1 합성곱 φₖ로 H를 투영하고 그 영역의 맵 P̃ₖ를 원소별로 곱한 뒤 5개를 더한다. 그림은 채널 방향 L2 크기 | 32×32×56 |
| ⑧ | Fusion T → GAP → 128-d | 합성곱 블록 2개(stride 2)로 8×8×128 맵을 만든 뒤 GAP로 벡터화한다 | 128 |
| ⑨ | Concat · Linear → Fake (score) | 두 벡터를 이어 붙인 1920차원 특징을 선형 분류기에 넣고 softmax로 조작 점수를 낸다. 예시 프레임의 점수는 1.00 | 2 (원본/조작) |
| ⑩ | Conv block (3×3) | 합성곱 블록의 구성: 3×3 합성곱 → 배치 정규화(BN) → ReLU. HF CNN은 4개, T는 2개 | — |

**흐름 요약.** ① → ② → ③이 RGB 경로, ① → ④ → ⑤ → ⑦ → ⑧이 HF 경로다. ⑥은 ⑦의 게이트 입력이고, ③과 ⑧이 ⑨에서 만난다. 이 흐름은 논문 식 (1) ŷ = W · [GAP(F) ; GAP(T(Σₖ P̃ₖ ⊙ φₖ(H)))]과 같다.

## 2. (b) 테스트 시 개입 읽는 법

- **무엇을 했나.** 학습이 끝난 C13(시드 3개)에서 테스트할 때만 경로 하나를 끄거나 입력 영상의 한 영역을 지우고, Celeb-DF v2 프레임 AUC의 변화(ΔAUC = 개입 후 − 개입 전)를 쟀다. 값은 시드 3개 평균이다.
- **위 사진(HF off).** HF 스트림의 영역 게이트 출력을 모두 0으로 두었다. ΔAUC −0.005. 고주파 경로가 최종 판단에 주는 기여가 작다.
- **아래 사진(입 영역 흐림).** 입 영역(프레임별 랜드마크로 만든 마스크, 없으면 템플릿)을 가우시안 블러(σ = 4, 가장자리 2 px 페더)로 지웠다. 붉은 점선이 지운 영역이다. ΔAUC −0.126. HF 스트림을 꺼도 거의 변하지 않으므로, 이 하락은 주로 RGB 스트림이 입 주변 내용에 의존하기 때문으로 해석된다.
- 사진은 Celeb-DF v2 합성 영상 한 프레임(id32\_id33\_0004, 프레임 261)이고, ΔAUC는 테스트 집합 전체(518영상)에서 계산했다.

## 3. (c) 성능 읽는 법

- C01은 RGB 스트림만 쓰는 기준 모델(EfficientNet-B4), C13은 제안 모델이다. 둘 다 FF++ c23으로 같은 레시피·시드 3개로 학습했다.
- 막대 길이는 AUC 0.5(무작위 수준)부터 잰다. 아래 눈금이 0.5–0.8이다.
- **Celeb-DF v2**(학습에 쓰지 않은 데이터셋): 0.704 → 0.741, ΔAUC +0.037(계층적 부트스트랩, Holm 보정 p = 0.028). 사전 등록 1차 비교다.
- **FaceShifter**(학습에 쓰지 않은 조작): 0.609 → 0.651, ΔAUC +0.043(보정 전 p = 0.012).
- ΔAUC는 반올림 전 평균으로 계산했다. 그래서 표시값끼리 뺀 값(FaceShifter 0.651 − 0.609 = 0.042)과 ΔAUC(+0.043)는 0.001 다를 수 있다.

## 4. 핵심 메시지

제안 모델은 학습 분포 성능을 유지하면서 교차 데이터셋 AUC를 유의하게 높였다. 그러나 (b)의 개입 결과는 이 향상이 영역 게이트 HF 경로 자체보다, 이중 스트림 학습이 바꾼 RGB 표현에서 왔을 가능성을 시사한다. (논문 3.4절, 4절)

## 5. 표기 규칙

| 모양·색 | 뜻 |
|---|---|
| 파란 사다리꼴 | RGB 스트림의 신경망 블록. 오른쪽으로 좁아지는 모양은 공간 해상도가 줄어드는 것을 뜻한다 |
| 주황 사다리꼴 | HF 스트림의 신경망 블록(HF CNN, 융합 블록 T) |
| 회색 직육면체 | 특징 텐서. 위의 숫자는 높이×너비×채널, 기울임 글자 F·H는 논문 식 (1)의 기호 |
| 둥근 회색 상자 | 연산 블록(GAP, 결합·선형 분류기) |
| 원 안의 점(⊙) | 원소별 곱. 여기서는 영역 사전 맵으로 HF 특징을 게이팅한다 |
| 사진·열지도 | 실제 샘플 영상과 학습된 모델(C13, 시드 0)의 중간 출력 |
| 빨간 글씨 | 모델 출력과 핵심 수치 |
| 점선 상자·점선 | 합성곱 블록 확대 설명과 그 연결선 |
| 꺾인 화살표 | 데이터 흐름. 입력은 두 갈래로 나뉘고, HF 벡터는 위로 올라가 분류기에서 RGB 벡터와 합쳐진다 |

## 6. 기호·약어

| 기호·약어 | 풀이 |
|---|---|
| RGB | 컬러 영상의 빨강·초록·파랑 채널. RGB 스트림은 원래 영상을 그대로 보는 경로 |
| HF | high-frequency, 고주파. 영상의 미세한 질감·잡음 성분 |
| SRM | Spatial Rich Model. 영상 위조 분석에 쓰는 고정 고역통과 필터 묶음 |
| CNN | 합성곱 신경망(convolutional neural network) |
| GAP | 전역 평균 풀링(global average pooling). 특징 맵의 모든 위치를 평균 내어 벡터로 만든다 |
| BN | 배치 정규화(batch normalization) |
| ReLU | 음수를 0으로 바꾸는 활성화 함수 |
| F, H | RGB 특징 맵, 고주파 특징 맵(논문 식 (1)) |
| P̃ₖ | 영역 k(경계 밴드·눈·코·입·피부)의 사전 맵. 0–1 값의 부드러운 마스크 |
| φₖ | 영역 k 전용 1×1 합성곱(투영) |
| T | 융합 합성곱 블록 |
| ⊙, Σₖ | 원소별 곱, 5개 영역에 대한 합 |
| score | 모델이 낸 조작 점수(softmax 확률). (c)의 p는 통계 검정의 p값이다 |
| AUC | ROC 곡선 아래 면적. 0.5는 무작위, 1은 완벽한 판별 |
| ΔAUC | 두 조건의 AUC 차이(개입 후 − 개입 전, 또는 C13 − C01) |
| FF++ c23 | FaceForensics++의 c23(가벼운 압축) 판. 학습에 사용 |
| Celeb-DF v2 | 학습에 쓰지 않은 다른 딥페이크 데이터셋(교차 데이터셋 평가) |
| FaceShifter | FF++에 들어 있지만 학습에서 뺀 조작 기법(미학습 조작 평가) |
| C01, C13 | 실험 조건 코드. C01 = RGB만 쓰는 기준 모델, C13 = 제안 모델 |
| Holm 보정 | 여러 비교를 함께 검정할 때 p값을 보수적으로 조정하는 방법 |
| 계층적 부트스트랩 | 시드와 테스트 영상을 다시 뽑아 차이의 신뢰구간과 p값을 구하는 방법 |

## 7. 그림에서 생략한 요소

- **학습 때만 쓰는 보조 헤드와 손실.** RGB 밀집 보조 헤드(16×16 특징에서 1×1 합성곱)와 HF 헤드(H에서 1×1 합성곱), 손실 CE_dense·MIL_RGB·MIL_HF는 추론에 쓰이지 않아 뺐다. 전체 구조는 `results/paper/fig_architecture.pptx`에 있다.
- **HF 브랜치 안의 공유 1×1 합성곱 φ.** H에 포함된 것으로 보고 따로 그리지 않았다. 영역별 투영 φₖ는 게이트된 맵의 식에 나온다.
- **구현 세부.** 사전 맵의 해상도 변환(64×64 → 32×32 평균 풀링), SRM의 fp32 계산, 입력 정규화.

## 8. 레이아웃 규칙과 자동 점검 결과

- 두 행의 중심선(RGB y = 0.84 in, HF y = 2.02 in)에 모든 블록의 앞면 중심을 맞췄다.
- HF 행 8개 요소 사이 간격은 모두 같다(0.141 in). RGB 행도 같은 간격을 쓴다.
- 왼쪽 끝선(x = 1.12 in)은 EfficientNet-B4·SRM 잔차·영역 사전 오버레이가, 오른쪽 끝선(x = 5.22 in)은 분류기·GAP·확대 상자가 공유한다.
- 게이트(⊙)의 중심과 5개 사전 맵 묶음의 중심이 같은 x(3.061 in)에 있어 연결 화살표가 수직이다.
- 같은 행의 캡션은 같은 기준선에 놓았다(HF 행, 하단 행과 (c)의 눈금).
- 자동 점검: 서로 다른 요소의 겹침, 화살표의 요소 관통, 선 교차, 여백 위반이 모두 0건이다(`results/figures/fig_teaser_qa.txt`).

## 9. 캡션

**국문**

**그림 1.** 제안 모델 개요와 핵심 결과. (a) 입력 얼굴 영상은 RGB 스트림(EfficientNet-B4, 특징 맵 F)과 고주파(HF) 스트림(SRM 잔차 9채널 → HF CNN, 특징 맵 H)으로 처리된다. H는 영역별 1×1 투영 φₖ를 거쳐 5개 영역 사전 맵 P̃ₖ(템플릿)와 원소별로 곱해져 합산되고, 융합 블록 T와 전역 평균 풀링(GAP)을 거쳐 RGB 벡터와 결합된 뒤 선형 분류기가 조작 점수를 출력한다. 합성곱 블록은 3×3 합성곱–배치 정규화–ReLU로 구성된다. (b) 학습된 모델에 대한 테스트 시 개입(Celeb-DF v2, 3개 시드 평균): HF 스트림을 비활성화하면 AUC가 0.005 감소하지만, 입 영역을 폐색하면 0.126 감소한다. (c) FF++ c23으로 학습한 모델의 프레임 단위 AUC(막대는 무작위 수준 0.5에서 시작): 교차 데이터셋 Celeb-DF v2에서 0.704 → 0.741(Holm 보정 p = 0.028), 미학습 조작 FaceShifter에서 0.609 → 0.651(p = 0.012).

**English**

Figure 1. Overview of the proposed detector and key results. (a) The aligned face crop is processed by an RGB stream (EfficientNet-B4, feature map F) and a high-frequency (HF) stream (9-channel SRM residual → HF CNN, feature map H). H is projected per region by 1×1 convolutions φₖ, multiplied element-wise by the five template region priors P̃ₖ and summed; the fusion block T and global average pooling (GAP) turn it into a vector that is concatenated with the RGB vector, and a linear classifier outputs the manipulation score. Each conv block is 3×3 conv–BN–ReLU. (b) Test-time interventions on the trained model (Celeb-DF v2, mean of three seeds): disabling the HF stream lowers AUC by 0.005, whereas occluding the mouth region lowers it by 0.126. (c) Frame-level AUC after FF++ c23 training (bars start at chance, 0.5): Celeb-DF v2 0.704 → 0.741 (Holm-corrected p = 0.028); FaceShifter 0.609 → 0.651 (p = 0.012).

## 10. 파일과 편집 방법

| 파일 | 용도 |
|---|---|
| `results/figures/fig_teaser.png`(400 dpi), `.pdf`(벡터) | 논문에 바로 넣는 그림. 2단 전체 폭 17 cm 기준으로 설계했다 |
| `results/paper/fig_teaser.pptx` 슬라이드 1 | 편집용 원본. 그림 전체가 그룹 하나이며 1.7배 크기로 그려져 있다. 그룹을 선택하고 마우스 오른쪽 → '그림으로 저장'(SVG·EMF·PNG). 논문에 17 cm 폭으로 넣으면 글자가 설계 크기 6–7.5 pt가 된다 |
| 슬라이드 2–3 | 이 문서의 요약(흐름·표기 규칙, (b)·(c) 읽는 법, 핵심 메시지) |
| `results/figures/fig_teaser_numbered.png` | 번호판(설명용) |
| `scripts/fig_teaser_assets.py` | 샘플 이미지와 모델 중간 출력 추출(C13 시드 0 추론, GPU 필요) |
| `scripts/fig_teaser.py`, `scripts/fig_teaser_guide.py` | 레이아웃·렌더링·자동 점검, 설명 슬라이드와 이 문서 생성 |

다시 만들기: `.venv/bin/python scripts/fig_teaser.py`(자산을 바꿨으면 먼저 `scripts/fig_teaser_assets.py`). 글꼴은 그림이 Times New Roman, 설명 슬라이드가 Arial + 맑은 고딕이다. ⊙ 기호는 도형으로 그려 글꼴과 무관하고, 식 안의 ⊙ 글자는 PowerPoint가 대체 글꼴로 표시한다.

## 11. 근거 자료

| 내용 | 근거 |
|---|---|
| 구조·크기 | `src/models/detector.py`, `src/models/hf_branch.py`, `configs/conditions/C13.yaml`(게이트 Gₖ = P̃ₖ, HF 항만 융합) |
| 영역 사전 맵 | `src/data/priors.py`(경계 밴드 o = −4, d = 12, 기관 팽창 r = 10, σ = 4, 템플릿 랜드마크) |
| 샘플 | (a) FF++ c23 테스트 Deepfakes 608\_675 프레임 1009, (b) Celeb-DF v2 id32\_id33\_0004 프레임 261 |
| (b) 수치 | `results/summary/region_deltas.csv`(C13, CDFv2-test, ko:all, occ-blur:mouth, 시드 3개 평균) |
| (c) 수치 | `results/summary/stats_primary.csv`(P1, frame) |

## 변경 이력

| 날짜 | 내용 |
|---|---|
| 2026-10-24 | 초판. 그림 정렬 재설계(레이아웃 엔진·자동 점검), 표기를 논문 식 (1)과 통일(F, H, φₖ, P̃ₖ), (a) 출력 표기를 score로 바꿔 (c)의 p값과 구분, (c)에 0.5–0.8 눈금 추가, 설명 슬라이드 2–3 추가 |
