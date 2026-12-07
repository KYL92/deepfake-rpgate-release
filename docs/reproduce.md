# 처음부터 재현하기

## 0. 환경

- Linux, Python 3.12, NVIDIA GPU(bf16 지원, 메모리 8 GB 이상). 사용한 환경: RTX 5090, CUDA 12.8, PyTorch 2.11, timm 1.0.30.
- `pip install -r requirements.txt`. 정확히 같은 버전이 필요하면 `requirements-lock.txt`를 쓰세요.
- `scripts/verify_env.sh`로 설치 상태와 GPU를 확인할 수 있습니다.

## 1. 데이터 준비

데이터셋은 각 제공처의 이용 동의를 받은 뒤 내려받습니다. 기본 위치는 저장소 아래 `datasets/`이고, 다른 곳에 두려면 환경변수 `DF_DATA_ROOT`로 알려 줍니다.

```
datasets/
  FF++/
    splits/{train,val,test}.json                       공식 분할(720/140/140 ID)
    original_sequences/youtube/c23/videos/*.mp4
    manipulated_sequences/{Deepfakes,Face2Face,FaceSwap,NeuralTextures,FaceShifter}/c23/videos/*.mp4
    manipulated_sequences/<조작>/masks/videos/*.mp4      C19(마스크 감독)에만 필요
  Celeb-DF-v2/
    List_of_testing_videos.txt
    Celeb-real/  Celeb-synthesis/  YouTube-real/
  derived/                                              전처리 결과가 여기에 생깁니다(DF_DERIVED_ROOT로 변경 가능)
```

분할이 올바른지 확인: `python scripts/check_ffpp_splits.py datasets/FF++ c23`

## 2. 얼굴 랜드마크 모델

`models/`에 세 파일을 둡니다(다른 위치는 `DF_MODELS_DIR`).

| 파일 | 출처 | sha256 앞 16자리 |
|---|---|---|
| `shape_predictor_81_face_landmarks.dat` | github.com/codeniko/shape_predictor_81_face_landmarks | 8cae4375589dd915 |
| `shape_predictor_68_face_landmarks.dat` | dlib.net 모델 파일 | fbdc2cb80eb9aa7a |
| `face_landmarker.task` | Google MediaPipe Face Landmarker | 64184e229b263107 |

## 3. 전처리

영상을 순서대로 읽어 얼굴을 찾고, 81점 랜드마크로 DeepfakeBench 방식(5점 정렬, 256×256) 크롭을 만듭니다.
결과는 `datasets/derived/`에, 프레임 목록(매니페스트)은 `data/manifests/`에 저장됩니다. 이미 처리한 영상은 건너뜁니다.

```bash
python scripts/preprocess.py --set FFc23 --workers 12
python scripts/preprocess.py --set CDFv2 --workers 12
python scripts/build_template.py --manifest data/manifests/ffc23.csv   # 평균 얼굴 템플릿 (datasets/derived/templates/sdf_BT.npy)
python scripts/qa_data.py --manifests data/manifests/ffc23.csv data/manifests/cdfv2_test.csv --tag full   # 선택: 데이터 점검 보고서
python scripts/p0_mask_regions_train.py --split train --band-o -4 --band-d 12 --thr 0   # C19만: 조작 마스크(값 ≠ 0)로 부위 라벨 만들기
python scripts/p0_mask_regions_train.py --split val --band-o -4 --band-d 12 --thr 0
```

작게 먼저 해 보려면 `--subset smoke`(조작별 일부 영상)로 전처리하고 `scripts/run_smoke.sh`를 실행하세요.

## 4. 학습

```bash
# 한 조건, 한 시드
python -m src.train --config configs/base.yaml configs/conditions/C13.yaml --set run.seed=0 --run-id S1_C13_FFc23_s0

# 기준 모델
python -m src.train --config configs/base.yaml configs/conditions/C01.yaml --set run.seed=0 --run-id R0_C01_FFc23_s0

# 전체 Tier 1 (54회, 한 번에 하나씩, 끝난 실행은 건너뜀)
scripts/run_tier1.sh all

# 저널 원고의 추가 실험 (모두 시드 3개, 끝난 실행은 건너뜀)
scripts/run_e3.sh      # Xception으로 C01·C02·C13·C16·C23 반복 (15회)
scripts/run_e7.sh      # 보조 손실 대조군 C01A (3회)
scripts/run_e8.sh      # C01AX, 그리고 ResNet-50·ConvNeXt-T로 C01·C01A·C13·C23 (27회)
scripts/run_e12.sh     # FF++ c40 평가와 7가지 화질 저하 평가 (학습 없음)
```

- ConvNeXt-T는 공통 학습률(2×10⁻⁴)로는 기준 모델이 학습 데이터에도 맞지 않아, 5×10⁻⁵로 다시 학습했습니다.
  첫 시도 12회는 `runs_failed/`에 그대로 남겼습니다.

- 결과는 `runs/<run_id>/`에 저장됩니다: `config.yaml`(실제 쓴 설정), `val_log.csv`(검증 AUC 기록), `ckpt_best.pth`, `scores/`(평가 점수), `perf.json`(속도·메모리), `tb/`(텐서보드).
- 학습이 중간에 끊겨도 같은 명령을 다시 실행하면 `ckpt_last.pth`에서 이어서 학습합니다.
- `configs/base.yaml`의 `system.mem_fraction`은 공유 GPU에서 메모리 상한을 두려고 넣은 값입니다. 혼자 쓰는 GPU라면 늘려도 됩니다.

## 5. 해석 실험과 결과 정리

```bash
scripts/eval_all.sh                        # 모든 실행에 부위 차단·마스크 교체·폐색·Grad-CAM 평가
python scripts/collect_results.py          # results/summary/*.csv
python scripts/stats_tier1.py --pair "P1=S1_C13_FFc23_s*:R0_C01_FFc23_s[0-2]" \
    --pair "P2=S1_C13_FFc23_s*:S1_C14_FFc23_s*" --pair "P3=S1_C13_FFc23_s*:S1_C16_FFc23_s*" \
    --pair "P4=S1_C13_FFc23_s*:S1_C23_FFc23_s*" --sets CDFv2-test FFc23-test FSh-test --tag primary
```

## 6. 그림과 표

```bash
python scripts/fig_tier1.py                # 조건별 AUC 그림
python scripts/table_ablation.py           # 절제 실험 표
python scripts/table_comparison.py         # 성능 비교표
python scripts/fig_teaser_assets.py        # 그림 1 재료(학습된 C13 체크포인트와 데이터 필요)
python scripts/fig_teaser.py               # 그림 1 PNG/PDF/PPT와 설명 문서
python scripts/fig_architecture_pptx.py    # 모델 구조도 PPT
```

저널 원고(MDPI *Biomimetics* 투고본)의 표와 그림:

```bash
python scripts/journal_analysis.py --stats          # results/summary/journal_*.csv, stats_journal_*.csv
                                                    # (실행별 AUC, 검증·체크포인트 평균·오라클 선택 비교, 백본별 Holm 검정)
python scripts/journal_tables_tex.py                # 표 2–4의 숫자 (LaTeX 표 초안)
python scripts/fig_journal.py --plain --out results/paper_figures   # 그림 2(시험 시 개입), 그림 3(백본 비교)
python scripts/fig_prior_assets.py                  # 그림 1의 부위 윤곽선·흑백 마스크 (데이터 필요)
python scripts/fig_teaser.py --journal --plain      # 그림 1 구조도 (fig_teaser_assets.py 결과 필요)
```

- 원고의 표와 그림은 실험 코드 대신 이름을 씁니다(C13 → RP-Gate 등). 대응표는 [conditions.md](conditions.md)에 있습니다.
- 그림 스크립트는 글자 겹침을 자동 점검하고, 겹침이 있으면 실패로 끝납니다.

## 소요 시간 참고 (RTX 5090, 다른 사용자와 GPU 공유)

| 작업 | 시간 |
|---|---|
| FF++ c23 + Celeb-DF v2 전처리 | 수 시간(CPU 12코어) |
| 학습 1회 (10 epoch) | 약 1.0–1.5시간 |
| Tier 1 전체 54회 | 약 63 GPU 시간 |
