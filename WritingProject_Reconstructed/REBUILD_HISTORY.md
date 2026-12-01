# 손글씨 폰트 생성 프로젝트 — DMFont 재구축본

이 저장소는 2026-12-01에 제공된 `dmfont-master.zip`(ZIP comment: `488a8e823920d94ea3f544bad9fe8e34929d8c04`)과 2025년 5~6월의 프로젝트 대화 기록을 참고해 만든 **재구축본**이다. 2025년 최종 배포본 또는 당시 작성한 소스코드 원본은 아니다. NAVER의 DMFont 모델 구조와 학습 로직을 재사용하며 원래의 LICENSE, NOTICE 및 저작권 표시를 유지한다. 원래 설명은 `README.md`에 있다. 원본 DMFont와 이번 신규 구현의 차이를 공개할 때는 이 문서를 함께 첨부한다.

## 1. 근거와 변경 사항

| 항목 | 근거 / 이번 처리 |
|---|---|
| 모델 | 원본 DMFont의 `models/ma_core.py` (`MACore`), ComponentEncoder, Memory, Decoder, Discriminator, AuxClassifier 그대로 사용. 당시 자료의 `generator.py`는 제공 원본에는 없으므로 새 이름으로 원본이라고 주장하지 않는다. |
| 데이터 | 과거 기록의 PNG 기반 학습, `train_chars_png.json`, `val_seen_chars_png.json`, UTF-8 JSON 처리에 맞추어 새 PNGData adapter 작성. 원래 HDF5 코드는 보존. |
| 설정 | batch_size=4, max_iter=400000, G/D/AC 학습률 0.0002/0.0008/0.0002, 손실 가중치 pixel/GAN/FM/AC=0.1/1/1/0.1은 과거 기록에서 확인된 값. |
| 자소/attention | 한글 초성·중성·종성 3개 component head는 원본 모델에서 사용. 과거 기록의 `gen.n_heads=3`와 이 원본의 self-attention `n_heads`는 동일한 설정이라고 확인되지 않았다. 원본 C=32의 attention head는 채널 분할 조건에 맞게 2를 유지했다. |
| 검증 | 과거 기록에 `n_gen=20`, `n_font=3`, `data_example/kor/png/val3/val` 존재. 전체 실제 검증 폴더와 문자 리스트를 확보하지 못했으므로 3개 폰트는 기본값이며 변경 가능. 이번 검증은 평가 대상과 다른 참조 문자를 사용하고 자소 부족 시 해당 대상을 제외하며 L1을 기록. 학습 데이터와의 문자 중복은 사용자가 관리해야 한다. |
| 학습 재개 | 실제 당시 체크포인트 키 `generator`, `generator_ema`, `optimizer`, `step`, `discriminator`, `d_optimizer`, `aux_clf`, `ac_optimizer`를 참고. 이번 구현은 `epoch`도 저장하고 폰트/글자 인덱스 및 모델 설정의 동일성을 검증한다. 인덱스가 없는 옛 체크포인트는 안전한 학습 재개가 보장되지 않아 재개를 거부한다. |
| Best model | 2025-05-26의 기록에는 AMP 없이 검증 주기에 training G loss가 개선될 때 `best_gen.pth`를 저장하는 코드가 제시됨. 이번 구현은 검증 주기 사이 가중 평균 G loss 기준으로 체크포인트 폴더에 `best_gen.pth` 저장. 신규로 검증 L1 기준 EMA 모델 `best_val_ema.pth`도 저장. 원래 코드와 저장 기준/경로가 완전히 동일하지 않다. |
| AMP, scheduler, augmentation | 과거 도입 요청은 확인되지만 최종 반영 여부/설정 미확인. 임의로 도입하거나 당시 적용했다고 표시하지 않음. |
| 추론 | 2025-05-29 실행 기록: `python inference.py cfgs/DM/eval.yaml cfgs/data/eval/kor_png.yaml --model DM --weight result/dm_train_png_omg/checkpoints/last.pth --result_dir result/infer_test`. 이번 구현의 CLI는 제공 원본에 맞추어 새로 작성했으며 동일하지 않다. |
| 파이프라인 | PNG → Potrace → SVG → FontForge → TTF 순서와 사용자별 결과 경로는 과거 기록 기반. 새 스크립트의 threshold, 글리프 크기/폭, 검증 방식은 재구축 시 선택한 기본값. 당시 YAML 동적 생성 대신 CLI로 사용자별 경로를 전달. |
| 유사도 | 당시 사용한 공식 산식과 데이터는 미확보. 신규 `evaluate_style_similarity.py`는 동일 글자의 foreground-union pixel similarity를 계산하는 진단 도구이며 역사적 스타일 유사도 점수나 일반적인 필체 유사도를 재현하지 않는다. |

학습 데이터, 실제 80자 참조 문자 목록, 원래 YAML 전체, 원래 체크포인트(last.pth), 당시 모델의 정확한 구조 변경 내역과 TTF 결과는 포함하지 않았다. 당시 모델과 이 원본의 신경망 state_dict 키/크기가 다를 수 있어 과거 가중치가 있어도 호환성을 별도로 검증해야 한다. 원본은 DMFont의 독립 저장소 형태이고, 당시 사용했던 `DM/` 패키지 형태를 그대로 복원한 것이 아니다.

원본 `inference.py`는 Windows의 대소문자 비구분 파일시스템에서 새 `Inference.py`와 충돌하지 않도록 `inference_original.py`로 이름을 변경했고, 원본 `evaluator.py`의 import도 이에 맞췄다.

## 2. 설치

Python 3.10~3.12 권장. 가상 환경을 만들고 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에서 OS/GPU에 맞는 torch/torchvision 조합을 설치한 후 아래 명령을 실행한다.

```bash
python -m pip install -r requirements-rebuild.txt
```

GPU 학습 시 `torch.cuda.is_available()`을 확인한다. 원본 `requirements.txt`는 2022년 원본의 의존성을 보존하기 위해 남겼으므로 재구축 CLI에는 사용하지 않는다. 원본의 `train.py`, `inference_original.py` 등은 참고용으로 남겼으며 현대 환경에서 별도 검증하지 않았다.

PNG 이후 변환을 사용하려면 Potrace와 FontForge(Python 스크립팅 지원)를 설치해 PATH에 추가한다. Windows에서는 WSL/Linux 환경을 권장한다. 예: Ubuntu 계열에서 `sudo apt install potrace fontforge python3-fontforge`. 설치 가능 패키지명은 배포판별로 확인한다.

## 3. 데이터 구성

프로젝트 루트에서 명령을 실행한다. `cfgs/kor_png.yaml`의 경로는 실행 디렉터리 기준이다.

```text
 data_example/kor/png/train/
   font_A/가.png, 나.png, ...
   font_B/가.png, 나.png, ...
 data_example/kor/png/val3/val/
   font_A/검증 대상 PNG들
   font_C/검증 대상 및 참조 PNG들
 data/kor/train_chars_png.json
 data/kor/val_seen_chars_png.json
 user_input/user01/가.png, ...
```

PNG의 파일명은 한 글자의 완성형 한글이어야 한다. JSON은 `['가','나',...]` 형태의 개념적 예시이며 실제로는 JSON 문법인 `["가", "나"]`처럼 큰따옴표를 사용한다. 단일 문자열도 지원한다. 이미지는 흰 배경/검은 글씨를 가정하며 RGBA는 흰색으로 합성하고 128×128 grayscale로 맞춰 [-1,1]로 정규화한다. 글자 조합이 충분하지 않으면 원본 style-first sampler가 샘플을 못 만들 수 있다. 이 경우 데이터 구성부터 확인한다. validation 폴더의 글자 외에 같은 폰트의 참조 글자가 충분해야 한다. 실제 학습/검증 분리는 별도로 확인한다. 폰트 및 사용자 손글씨의 이용 권한을 확보하고 민감한 사용자 데이터를 커밋하지 않는다.

## 4. 학습과 학습 재개

```bash
python train_DM.py dm_train_png_omg cfgs/kor_png.yaml --device auto --max-iter 100
python train_DM.py dm_train_png_omg cfgs/kor_png.yaml --device auto --resume result/dm_train_png_omg/checkpoints/last.pth
```

첫 번째 명령은 데이터가 준비된 경우 100 step 테스트 학습을 한다. 배치 크기/검증 주기는 설정으로 조정한다. 실제 400,000 step 학습에는 적절한 GPU와 충분한 데이터가 필요하다. 배치 크기는 최소 2(원본 Decoder의 BatchNorm 때문에)이다.

```text
result/dm_train_png_omg/
  train.log
  images/
  runs/
  checkpoints/
    last.pth             # 전체 상태: 학습 재개 가능
    best_gen.pth         # generator state_dict, training G loss 기준
    best_val_ema.pth     # 검증 L1 기준 EMA state_dict, 유효 검증 대상이 있을 때만 생성
```

신뢰하는 출처의 모델 파일만 사용한다. 이 재구축본은 `torch.load(..., weights_only=True)`를 사용한다. 옛 가중치가 strict load에 실패하면 강제로 무시하지 말고 원본 아키텍처를 확인한다.

## 5. 추론 / 2350자 생성

```bash
python Inference.py --checkpoint result/dm_train_png_omg/checkpoints/last.pth --user-png-dir user_input/user01 --output result/infer_test/user01 --device auto
```

기본 대상 문자는 KS X 1001의 한글 2,350자이다(실제 EUC-KR 코드 범위에서 추출). `--ref-chars ref_chars.json`으로 실제 입력 목록을 검증하거나 `--target-chars targets.json`으로 작은 대상 집합을 지정할 수 있다. 원본 DMFont의 dynamic/skip memory는 필요한 자소가 없으면 디코딩할 수 없으므로 생성 전 `coverage.json`을 만들고 기본적으로 오류를 보고한다. `--allow-partial`을 명시하면 생성 가능한 대상만 생성한다. 누락 자소를 임의로 대체하지 않는다. 전체 글자 생성에는 모든 필요 자소에 대한 참조가 있어야 한다. 입력 80자 목록은 당시 원본을 별도로 찾아야 한다.

## 6. 통합 파이프라인

```bash
python run_font_generation_pipeline.py --checkpoint result/dm_train_png_omg/checkpoints/last.pth --user-png-dir user_input/user01 --user-id user01 --png-only
```

`--png-only`를 빼면 PNG → SVG → TTF까지 실행한다. 새 출력 디렉터리/사용자 ID를 사용해야 이전 결과와 섞이지 않는다. PNG 결과가 `result/infer_test/user01/`, SVG가 `svg/`, TTF가 `user_font.ttf`로 저장된다. 단계별로 실행할 수도 있다.

```bash
python convert_to_svg.py result/infer_test/user01 --output-dir result/infer_test/user01/svg
fontforge -lang=py -script generate_font.py result/infer_test/user01/svg result/infer_test/user01/user_font.ttf
python evaluate_style_similarity.py result/infer_test/user01 user_input/user01
```

FontForge 글리프 크기/기준선은 재구축 기본값이며, 글리프 곡선/획 두께, 폰트 메트릭, 글자별 자간, TTF 설치 여부를 실제로 검증하고 개선해야 한다. 신규 진단 점수는 같은 글자끼리 비교한 픽셀 점수이지 스타일 품질 평가의 대체 수단이 아니다.

## 7. 테스트와 한계

```bash
python tests/smoke.py
```

2026-12-01 Python 환경의 PyTorch 2.10.0+cpu / torchvision 0.25.0+cpu에서 작은 합성 데이터(27개 글자명, 실제 손글씨가 아닌 사각형 이미지, C=4, batch=2)로 테스트했다. 학습 1 step, G/D/AC 업데이트, 검증, last.pth 저장, 해당 모델로 PNG 2장 생성, 체크포인트 재개 후 step=2 저장을 완료했다. 2350개 대상 문자 목록이 중복 없이 구성되는 것도 확인했다. 모든 Python 파일 문법 검사 통과. 로그는 `TEST_RESULTS.txt`에 있다.

**검증하지 않은 항목:** 실제 C=32 모델의 전체 규모 GPU 학습, 사용자 참조 80자로 실제 2350자 전량 추론, 손글씨 스타일 품질, 과거 체크포인트 호환, Potrace/FontForge 실행 및 TTF 설치, 실제 서비스 통합. 현재 환경에는 Potrace와 FontForge가 없어 SVG/TTF 실행 검증을 하지 못했다. 데이터가 확보될 때까지 실제 모델의 학습 성과를 주장하지 않는다.
