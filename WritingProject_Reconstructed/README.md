# Own My Geul — DMFont AI 모듈 재구축 (보고서 경로 적용)

2025년 졸업 프로젝트 보고서의 AI 모듈 및 데이터 디렉터리 표를 기준으로, 앞서 재구축한 DMFont 코드를 재배치한 버전이다. 당시 원본이나 최종 배포본이 아니다. 제공된 NAVER DMFont 원본의 모델과 라이선스를 보존하고, PNG 학습/추론 및 폰트 생성 스크립트는 재구축 코드이다.

## 구조

```text
WritingProject_Reconstructed/
├── ai/WritingProject/
│   ├── font/DM/
│   │   ├── trainer.py
│   │   ├── memory.py
│   │   ├── generator.py
│   │   ├── discriminator.py
│   │   ├── decoder.py
│   │   ├── comp_encoder.py
│   │   ├── aux_classifier.py
│   │   ├── train_DM.py
│   │   ├── cfgs/kor_png.yaml
│   │   ├── datasets/
│   │   ├── modules/
│   │   └── utils/ (및 기타 지원 파일)
│   ├── Inference.py
│   ├── run_font_generation_pipeline.py
│   ├── convert_to_svg.py
│   ├── convert_to_svg.sh
│   ├── generate_font.py
│   └── evaluate_style_similarity.py
├── Font/result/dm_train_png_omg/checkpoints/
│   └── README.md (last.pth는 학습 시 생성)
├── data_example/kor/png/
│   ├── mergedfonts/
│   └── val/
├── user_input/
├── tests/smoke.py
├── requirements-rebuild.txt
├── LICENSE
└── NOTICE
```

보고서의 상대 경로에는 공통 기준 디렉터리가 명시되지 않았다. 이 재구축에서는 `WritingProject/font/DM`을 `ai` 아래에 두고 `Font/result` 및 `data_example`은 프로젝트 루트 아래에 두었다. `generator.py`에는 제공된 원본 `models/ma_core.py`의 MACore를 옮겼다. 클래스 및 state_dict 이름은 유지했으며 과거의 generator.py 원본이라고 주장하지 않는다. 모델 및 데이터의 기본 경로는 실행 위치가 아닌 프로젝트 루트 기준으로 계산한다. 명시적으로 전달하는 CLI 경로는 현재 작업 디렉터리 기준이다.

## 실행

Python 3.10~3.12 권장. PyTorch와 torchvision은 플랫폼 및 GPU에 맞는 조합으로 설치한다. 아래 명령은 압축을 해제한 프로젝트 루트에서 실행한다.

```bash
python -m pip install -r requirements-rebuild.txt
```

데이터는 `data_example/kor/png/mergedfonts/<폰트명>/<한글>.png` 및 `data_example/kor/png/val/<폰트명>/<한글>.png`에 넣는다. 같은 디렉터리의 `train_chars_png.json`, `val_seen_chars_png.json`을 실제 분할에 맞춰 준비한다. 예시 JSON 형식은 `["가", "나"]`이며, 실제 학습에는 충분한 문자 및 자소 조합이 필요하다. 원래 데이터, 문자 목록 및 가중치는 미확보이다. 이미지 입력은 흰 배경/검은 글씨를 가정한다. 모델 입력은 128×128 grayscale이다.

테스트 학습 및 전체 학습:

```bash
python ai/WritingProject/font/DM/train_DM.py --max-iter 100
python ai/WritingProject/font/DM/train_DM.py
```

기본 배치 4, 최대 400000 step, G/D/AC 학습률 0.0002/0.0008/0.0002. 상세 설정은 `ai/WritingProject/font/DM/cfgs/kor_png.yaml`. 실제 100 step 및 전체 학습에는 충분한 실데이터와 GPU 권장. 학습 재개는 동일 폰트/문자 인덱스 및 모델 설정이 필요하다.

```bash
python ai/WritingProject/font/DM/train_DM.py --resume Font/result/dm_train_png_omg/checkpoints/last.pth
```

학습 성공 시 `Font/result/dm_train_png_omg/checkpoints/last.pth` 저장. 기본 추론 체크포인트도 동일 위치. 입력 PNG와 필요 자소가 충분해야 한글 2350자를 생성할 수 있다. 원래 80자 참조 목록은 확보되지 않았다. 부족하면 coverage.json을 기록하고 오류를 보고한다. `--allow-partial` 옵션은 직접 추론 시 생성 가능한 문자만 출력한다.

```bash
python ai/WritingProject/Inference.py --user-png-dir user_input/user01 --output Font/result/infer_test/user01
```

통합 파이프라인은 신규 사용자 ID/출력 디렉터리를 사용한다. PNG만 생성하려면:

```bash
python ai/WritingProject/run_font_generation_pipeline.py --user-png-dir user_input/user02 --user-id user02 --png-only
```

`--png-only`를 빼면 Potrace와 FontForge(Python 스크립팅 지원)를 PATH에서 찾아 SVG 및 TTF를 생성한다. Windows에서는 WSL/Linux 환경 권장. `evaluate_style_similarity.py`는 별도로 실행하는 동일 문자 픽셀 비교 진단 도구이며 과거 유사도 점수의 산식을 재현하지 않는다.

## 테스트 및 한계

```bash
python tests/smoke.py
```

합성 27자 데이터와 축소 모델로 CPU 학습/검증, 체크포인트 저장, PNG 2장 추론 및 학습 재개, 2350자 목록과 경로를 검사한다. 테스트는 임시 경로에 데이터를 생성하고 정리한다. 실제 손글씨 품질, 전체 2350자 추론 및 SVG/TTF 변환은 미검증이다. 원본의 train.py, inference_original.py 등은 참고용으로 보존했고 현재 실행 지원 대상은 train_DM.py와 Inference.py이다. 2025년 last.pth, 실제 데이터, 정확한 최종 수정사항은 복원하지 못했다. AMP/scheduler/augmentation은 최종 적용 여부가 불명확하여 도입하지 않았다. 자세한 이전 재구축 근거는 REBUILD_HISTORY.md (이전 경로 및 명령은 현재 버전에서 사용하지 않음), PROVENANCE_PREVIOUS.md 및 PROVENANCE.md를 참조한다.
