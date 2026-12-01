# 파일 출처 구분

원본 dmfont-master.zip 기준 바이트 비교. 원본 LICENSE, NOTICE 및 저작권 표기를 유지함.

## 원본에서 수정한 파일
- `.gitignore`
- `evaluator.py` (원본 추론 모듈 import 경로만 변경)
- `datasets/data_utils.py`
- `datasets/kor_dataset.py`
- `models/memory.py`
- `models/modules/self_attention.py`
- `trainer.py`

## 신규 작성 파일
- `Inference.py`
- `README_REBUILD.md`
- `TEST_RESULTS.txt`
- `cfgs/kor_png.yaml`
- `convert_to_svg.py`
- `convert_to_svg.sh`
- `datasets/png_data.py`
- `evaluate_style_similarity.py`
- `generate_font.py`
- `reconstruction.py`
- `requirements-rebuild.txt`
- `run_font_generation_pipeline.py`
- `tests/smoke.py`
- `train_DM.py`
- `PROVENANCE.md` (이 파일)

## 이름만 변경한 원본 파일
- `inference.py` → `inference_original.py` (Windows 파일명 충돌 방지, 내용 동일)

## 나머지 원본 파일
나머지는 제공 원본의 파일을 그대로 유지했다.
