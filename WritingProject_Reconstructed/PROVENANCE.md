# 보고서 경로 적용 변경 내역

기준: 이전 DMFont_Reconstructed.zip 및 사용자가 제공한 디렉터리 표. 이전 재구축의 원본/수정/신규 구분은 PROVENANCE_PREVIOUS.md에 보존하였다. 이 버전은 2025년 원본이 아니다.

- 기존 `models/ma_core.py` → `ai/WritingProject/font/DM/generator.py`: MACore 모델 정의를 이동하고 import 경로만 조정. 모델 구조 및 state_dict 이름은 변경하지 않음.
- 기존 `models/`의 다른 모델 파일 및 `modules/` → `ai/WritingProject/font/DM/`: 위치 이동 및 관련 import 경로 수정.
- 학습 진입점/트레이너/데이터/설정 및 원본 지원 파일 → `ai/WritingProject/font/DM/`.
- Inference.py 및 후처리 스크립트 → `ai/WritingProject/`.
- `project_paths.py` 신규 작성: 기본 설정 파일, 데이터/결과 경로 계산. `reconstruction.py`, `train_DM.py`, `Inference.py`, `run_font_generation_pipeline.py`에서 사용.
- `cfgs/kor_png.yaml`: train/val 경로를 보고서의 mergedfonts/val 경로로 조정. 하이퍼파라미터는 이전 재구축과 동일.
- README, .gitignore, 데이터/체크포인트 폴더 안내, smoke test 경로 갱신. 합성 테스트 데이터 및 체크포인트는 배포 ZIP에서 제외.
- 원본 README는 `ai/WritingProject/font/DM/README_UPSTREAM.md`에 보존. 원본 LICENSE, NOTICE와 저작권 표기 유지.

보고서에 상대 경로 기준이 완전히 명시되지 않아 `ai/WritingProject/font/DM`, 루트 `Font/result`, 루트 `data_example` 구조를 선택했다. 당시 전체 디렉터리를 정확히 복원했다는 뜻은 아니다.
