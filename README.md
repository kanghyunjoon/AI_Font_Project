### 초기 모델 DeepSVG 파이프라인

svg_tokenizer.py 를 통해 png를 토큰으로 변환 후  potrace로 svg생성 -> 결과값train.pkl, val.pkl, test.pkl

train_stylized_model.py로 학습

사용자 손글씨 이미지 기반 스타일벡터 추출
extract_style_vector.py 작성

사용자 손글씨 이미지를 받아 grayscale 변환 후 모델에 입력
style_vector 추출 완료

style_vector 기반 토큰 시퀀스 생성
generate_stylized_svg.py

토큰 시퀀스를 SVG로 변환 시도 --> SVG 디코딩 문제 발생 

tokens_to_svg.py

### DMFont 파이프라인

데이터 전처리
dataset.py-> 이미지 로딩 및 폰트 분류, 참조 문자 선정, 한글 자소 정보 매칭, 생성 가능한 목표 문자 선정, 학습데이터 구성

train_DM.py-> 학습 환경 설정 및 이미지 전처리 방식 정의, 또한 데이터 증강 코드 추가 

↓

comp_encoder.py -> 자소별 특징 추출

memory.py ->  폰트별 자소 특징, 학습 가능한 자소 공통 특징

decoder.py -> 자소 특징 조합 및 글자 이미지 생성

↓

discriminator.py-> 폰트 및 문자 조건부 진위 평가

aux_classifier.py-> 자소 특징 분류

↓

trainer.py-> 학습 루프 시작, 학습 모델 완성


사용자에게 받은 80 글자의 이미지와 학습된 모델을 바탕으로 2350자를 생성.

↓

Potrace를 활용해 PNG를 SVG로 변환

↓

스타일 유사도 평가

↓

FontForge를 활용해 SVG를 TTF로 변환하여 완성



FontData는 학습에 사용된 데이터들의 압축 파일.
