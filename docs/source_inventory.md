# 코드 출처와 재사용 범위

| 보존 자료 | 역할·의존성 | 정리본 적용 |
|---|---|---|
| extract_selected_images.py | Python 표준 라이브러리, 분할 ZIP·선별 매니페스트 | ZIP 스트림과 파일 매칭 코드 유지, 경로 상대화 |
| build_yolo_dataset.py | 표준 라이브러리, 매니페스트·영상별 CSV·선별 이미지 | split 및 좌표 검사, 라벨 생성 로직 유지 |
| 01_sample_data_check.ipynb.ipynb | JSON/PM 코드 분석, IoU 중복 제거, 영상 단위 분할 시안 | 필요한 코드 발췌, 로컬 절대경로·저장 출력·영상 식별값 제거 |
| final_mvp_app.py | Streamlit·PyTorch·YOLO·Pillow·pandas·NumPy, Baseline | MVP 동작과 CSV 출력 유지, 가중치 설정 분리 |
| final_mvp_app_v2.py | Streamlit·YOLO·Pillow·pandas, Fine-tune V2/Baseline | 모델 선택 유지, PIL RGB 입력으로 전달 |
| runs의 args.yaml 및 results.csv | 9개 학습 설정과 지표 | 경로를 당시 프로젝트 상대경로로 정리하고 CSV 보존 |
| outputs의 오류 분석 및 추론 기록 | 평가 집계와 샘플 단위 기록 | 집계 및 비교표 선별, 탐지·미검출 코드 원본은 미발견 |

src/models.py와 src/inference.py는 이번 정리에서 추가했습니다. 독립 학습 실행 코드, Balanced V2/V4 데이터 생성 코드, 오류 분석 실행 코드는 보존 소스에서 확인되지 않았습니다. 모델 입력과 설정은 학습 기록에서 확인할 수 있습니다.

원본 노트북의 압축 실험 및 겹치는 분석 시안, 임시 체크포인트·PID·로그·캐시, 실제 CCTV 이미지와 이미지 단위 검출 CSV, 데이터셋과 전체 가중치, 환경 파일 및 팀 통합 서비스 소스는 공개본에서 제외했습니다. 혼동행렬과 학습 그래프는 집계 지표만 표시하는 그림을 선별했습니다.
