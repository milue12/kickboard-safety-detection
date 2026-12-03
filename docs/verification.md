# 로컬 실행 검증

정리본을 기존 kickboard-yolo Conda 환경에서 2026-12-03에 검증했습니다.

- Python 3.11.15 · PyTorch CUDA 13.0 · NVIDIA GeForce RTX 5070 Ti
- torch 2.13.0, torchvision 0.28.0, ultralytics 8.4.104, streamlit 1.61.1, numpy 2.3.5, pandas 3.0.5, Pillow 12.3.0, opencv-python 4.10.0.84
- 기본 weights 경로와 환경변수 재지정 모두 확인했습니다. 실제 추론에는 기존 가중치를 연결했습니다.
- Balanced V2 CLI는 종료 코드 0와 검출 JSON []을 반환했습니다.
- 전처리 스크립트 2개의 누락 데이터 오류와 Python 6개 및 노트북 실행 셀의 구문을 확인했습니다.

| 모델 | 작업 | 추론 장치 | 합성 입력 결과 |
|---|---|---|---|
| baseline | detect | cuda:0 | 탐지 0건 |
| balanced | detect | cuda:0 | 탐지 0건 |
| finetuned | detect | cuda:0 | 탐지 0건 |
| classifier | classify | cuda:0 | 분류 결과 반환 |

두 Streamlit 서버의 health 응답은 ok였고 초기 화면에 예외가 없었습니다. V2의 기본 모델과 Baseline 선택지를 확인했습니다.
- streamlit_app에서 합성 PNG를 업로드한 뒤 분석 결과 화면을 확인했습니다. [실행 화면](../assets/screenshots/streamlit_app.png)
- streamlit_app_v2에서 합성 PNG를 업로드한 뒤 분석 결과 화면을 확인했습니다. [실행 화면](../assets/screenshots/streamlit_app_v2.png)

입력은 개인정보가 없는 합성 이미지입니다. 실제 탐지 정확도와 검출 품질 재평가는 별도 데이터가 필요합니다.

임시 폴더의 합성 JSON과 분할 ZIP으로 노트북 선별, 이미지 추출, 영상별 CSV 매칭, 심볼릭 링크 및 YOLO 좌표 출력을 확인했습니다. 테스트용 최종 매니페스트와 분할 CSV는 합성 입력으로 제공했습니다.
