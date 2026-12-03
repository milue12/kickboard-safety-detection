# 전동 킥보드 안전 위반 탐지

CCTV 이미지에서 전동 킥보드를 찾고 안전모 미착용·다인 탑승을 표시하는 YOLO11 기반 객체 탐지(Object Detection) 프로토타입입니다. 다수의 이미지를 사람이 모두 확인해야 하는 부담을 줄이고, 안전 위반 후보를 검토할 수 있도록 탐지 결과와 신뢰도(Confidence)를 제공합니다.

2026년 미래내일 일경험 사업 프로젝트형 프로그램 참여 과정에서 개발했습니다. 보존된 실험·MVP 자료는 2026년 7~8월에 생성되었습니다. 공식 참여 시작·종료일과 개인별 담당 범위는 확인 가능한 자료가 확보되면 구체화합니다. 이 저장소는 개인 프로젝트에 보존된 데이터 처리, 모델 실험 및 이미지 추론 MVP를 정리한 것입니다.

## 기술과 데이터

Python 3.11, PyTorch, Ultralytics YOLO11, Streamlit, Pillow, NumPy, pandas를 사용합니다. 기존 개발 기록에는 AI Hub 개인형 이동장치 안전데이터에서 선별한 이미지 118,562장과 객체 179,900개가 남아 있습니다. 현재 데이터셋 부재로 수량과 최종 분할을 재검증할 수 없습니다. [데이터 구성과 준비 방법](docs/dataset.md)

| ID | 클래스 | 설명 |
|---|---|---|
| 0 | other_kickboard | 두 대상 위반에 해당하지 않는 기타 킥보드 |
| 1 | no_helmet | 안전모 미착용 |
| 2 | multi_riding | 다인 탑승 |

JSON 어노테이션에서 PM 코드와 바운딩 박스를 읽고 중복 박스를 제거했습니다. 선별한 이미지와 라벨을 연결한 뒤 영상 ID로 train/val/test를 나누고, 박스를 정규화한 YOLO 라벨로 변환했습니다.

## 학습과 평가

Baseline은 YOLO11s와 입력 크기 960을 사용했습니다. 클래스 불균형을 다룬 Balanced V2/V4, 안전모 미착용 보강용 Fine-tune V1/V2, 검출 영역을 입력으로 쓰는 이진 분류를 별도로 실험했습니다. 학습 설정과 평가 결과는 [실험 9건과 오류 분석](docs/experiments.md)에 정리했습니다.

| 대표 실험 | 기록된 지표 | 선택 epoch |
|---|---|---:|
| Baseline | mAP50 0.82244 / mAP50–95 0.62805 | 9 |
| Balanced V2 | mAP50 0.74884 / mAP50–95 0.56765 | 13 |
| Fine-tune V2 | mAP50 0.74586 / mAP50–95 0.56416 | 11 |
| 이진 분류 V1 | Top-1 0.80965 | 10 |

위 표는 개별 학습 CSV의 최고 mAP50–95 또는 Top-1 행입니다. 다른 검증 데이터의 점수는 같은 평가 조건에서 비교해야 합니다. 별도로 보존된 비교표에서 Baseline 대비 V2의 안전모 미착용 Recall은 0.9115에서 0.9603으로 높아졌고 전체 mAP50–95는 0.6284에서 0.5916으로 낮아졌습니다. 오류 분석에는 정탐, 타 클래스 오분류, 미검출 기록이 남아 있습니다.

## 설치 및 실행

Python 3.11 환경의 저장소 루트에서 실행합니다. CUDA용 PyTorch 설치는 GPU 및 드라이버에 맞는 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)를 참고하세요. 기존 Conda 환경이 있으면 해당 환경을 활성화해 사용할 수 있습니다.

~~~bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
# 모델 선택 메뉴가 있는 V2
python -m streamlit run app/streamlit_app_v2.py
~~~

MVP 기본 가중치는 Baseline입니다. V2는 Fine-tune V2를 기본으로 사용하며 Baseline과 비교할 수 있습니다. 이미지를 올리고 신뢰도 임계값을 선택하면 탐지 박스, 클래스별 개수, CSV를 확인할 수 있습니다. 분석 결과는 로컬 outputs 폴더에 저장됩니다. 가중치 준비와 경로 변경은 [가중치 안내](weights/README.md)를 참고하세요.

~~~bash
KICKBOARD_BALANCED_WEIGHTS=/path/to/best.pt python -m src.inference example.png --model balanced --device 0
~~~

[로컬 실행 검증 결과](docs/verification.md)

## 저장소 구조

~~~text
app/                     Streamlit MVP와 V2
src/                     로컬 모델 설정 및 추론 CLI
scripts/preprocessing/   이미지 선별 추출 및 YOLO 라벨 생성
notebooks/               JSON 선별 코드와 영상별 분할 기록
assets/results/           학습 CSV, 설정, 평가 그림과 집계
assets/screenshots/       합성 입력 실행 화면
docs/                    데이터, 코드 출처, 실험, 검증과 한계
weights/README.md         로컬 모델과 환경변수 안내
~~~

## 한계와 이용 조건

이미지 단위 프로토타입이며 영상 추적·고유 이용자 집계는 추가 개발이 필요합니다. 카메라 환경과 희소 클래스에 따른 오분류를 줄이려면 공통 검증 데이터와 외부 현장 이미지가 필요합니다. 데이터 준비 없이 학습 및 평가를 재현할 수 없습니다. [한계와 개선 방향](docs/limitations.md)

데이터와 모델의 이용 조건은 [AI Hub 데이터 안내](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=614)와 [Ultralytics 라이선스 안내](https://www.ultralytics.com/license)를 확인하세요. 학습 가중치의 재배포 권한과 저장소 코드의 공개 범위는 게시 전에 확인이 필요합니다.
