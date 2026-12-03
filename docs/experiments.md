# 보존된 학습 및 평가 기록

각 행은 객체 탐지의 mAP50–95 또는 분류의 Top-1이 가장 높은 CSV 행입니다. 같은 행의 Precision, Recall과 mAP50을 표시했습니다. 설정 Epochs와 실제 기록 수를 병기했습니다. 최고 CSV 행과 best.pt의 내부 선택 기준은 별도입니다. 경로는 당시 프로젝트 구조를 기준으로 합니다.

| 실험 | 아키텍처·목적 | 학습 데이터 참조 | 입력 | 설정 / 기록 | 최고 epoch | Precision | Recall | mAP50 | mAP50–95 | Top-1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke_test | YOLO11n · 초기 점검 | data/03_yolo/data.yaml | 640 | 1 / 1 | 1 | 0.68214 | 0.67364 | 0.68304 | 0.47859 | — |
| binary_v1_yolo11s_cls_320 | YOLO11s-cls · crop 이진 분류 | data/05_crop_classifier/yolo_binary_v1 | 320 | 50 / 20 | 10 | — | — | — | — | 0.80965 |
| binary_v2_hardneg_yolo11s_cls_320 | YOLO11s-cls · hard negative 연구 | data/05_crop_classifier/yolo_binary_v2_hardneg | 320 | 50 / 37 | 27 | — | — | — | — | 0.76586 |
| balanced_v2_yolo11s_960 | YOLO11s · 균형 V2 | data/04_balanced/yolo_balanced_v2/data.yaml | 960 | 100 / 33 | 13 | 0.76815 | 0.67862 | 0.74884 | 0.56765 | — |
| balanced_v4_yolo11s_960 | YOLO11s · 균형 V4 | data/04_balanced/yolo_balanced_v4/data.yaml | 960 | 100 / 38 | 18 | 0.75114 | 0.7348 | 0.76151 | 0.5856 | — |
| baseline_yolo11s_960 | YOLO11s · 기본 검출 | data/03_yolo/data.yaml | 960 | 100 / 29 | 9 | 0.78371 | 0.68267 | 0.82244 | 0.62805 | — |
| finetune_nohelmet_ns_v1 | YOLO11s · Baseline 미착용 보강 V1 | data/04_finetune_nohelmet/data_ft.yaml | 960 | 15 / 15 | 11 | 0.74289 | 0.65685 | 0.71217 | 0.53598 | — |
| finetune_nohelmet_ns_v2 | YOLO11s · Baseline 미착용 보강 V2 | data/04_finetune_nohelmet_v2/data_ft.yaml | 960 | 15 / 15 | 11 | 0.75056 | 0.68117 | 0.74586 | 0.56416 | — |
| yolo11s_960_cls100 | YOLO11s · 분류 손실 가중치 1.0 및 재개 설정 | data/03_yolo/data.yaml | 960 | 100 / 11 | 11 | 0.75893 | 0.71048 | 0.82182 | 0.62851 | — |

### 보존 가중치 경로

원본 프로젝트 루트 기준입니다.

- smoke_test · runs/detect/runs/kickboard_test/smoke_test/weights/best.pt · 5,442,842 bytes
- binary_v1_yolo11s_cls_320 · runs/kickboard_classifier/binary_v1_yolo11s_cls_320/weights/best.pt · 11,025,090 bytes
- binary_v2_hardneg_yolo11s_cls_320 · runs/kickboard_classifier/binary_v2_hardneg_yolo11s_cls_320/weights/best.pt · 11,026,242 bytes
- balanced_v2_yolo11s_960 · runs/kickboard_train/balanced_v2_yolo11s_960/weights/best.pt · 19,193,242 bytes
- balanced_v4_yolo11s_960 · runs/kickboard_train/balanced_v4_yolo11s_960/weights/best.pt · 19,194,074 bytes
- baseline_yolo11s_960 · runs/kickboard_train/baseline_yolo11s_960/weights/best.pt · 19,192,474 bytes
- finetune_nohelmet_ns_v1 · runs/kickboard_train/finetune_nohelmet_ns_v1/weights/best.pt · 19,189,402 bytes
- finetune_nohelmet_ns_v2 · runs/kickboard_train/finetune_nohelmet_ns_v2/weights/best.pt · 19,189,402 bytes
- yolo11s_960_cls100 · runs/kickboard_train/yolo11s_960_cls100/weights/best.pt · 56,981,541 bytes

## 비교 해석

- 초기 smoke test는 YOLO11n·640의 1 epoch 점검입니다. 이후 Baseline은 YOLO11s·960의 기본 검출 기준입니다.
- Balanced V2/V4는 서로 다른 균형 데이터 경로를 사용했습니다. V4의 학습 CSV 지표가 V2보다 높습니다. 공통 평가 조건에 따른 개선 여부는 확인할 수 없습니다.
- cls100 실험은 Baseline과 같은 데이터 설정을 참조하고 분류 손실 가중치를 0.5에서 1.0으로 바꿨습니다. 재개 기록과 11개 CSV 행이 남아 있어 전체 학습을 마친 결과로 해석하기 어렵습니다.
- Fine-tune V1/V2는 Baseline 가중치에서 시작했고 각각 다른 데이터 설정을 참조했습니다. V2는 웹 앱의 기본 모델입니다.
- 이진 분류 V1/V2는 다인 탑승과 그 외를 분류하는 별도 crop 실험입니다. V2는 hard negative 데이터 경로를 참조합니다. 검증 구성 일치 여부를 확인할 수 없어 Top-1 차이만으로 개선 여부를 판단하지 않습니다.

## 별도로 보존된 모델 비교

아래는 standard_metrics_all.csv의 실험 표기와 집계값입니다. 학습 CSV와 별도 평가입니다.

| 비교표 표기 | Precision | Recall | mAP50 | mAP50–95 | 미착용 Recall | 다인 탑승 Recall |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.7836 | 0.6827 | 0.8224 | 0.6284 | 0.9115 | 0.4433 |
| v1 | 0.7743 | 0.6657 | 0.7347 | 0.5601 | 0.9577 | 0.3973 |
| v2 | 0.7539 | 0.7081 | 0.7746 | 0.5916 | 0.9603 | 0.5148 |

비교표의 v1/v2는 오류 분석 폴더의 Fine-tune 비교 표기입니다. 당시 실행 로그 부재로 체크포인트 해시까지의 대응은 확인할 수 없습니다. Baseline 대비 v2에서 미착용과 다인 탑승 Recall은 각각 4.88, 7.15%p 높았고 mAP50–95는 3.68%p 낮았습니다.

### 오분류와 미검출

- 신뢰도 0.25 비교표에서 다인 탑승 정탐 비율은 Baseline 40.48%, v2 47.10%입니다. 표의 분모는 1,119개입니다. 비연출 사례는 281개로 Baseline 0.00%, v2 2.14%를 기록했습니다.
- 별도 미착용 도메인 분석은 Baseline, 신뢰도 0.10, NMS IoU 0.70, 매칭 IoU 0.50, 입력 960으로 기록됩니다. 비연출 미착용 224개 중 177개(79.02%)가 기타 킥보드로 분류되고 26개(11.61%)가 미검출이었습니다. 연출 3,608개에서는 각각 103개와 124개였습니다.
- 과거 요약의 mAP50 0.800 / mAP50–95 0.611 수치는 근거 행을 특정할 수 없어 성능표에서 제외했습니다. 오류율은 동봉 집계에서 확인한 분자·분모와 평가 조건을 사용했습니다.
- assets/results에는 클래스·도메인 집계, 바뀐 임계값의 비교표와 객체별 오류 유형을 모은 verdict_counts.csv가 있습니다. 원본 영상 ID와 개별 검출 좌표는 집계에 포함되지 않습니다.

Baseline 비교 폴더의 다인 탑승 verdict 집계(1,119개)는 as_no_helmet 336개(30.03%), as_other_kickboard 276개(24.66%), correct 453개(40.48%), missed 54개(4.83%)입니다. 이 분포는 confidence 0.25 비교표와 별도입니다.
