# 데이터와 전처리

[AI Hub 개인형 이동장치 안전데이터](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=614)의 PM 어노테이션을 이용했습니다. 저장된 노트북 출력으로 확인한 개발 당시 선별량은 이미지 118,562장, 객체 179,900개입니다. 현재 원본 이미지·라벨과 최종 분할표가 없어 재검증할 수 없습니다.

| YOLO ID | 클래스 | PM 코드 | 객체 |
|---:|---|---|---:|
| 0 | other_kickboard | 28, 30, 32, 33, 35 | 131,281 |
| 1 | no_helmet | 31 | 37,447 |
| 2 | multi_riding | 36 | 11,172 |

노트북의 JSON 선별 코드는 위반 박스와 IoU 0.5 이상 겹치는 일반 후보를 제외하고 각 그룹에서 중복 박스를 제거합니다. 후기 영상별 분할 시안은 train 96,743장, val 9,933장, test 11,886장이며 실제 최종 사용 여부는 확인할 수 없습니다. 분할안은 동일한 영상 ID가 여러 split에 걸치는지 점검합니다.

- 노트북의 실행 셀은 data/01_raw/train_labels 아래 JSON을 읽고 target_manifest_clean.jsonl을 생성합니다.
- extract_selected_images.py는 이 매니페스트와 data/01_extracted/TS{1..4}_parts 아래 분할 ZIP을 사용합니다.
- build_yolo_dataset.py는 data/02_selected/target_manifest_final.jsonl, video_split_final.csv와 data/02_selected_images를 사용합니다. 영상별 split을 검사하고 이미지 심볼릭 링크와 정규화 좌표 라벨을 생성합니다.
- clean 매니페스트에서 final 매니페스트로 이어지는 전체 변환 및 최종 분할표는 보존되지 않았습니다. 학습에 필요한 data.yaml은 당시 args.yaml의 참조로 남아 있습니다.
