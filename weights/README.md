# 로컬 가중치 설정

권한이 있는 기존 프로젝트 가중치를 환경변수로 연결하거나 다음 파일명으로 weights 폴더에 배치합니다. 환경변수에서 상대경로를 쓰면 실행 시 작업 디렉터리를 기준으로 읽습니다.

| 모델 | 환경변수 | 기본 파일 |
|---|---|---|
| Baseline | KICKBOARD_BASELINE_WEIGHTS | baseline.pt |
| Balanced V2 | KICKBOARD_BALANCED_WEIGHTS | balanced_v2.pt |
| Fine-tune V2 | KICKBOARD_FINETUNED_WEIGHTS | finetune_nohelmet_ns_v2.pt |
| 이진 분류 V1 | KICKBOARD_CLASSIFIER_WEIGHTS | binary_v1.pt |

각 모델의 원본 경로는 [실험 문서](../docs/experiments.md)에 정리했습니다. 가중치 파일은 Git 추적에서 제외됩니다.
