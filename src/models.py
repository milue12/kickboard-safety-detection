import os
from pathlib import Path


WEIGHTS = {
    "baseline": "baseline.pt",
    "balanced": "balanced_v2.pt",
    "finetuned": "finetune_nohelmet_ns_v2.pt",
    "classifier": "binary_v1.pt",
}


def project_path():
    return Path(__file__).resolve().parents[1]


def model_path(name):
    configured = os.getenv(f"KICKBOARD_{name.upper()}_WEIGHTS")
    if configured:
        return Path(configured).expanduser().resolve()
    return project_path() / "weights" / WEIGHTS[name]


def load_local_model(name):
    from ultralytics import YOLO

    path = model_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"가중치 파일이 필요합니다: {path}")
    return YOLO(str(path))
