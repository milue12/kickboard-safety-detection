import argparse
import json

from PIL import Image

from src.models import WEIGHTS, load_local_model


def main():
    parser = argparse.ArgumentParser(description="로컬 YOLO 가중치로 이미지 추론")
    parser.add_argument("image")
    parser.add_argument("--model", choices=WEIGHTS, default="baseline")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    model = load_local_model(args.model)
    with Image.open(args.image) as image:
        result = model.predict(
            image.convert("RGB"), imgsz=320 if model.task == "classify" else 960,
            conf=args.confidence, device=args.device, verbose=False,
        )[0]
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
