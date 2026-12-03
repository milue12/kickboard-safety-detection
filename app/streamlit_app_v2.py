from src.models import model_path, project_path

import io, os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

PROJ = Path(__file__).resolve().parent.parent
MODELS = {
    "v2 (최종 · domain 보강)": model_path("finetuned"),
    "baseline (비교용)":       model_path("baseline"),
}
KO = {"other_kickboard": "일반 킥보드", "no_helmet": "안전모 미착용", "multi_riding": "다인 탑승"}
COLOR = {"other_kickboard": (60, 160, 230), "no_helmet": (235, 80, 60), "multi_riding": (245, 165, 35)}
VIOLATION = {"no_helmet", "multi_riding"}
SAVE_DIR = PROJ / "outputs/final_mvp/app_runs"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="전동 킥보드 안전 위반 탐지", layout="wide")


def find_font(size):
    for p in ['NanumGothic.ttf',
              'NanumGothicBold.ttf',
              'NotoSansCJK-Regular.ttc',
              'NotoSansCJK-Regular.ttc',
              'malgun.ttf']:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return None


@st.cache_resource
def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(f"가중치 파일이 필요합니다: {path}")
    return YOLO(str(path))


def draw(img, dets):
    im = img.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    font = find_font(max(16, int(im.width / 55)))
    for r in dets:
        x1, y1, x2, y2 = r["x1"], r["y1"], r["x2"], r["y2"]
        c = COLOR[r["class_name"]]
        d.rectangle([x1, y1, x2, y2], outline=c, width=max(2, int(im.width / 400)))
        label = f'{KO[r["class_name"]]} {r["confidence"]:.2f}'
        if font:
            tb = d.textbbox((0, 0), label, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(0, y1 - th - 6)
            d.rectangle([x1, ty, x1 + tw + 10, ty + th + 6], fill=c)
            d.text((x1 + 5, ty + 3), label, fill=(255, 255, 255), font=font)
        else:
            d.text((x1 + 4, max(0, y1 - 14)), f'{r["class_name"]} {r["confidence"]:.2f}', fill=c)
    return im


st.title("CCTV 이미지 기반 전동 킥보드 안전 위반 탐지")
st.caption("AI Hub 개인형 이동장치 안전 데이터 기반 YOLO11s 프로토타입")

with st.sidebar:
    st.header("설정")
    mkey = st.selectbox("모델", list(MODELS.keys()), index=0)
    conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
    iou = st.slider("NMS IoU", 0.30, 0.90, 0.70, 0.05)
    st.divider()
    st.markdown(
        "**판정 기준 안내**\n\n"
        "- `안전모 미착용`, `다인 탑승`을 안전 위반으로 표시합니다.\n"
        "- `일반 킥보드`는 위 두 위반에 해당하지 않는 비교 클래스이며, "
        "법적으로 완전한 정상을 뜻하지 않습니다.\n\n"
        "**모델 특성**\n\n"
        "- 최종 모델(v2)은 위반 누락을 줄이는 방향(재현율 우선)으로 "
        "조정되어 있어, 실촬영 CCTV에서 일부 오탐이 발생할 수 있습니다."
    )

up = st.file_uploader("CCTV 이미지 업로드", type=["jpg", "jpeg", "png"])
if up is None:
    st.info("이미지를 업로드하면 분석을 시작할 수 있습니다.")
    st.stop()

img = Image.open(io.BytesIO(up.getvalue()))
if st.button("분석 실행", type="primary"):
    if not MODELS[mkey].is_file():
        st.error(f"가중치 파일이 필요합니다: {MODELS[mkey]}")
        st.stop()
    model = load_model(MODELS[mkey])
    res = model.predict(img.convert("RGB"), imgsz=960, conf=conf,
                        iou=iou, verbose=False)[0]
    b = res.boxes
    dets = []
    for i in range(len(b)):
        cid = int(b.cls[i].item())
        x1, y1, x2, y2 = b.xyxy[i].tolist()
        dets.append(dict(no=i + 1, class_id=cid, class_name=model.names[cid],
                         class_ko=KO[model.names[cid]],
                         confidence=round(float(b.conf[i].item()), 4),
                         x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1),
                         width=round(x2 - x1, 1), height=round(y2 - y1, 1)))

    c1, c2 = st.columns(2)
    c1.subheader("원본"); c1.image(img, width="stretch")
    c2.subheader("탐지 결과"); c2.image(draw(img, dets), width="stretch")

    st.divider()
    viol = [d for d in dets if d["class_name"] in VIOLATION]
    if viol:
        st.error(f"안전 위반 {len(viol)}건이 탐지되었습니다.")
        for v in viol:
            st.write(f"- {v['class_ko']} (confidence {v['confidence']:.3f})")
    elif dets:
        st.success("탐지된 객체가 있으나 안전 위반은 발견되지 않았습니다.")
    else:
        st.warning("탐지된 객체가 없습니다. threshold를 낮춰 보세요.")

    k = st.columns(4)
    k[0].metric("전체 탐지", len(dets))
    for i, cn in enumerate(["other_kickboard", "no_helmet", "multi_riding"]):
        k[i + 1].metric(KO[cn], sum(1 for d in dets if d["class_name"] == cn))

    if dets:
        df = pd.DataFrame(dets)
        st.subheader("상세 탐지 결과")
        st.dataframe(df, width="stretch")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = SAVE_DIR / f"run_{ts}"
        out.mkdir(parents=True, exist_ok=True)
        draw(img, dets).save(out / "result.jpg")
        img.convert("RGB").save(out / "input.jpg")
        df.to_csv(out / "detections.csv", index=False, encoding="utf-8-sig")
        (out / "config.txt").write_text(
            f"model={MODELS[mkey]}\nconf={conf}\niou={iou}\nimgsz=960\n", encoding="utf-8")
        st.download_button("CSV 다운로드", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"detections_{ts}.csv", mime="text/csv")
        st.caption(f"결과 저장 위치: {out}")
