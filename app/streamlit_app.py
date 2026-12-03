from src.models import model_path, project_path

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import torch

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


# ============================================================
# 기본 설정
# ============================================================

PROJECT_ROOT = project_path()
MODEL_PATH = model_path("baseline")

RESULT_ROOT = (
    PROJECT_ROOT
    / "outputs/final_mvp/streamlit_runs"
)

IMGSZ = 960
IOU_THRES = 0.70

CLASS_INFO = {

    0: {
        "model_name": "other_kickboard",
        "display_name": "일반 킥보드",
        "is_violation": False,
    },

    1: {
        "model_name": "no_helmet",
        "display_name": "안전모 미착용",
        "is_violation": True,
    },

    2: {
        "model_name": "multi_riding",
        "display_name": "다인 탑승",
        "is_violation": True,
    },
}

BOX_COLORS = {
    0: (50, 180, 80),
    1: (230, 70, 70),
    2: (255, 140, 30),
}


# ============================================================
# 페이지 설정
# ============================================================

st.set_page_config(
    page_title="전동 킥보드 안전 위반 탐지",
    page_icon="🛴",
    layout="wide",
)


# ============================================================
# 모델 로드
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}"
        )

    return YOLO(
        str(MODEL_PATH)
    )


# ============================================================
# 한글 폰트
# ============================================================

@st.cache_resource
def load_font():

    candidates = [

        Path(
            'malgun.ttf'
        ),

        Path(
            'malgunbd.ttf'
        ),

        Path(
            'noto'
            "NotoSansCJK-Regular.ttc"
        ),

        Path(
            'nanum'
            "NanumGothic.ttf"
        ),
    ]

    font_path = next(
        (
            p
            for p in candidates
            if p.exists()
        ),
        None
    )

    if font_path is None:
        return ImageFont.load_default()

    return ImageFont.truetype(
        str(font_path),
        28
    )


# ============================================================
# 추론 함수
# ============================================================

def run_inference(
    image,
    confidence_threshold,
):

    model = load_model()
    font = load_font()

    device = (
        0
        if torch.cuda.is_available()
        else "cpu"
    )

    rgb_array = np.array(
        image.convert("RGB")
    )

    results = model.predict(

        source=rgb_array,

        imgsz=IMGSZ,

        conf=confidence_threshold,

        iou=IOU_THRES,

        device=device,

        verbose=False,
    )

    result = results[0]

    annotated = image.convert(
        "RGB"
    ).copy()

    draw = ImageDraw.Draw(
        annotated
    )

    records = []

    boxes = result.boxes


    if (
        boxes is not None
        and len(boxes) > 0
    ):

        xyxy = (
            boxes.xyxy
            .cpu()
            .numpy()
        )

        confs = (
            boxes.conf
            .cpu()
            .numpy()
        )

        classes = (
            boxes.cls
            .cpu()
            .numpy()
            .astype(int)
        )


        for detection_id, (
            bbox,
            conf,
            class_id
        ) in enumerate(
            zip(
                xyxy,
                confs,
                classes
            ),
            start=1
        ):

            x1, y1, x2, y2 = (
                bbox.tolist()
            )

            info = CLASS_INFO[
                class_id
            ]

            display_name = (
                info["display_name"]
            )

            model_name = (
                info["model_name"]
            )

            is_violation = (
                info["is_violation"]
            )

            color = BOX_COLORS[
                class_id
            ]


            # bbox
            draw.rectangle(
                [
                    x1,
                    y1,
                    x2,
                    y2
                ],
                outline=color,
                width=5
            )


            # label
            label = (
                f"{display_name} "
                f"{conf:.2f}"
            )

            text_bbox = draw.textbbox(
                (x1, y1),
                label,
                font=font
            )

            text_w = (
                text_bbox[2]
                - text_bbox[0]
            )

            text_h = (
                text_bbox[3]
                - text_bbox[1]
            )

            label_y = max(
                0,
                y1 - text_h - 12
            )

            draw.rectangle(
                [
                    x1,
                    label_y,
                    x1 + text_w + 12,
                    label_y + text_h + 10,
                ],
                fill=color,
            )

            draw.text(
                (
                    x1 + 6,
                    label_y + 4
                ),
                label,
                fill=(255, 255, 255),
                font=font,
            )


            records.append({

                "detection_id":
                    detection_id,

                "class_id":
                    class_id,

                "class_name":
                    model_name,

                "탐지 결과":
                    display_name,

                "위반 여부":
                    "위반"
                    if is_violation
                    else "비위반",

                "confidence":
                    round(
                        float(conf),
                        4
                    ),

                "x1":
                    round(float(x1), 1),

                "y1":
                    round(float(y1), 1),

                "x2":
                    round(float(x2), 1),

                "y2":
                    round(float(y2), 1),
            })


    detections_df = pd.DataFrame(
        records
    )

    return (
        annotated,
        detections_df,
        device,
    )


# ============================================================
# 결과 저장
# ============================================================

def save_result(
    input_image,
    annotated_image,
    detections_df,
):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_dir = (
        RESULT_ROOT
        / timestamp
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    input_path = (
        run_dir
        / "input_image.jpg"
    )

    result_path = (
        run_dir
        / "result_image.jpg"
    )

    csv_path = (
        run_dir
        / "detections.csv"
    )


    input_image.convert(
        "RGB"
    ).save(
        input_path,
        quality=95
    )

    annotated_image.save(
        result_path,
        quality=95
    )

    detections_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )


    return (
        run_dir,
        result_path,
        csv_path,
    )


# ============================================================
# UI
# ============================================================

st.title(
    "🛴 CCTV 기반 전동 킥보드 안전 위반 탐지"
)

st.write(
    "CCTV 이미지를 입력하면 전동 킥보드 객체를 탐지하고 "
    "안전모 미착용 및 다인 탑승 여부를 분석합니다."
)

st.caption(
    "※ '일반 킥보드'는 본 프로젝트의 두 목표 위반 "
    "(안전모 미착용, 다인 탑승)에 해당하지 않는 비교 클래스입니다."
)


# ------------------------------------------------------------
# 사이드바
# ------------------------------------------------------------

with st.sidebar:

    st.header(
        "분석 설정"
    )

    confidence_threshold = st.slider(

        "표시 Confidence Threshold",

        min_value=0.10,

        max_value=0.50,

        value=0.25,

        step=0.05,
    )

    st.caption(
        "기본값 0.25. 이 설정은 데모 화면에 표시할 "
        "탐지 결과의 기준값이며 공식 성능평가 기준과는 별개입니다."
    )

    st.divider()

    st.write(
        "**사용 모델**"
    )

    st.code(
        "YOLO11s / imgsz=960"
    )

    st.write(
        "**Validation**"
    )

    st.write(
        "mAP50: 0.822"
    )

    st.write(
        "mAP50-95: 0.628"
    )


# ------------------------------------------------------------
# 파일 업로드
# ------------------------------------------------------------

uploaded_file = st.file_uploader(

    "분석할 CCTV 이미지를 업로드하세요.",

    type=[
        "jpg",
        "jpeg",
        "png",
        "webp",
    ],
)


if uploaded_file is None:

    st.info(
        "이미지를 업로드하면 분석을 시작할 수 있습니다."
    )

    st.stop()


input_image = Image.open(
    uploaded_file
).convert(
    "RGB"
)


# ------------------------------------------------------------
# 원본 표시
# ------------------------------------------------------------

st.subheader(
    "입력 이미지"
)

st.image(
    input_image,
    width="stretch",
)


# ------------------------------------------------------------
# 분석 실행
# ------------------------------------------------------------

if st.button(
    "안전 위반 분석 실행",
    type="primary",
    width="stretch",
):

    with st.spinner(
        "YOLO 모델로 이미지를 분석하고 있습니다..."
    ):

        annotated_image, detections_df, device = (
            run_inference(
                input_image,
                confidence_threshold,
            )
        )

        run_dir, result_path, csv_path = (
            save_result(
                input_image,
                annotated_image,
                detections_df,
            )
        )


    st.success(
        "분석이 완료되었습니다."
    )


    # --------------------------------------------------------
    # 결과 요약
    # --------------------------------------------------------

    total_count = len(
        detections_df
    )

    if total_count > 0:

        other_count = int(
            (
                detections_df[
                    "class_id"
                ] == 0
            ).sum()
        )

        no_helmet_count = int(
            (
                detections_df[
                    "class_id"
                ] == 1
            ).sum()
        )

        multi_count = int(
            (
                detections_df[
                    "class_id"
                ] == 2
            ).sum()
        )

    else:

        other_count = 0
        no_helmet_count = 0
        multi_count = 0


    violation_count = (
        no_helmet_count
        + multi_count
    )


    st.subheader(
        "탐지 결과 요약"
    )

    col1, col2, col3, col4 = (
        st.columns(4)
    )


    col1.metric(
        "전체 탐지",
        total_count
    )

    col2.metric(
        "일반 킥보드",
        other_count
    )

    col3.metric(
        "안전모 미착용",
        no_helmet_count
    )

    col4.metric(
        "다인 탑승",
        multi_count
    )


    if violation_count > 0:

        st.error(
            f"안전 위반 객체가 "
            f"{violation_count}건 탐지되었습니다."
        )

    elif total_count > 0:

        st.success(
            "현재 기준에서 목표 안전 위반 객체가 "
            "탐지되지 않았습니다."
        )

    else:

        st.warning(
            "현재 Confidence 기준에서 "
            "전동 킥보드 객체가 탐지되지 않았습니다."
        )


    # --------------------------------------------------------
    # 결과 이미지
    # --------------------------------------------------------

    st.subheader(
        "분석 결과 이미지"
    )

    st.image(
        annotated_image,
        width="stretch",
    )


    # --------------------------------------------------------
    # 상세 탐지
    # --------------------------------------------------------

    st.subheader(
        "상세 탐지 결과"
    )

    if len(
        detections_df
    ) > 0:

        st.dataframe(
            detections_df,
            width="stretch",
            hide_index=True,
        )

    else:

        st.write(
            "탐지 결과가 없습니다."
        )


    # --------------------------------------------------------
    # CSV 다운로드
    # --------------------------------------------------------

    csv_bytes = (
        detections_df
        .to_csv(
            index=False
        )
        .encode(
            "utf-8-sig"
        )
    )

    st.download_button(

        label="탐지 결과 CSV 다운로드",

        data=csv_bytes,

        file_name="kickboard_detection_result.csv",

        mime="text/csv",
    )


    # --------------------------------------------------------
    # 저장 경로
    # --------------------------------------------------------

    with st.expander(
        "실행 결과 저장 정보"
    ):

        st.code(
            str(run_dir)
        )

        st.write(
            f"GPU 사용: "
            f"{device != 'cpu'}"
        )


st.divider()

st.caption(
    "본 프로토타입의 탐지 건수는 이미지 내 모델 탐지 결과이며 "
    "실제 고유 이용자 수 또는 행정적 단속 건수를 의미하지 않습니다."
)
