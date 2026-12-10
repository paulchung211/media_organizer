import math

import cv2
import numpy as np

from .common import PATHS, for_each, media_type, open_rgb, schema

# 기준값은 샘플 사진으로 정했다(흐린 사진 최대 4.6, 정상 최소 9.5 / 어두운 사진 최대 25, 정상 최소 36).
BLUR_LIMIT = 8.0
DARK_LIMIT = 30.0

SCHEMA = schema(
    "assess_quality",
    "사진의 흐림·어두움 점수를 잰다. blur_score와 dark_score는 0(좋음)~100(나쁨)이고 is_blurry, is_dark는 "
    "기준을 넘었는지 나타낸다. 매우 어두운 사진은 흐림을 잴 수 없어 blur_score가 null이다. "
    "안개·밤하늘·아웃포커스처럼 의도한 사진도 점수가 높을 수 있으니, 버릴지는 이미지를 보고 판단한다.",
    {"paths": PATHS}, ["paths"])


def _assess(path):
    if media_type(path) != "photo":
        raise ValueError("사진만 검사합니다. 동영상은 video_keyframes로 프레임을 뽑아 검사하세요")
    img = open_rgb(path).convert("L")
    img.thumbnail((512, 512))  # 해상도에 따라 점수가 달라지지 않게 맞춘다
    gray = np.asarray(img).astype("float32")
    highlight = float(np.percentile(gray, 95))  # 가장 밝은 5% 지점. 이것마저 어두우면 어두운 사진이다
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    dark = highlight < DARK_LIMIT
    blur_score = max(0.0, min(100.0, 100 * (1 - math.log(max(sharpness, 1)) / math.log(500))))
    return {"blur_score": None if dark else round(blur_score, 1),
            "dark_score": round(max(0.0, 100 * (1 - highlight / 128)), 1),
            "is_blurry": None if dark else sharpness < BLUR_LIMIT, "is_dark": dark,
            "sharpness": round(sharpness, 1), "mean_brightness": round(float(gray.mean()), 1)}


def assess_quality(paths):
    return {"files": for_each(paths, _assess)}
