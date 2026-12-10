import cv2
from PIL import Image

from .common import OUTPUT, media_type, preview_name, resolve, save_preview, schema, show

SCHEMA = schema(
    "video_keyframes",
    "동영상 내용을 보기 위해 앞·중간·뒤에서 대표 프레임 3장(긴 변 512px JPEG)을 뽑아 output/keyframes/에 저장한다. "
    "원본 동영상은 그대로 둔다.",
    {"path": {"type": "string", "description": "동영상 파일 경로"}}, ["path"])


def video_keyframes(path, count=3, out_dir=OUTPUT / "keyframes", max_side=512):
    p = resolve(path)
    if not p.is_file():
        raise FileNotFoundError(f"파일이 없습니다: {path}")
    if media_type(p) != "video":
        raise ValueError(f"동영상이 아닙니다: {path}")
    cap = cv2.VideoCapture(str(p))
    try:
        total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or total < 1:
            raise ValueError(f"동영상을 열 수 없습니다: {path}")
        frames = []
        for i in range(count):
            n = int(total * (2 * i + 1) / (2 * count))  # 구간 한가운데: 1/6, 3/6, 5/6 지점
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, bgr = cap.read()
            if not ok:
                continue
            dest = out_dir / preview_name(p, f"_{i + 1}")
            w, h = save_preview(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), dest, max_side)
            frames.append({"image": show(dest), "time_sec": round(n / fps, 2) if fps else None,
                           "width": w, "height": h})
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"프레임을 읽을 수 없습니다: {path}")
    return {"path": show(p), "duration_sec": round(total / fps, 1) if fps else None, "frames": frames}
