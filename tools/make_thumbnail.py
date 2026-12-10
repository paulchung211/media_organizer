from .common import OUTPUT, PATHS, for_each, media_type, open_rgb, preview_name, save_preview, schema, show

SCHEMA = schema(
    "make_thumbnail",
    "사진 내용을 직접 봐야 할 때 쓸 작은 미리보기(긴 변 512px JPEG)를 output/thumbnails/에 만든다. "
    "원본은 그대로 두며 미리보기에는 GPS 등 EXIF를 넣지 않는다.",
    {"paths": PATHS}, ["paths"])


def make_thumbnail(paths, out_dir=OUTPUT / "thumbnails", max_side=512):
    def one(path):
        if media_type(path) != "photo":
            raise ValueError("사진만 처리합니다. 동영상은 video_keyframes를 쓰세요")
        dest = out_dir / preview_name(path)
        w, h = save_preview(open_rgb(path), dest, max_side)
        return {"thumbnail": show(dest), "width": w, "height": h}

    return {"files": for_each(paths, one)}
