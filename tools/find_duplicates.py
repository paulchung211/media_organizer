import hashlib

import imagehash
import numpy as np

from .common import list_media, media_type, open_rgb, schema, show

SCHEMA = schema(
    "find_duplicates",
    "폴더에서 중복 '후보' 묶음을 찾는다. type=exact는 바이트까지 같은 파일이라 확실한 중복이고, "
    "type=similar는 pHash가 비슷할 뿐이라 중복이 아닐 수 있다. 특히 서로 다른 서류·영수증·스크린샷은 "
    "배치가 비슷해 한 묶음으로 나오기 쉬우므로, 반드시 미리보기로 내용을 비교해 최종 판단한다. "
    "similar 묶음은 A-B, B-C가 비슷하면 A-C가 달라도 함께 묶이니 pairs의 거리(distance)를 참고한다. "
    "동영상은 exact만 검사한다.",
    {"folder": {"type": "string", "description": "검사할 폴더 경로"},
     "max_distance": {"type": "integer", "minimum": 0, "maximum": 20,
                      "description": "비슷하다고 볼 pHash 최대 거리(0~64). 기본 12. 크게 잡을수록 후보와 오탐이 늘어난다."}},
    ["folder"])


def _groups(edges):
    """연결된 것끼리 묶는다(union-find)."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[root(b)] = root(a)
    out = {}
    for x in list(parent):
        out.setdefault(root(x), []).append(x)
    return [sorted(g) for g in out.values()]


def find_duplicates(folder, max_distance=12, paths=None):
    """paths를 주면 폴더 전체 대신 그 파일들만 검사한다."""
    by_sha, errors = {}, []
    for p in list_media(folder) if paths is None else paths:
        try:
            by_sha.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), []).append(p)
        except OSError as e:
            errors.append({"path": show(p), "error": str(e)})

    hashes, info, rep, names = [], {}, [], {}
    for same in by_sha.values():  # 내용이 같은 파일은 대표 하나만 해시를 계산한다
        if media_type(same[0]) != "photo":
            continue
        try:
            img = open_rgb(same[0])
        except Exception as e:
            errors += [{"path": show(p), "error": f"{type(e).__name__}: {e}"} for p in same]
            continue
        hashes.append(imagehash.phash(img).hash.flatten())
        rep.append(show(same[0]))
        for p in same:
            names.setdefault(show(same[0]), []).append(show(p))
            info[show(p)] = {"path": show(p), "width": img.width, "height": img.height,
                             "size_bytes": p.stat().st_size}

    exact = [{"type": "exact", "files": [{"path": show(p), "size_bytes": p.stat().st_size} for p in same]}
             for same in by_sha.values() if len(same) > 1]
    edges, distance = [], {}
    H = np.array(hashes)
    for i in range(len(H)):
        d = (H[i + 1:] != H[i]).sum(axis=1)
        for j in np.nonzero(d <= max_distance)[0]:
            pair = (rep[i], rep[i + 1 + j])
            edges.append(pair)
            distance[pair] = int(d[j])
    similar = []
    for g in _groups(edges):
        members = sorted(f for r in g for f in names[r])
        similar.append({"type": "similar", "files": [info[f] for f in members],
                        "pairs": [{"a": a, "b": b, "distance": d} for (a, b), d in distance.items() if a in g]})
    groups = exact + sorted(similar, key=lambda x: x["files"][0]["path"])
    for n, g in enumerate(groups, 1):
        g["group_id"] = n
    return {"summary": {"exact_groups": len(exact), "similar_groups": len(similar)}, "groups": groups, "errors": errors}
