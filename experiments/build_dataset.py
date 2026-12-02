#!/usr/bin/env python3
"""후보 영역 크롭 데이터셋 생성 + 라벨 확인용 컨택트시트.

v1.1 규칙 기반 검출기(bench/out/final/results.json)가 낸 비(非)별 오브젝트를
원본 이미지 좌표로 되돌려 크롭하고, 그 밖에 '주제 영역'·'빈 하늘/비네팅' 대조 크롭을 만든다.
결과: vision_model_exp/crops/*.png, crops/manifest.json, crops/_cand_sheet.png
"""
import json, pathlib, math
from PIL import Image, ImageDraw

HERE = pathlib.Path(__file__).resolve().parent
WEBAPP = HERE.parent / "webapp"
IMGDIR = WEBAPP / "test_astro"
BASE = json.loads((HERE / "baseline_out" / "results.json").read_text(encoding="utf-8"))
OUT = HERE / "crops"
OUT.mkdir(exist_ok=True)

CANVAS_W = 1024


EXTRA_DIR = HERE / "images_extra"


def load_scaled(name):
    for d in (IMGDIR, EXTRA_DIR):
        p = d / f"{name}.jpg"
        if p.exists():
            break
        p = d / f"{name}.png"
        if p.exists():
            break
    im = Image.open(p).convert("RGB")
    h = round(im.height * CANVAS_W / im.width)
    return im, 1024.0 / im.width, h


def crop_ctx(im, bbox, pad=0.30, size=224):
    x, y, w, h = bbox
    px, py = w * pad, h * pad
    box = (max(0, x - px), max(0, y - py), min(im.width, x + w + px), min(im.height, y + h + py))
    c = im.crop(tuple(int(v) for v in box))
    # 정사각형으로 (잘라내지 않고 여백 채움) — CLIP 은 어차피 center crop 하지만 형태 보존
    s = max(c.width, c.height)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(c, ((s - c.width) // 2, (s - c.height) // 2))
    return canvas.resize((size, size), Image.LANCZOS), box


def main():
    manifest = {"candidates": [], "controls": [], "subjects": {}, "images": {}}
    cands = []
    for name, r in BASE.items():
        if "objects" not in r:
            continue
        im, sc, ch = load_scaled(name)
        manifest["images"][name] = {"canvas": [r["w"], r["h"]], "orig": [im.width, im.height], "scale": sc}
        idx = 0
        for o in r["objects"]:
            if o["kind"] == "star":
                continue
            idx += 1
            bbox = [v * sc for v in o["bbox"]]
            img, box = crop_ctx(im, bbox)
            fn = f"{name}__c{idx:02d}.png"
            img.save(OUT / fn)
            cands.append({"id": f"{name}__c{idx:02d}", "image": name, "rule_label": o["label"],
                          "kind": o["kind"], "bbox_canvas": o["bbox"], "bbox_orig": [round(v, 1) for v in box],
                          "area": o["area"], "ratio": o.get("ratio"), "ellFill": o.get("ellFill"),
                          "fill": o.get("fill"), "file": fn})
    manifest["candidates"] = cands

    # 컨택트시트: 8열, 타일 150px + 라벨
    cols, tile = 8, 170
    rows = math.ceil(len(cands) / cols)
    sheet = Image.new("RGB", (cols * tile, rows * tile), (25, 25, 25))
    d = ImageDraw.Draw(sheet)
    for i, c in enumerate(cands):
        im = Image.open(OUT / c["file"]).resize((150, 150))
        x, y = (i % cols) * tile + 10, (i // cols) * tile + 4
        sheet.paste(im, (x, y))
        d.text((x, y + 152), c["id"].replace("__", " ")[:26], fill=(230, 230, 230))
    sheet.save(OUT / "_cand_sheet.png")
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"candidates: {len(cands)}  sheet: {OUT/'_cand_sheet.png'} size={sheet.size}")


if __name__ == "__main__":
    main()
