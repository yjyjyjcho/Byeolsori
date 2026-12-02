#!/usr/bin/env python3
"""Colab 노트북 Astro_Vision_AI_Exp.ipynb 생성기.

로컬 실험(run_exp.py)과 같은 벤치마크(이미지 13장, 후보 영역 52개, 같은 정답 라벨·프롬프트)를
Colab GPU에서 더 큰 모델(ViT-L/14, SigLIP)까지 돌려 비교한다. 데이터는 노트북 안에
① 공개 이미지 URL, ② 규칙 기반 검출 bbox, ③ 영역 정답 라벨, ④ 합성 이미지 생성 코드
로 자체 포함되어 있어 업로드 없이 실행된다.
"""
import json, pathlib, urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
WEBAPP = HERE.parent / "webapp"

src = json.loads((WEBAPP / "test_astro" / "sources.json").read_text(encoding="utf-8"))
extra = json.loads((HERE / "images_extra" / "sources.json").read_text(encoding="utf-8"))
base = json.loads((HERE / "baseline_out" / "results.json").read_text(encoding="utf-8"))
labels = json.loads((HERE / "region_labels.json").read_text(encoding="utf-8"))

urls = {}
for fn, v in src.items():
    title = v["title"].replace("File:", "")
    urls[fn.rsplit(".", 1)[0]] = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(title) + "?width=1200"
for k, v in extra.items():
    title = v["title"].replace("File:", "")
    urls[k] = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(title) + "?width=1200"

# 규칙 기반 검출 bbox(캔버스 1024 기준)만 압축해 넣는다
rule = {n: {"w": r["w"], "h": r["h"], "ms": r.get("ms"),
            "objs": [{"label": o["label"], "kind": o["kind"], "bbox": o["bbox"], "area": o["area"]}
                     for o in r["objects"] if o["kind"] != "star"]}
        for n, r in base.items() if "objects" in r}

# nightsky_wide 는 출처 URL 이 없어 base64 로 넣는다
import base64, io
from PIL import Image
im = Image.open(WEBAPP / "test_astro" / "nightsky_wide.jpg").convert("RGB")
im.thumbnail((1024, 1024))
buf = io.BytesIO()
im.save(buf, "JPEG", quality=88)
NIGHTSKY_B64 = base64.b64encode(buf.getvalue()).decode()

synth_src = (WEBAPP / "bench" / "make_synth.py").read_text(encoding="utf-8")
synth_src = synth_src.replace('OUT = pathlib.Path(__file__).resolve().parent.parent / "test_astro"',
                              'OUT = DATA')

import sys
sys.path.insert(0, str(HERE))
from clip_onnx import PROMPTS, PROMPTS_V2


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


cells = []
cells.append(md(f"""# 별소리 · AI 비전 모델 비교 실험 (Colab GPU)

컴퓨터비전 기말 프로젝트 **별소리**의 천체 인식 단계를, 규칙 기반 CV(v1.1)와 사전학습 비전 모델로 비교한다.
로컬(CPU, ONNX int8) 실험은 `vision_model_exp/run_exp.py` 가 수행했고, 이 노트북은 **같은 데이터·같은 정답·같은 프롬프트**로
GPU에서 더 큰 모델(ViT-L/14, SigLIP)까지 확장해 "모델을 키우면 무엇이 좋아지는가"를 확인한다.

- 이미지 13장: 공개 천체 이미지 10장 + 합성 3장(정답 좌표 있음)
- 후보 영역 52개: 규칙 기반 v1.1이 낸 성운/은하 후보 (bbox 는 노트북에 내장)
- 5-class: `Nebula` / `Spiral Galaxy` / `Elliptical Galaxy` / `Star Cluster` / `Night Sky & Horizon`
- 정답 라벨: 육안 라벨(내장, `weak` 5개는 주요 지표에서 제외)
- 지표: 영역 5-class 정확도·macro-F1, **오브젝트/비오브젝트 필터 AUC·오탐 제거율**, 이미지 단위 정확도, GPU 추론 ms

> 실행: 런타임 → 런타임 유형 변경 → GPU(T4 이상) → 모두 실행. 데이터 다운로드/합성 재생성은 자동입니다.
"""))

cells.append(md("## 1. 환경 준비"))
cells.append(code("""!pip -q install open_clip_torch==2.26.1
import torch, time, json, math, pathlib, urllib.request, os
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
device = "cuda" if torch.cuda.is_available() else "cpu"
DATA = pathlib.Path("/content/data"); DATA.mkdir(exist_ok=True)
"""))

cells.append(md("""## 2. 데이터 (자체 포함)

- `IMAGE_URLS`: 위키미디어 공용 원본(폭 1200). 실패하면 건너뛴다.
- `RULE`: 별소리 v1.1 규칙 기반 검출기가 낸 후보 bbox(캔버스 1024 기준).
- `LABELS`: 후보 영역 52개의 육안 정답(`class`, `clear|weak`, 메모).
- `_synth_*` 3장은 아래 생성 코드로 **동일하게 재현**된다(고정 시드).
"""))
cells.append(code((("IMAGE_URLS = " + json.dumps(urls, ensure_ascii=False, indent=1) + """

NIGHTSKY_B64 = ("\\n".join(__import__("textwrap").wrap("__NIGHTSKY_B64__", 400)))

RULE = """ + json.dumps(rule, ensure_ascii=False) + """

LABELS = """ + json.dumps({"labels": labels["labels"], "image_gt": labels["image_gt"]}, ensure_ascii=False) + """
""")).replace("__NIGHTSKY_B64__", NIGHTSKY_B64)))

cells.append(code("""# 합성 이미지 3장 재생성 (규칙 기반 검출 bbox·정답 좌표가 이 좌표계 기준)
import numpy as np, pathlib, json, math
from PIL import Image, ImageFilter

""" + synth_src.replace("import json, math, pathlib", "") + """

# nightsky_wide (출처 URL 없음) 복원
import base64, io
open(DATA / "nightsky_wide.jpg", "wb").write(__import__("base64").b64decode(NIGHTSKY_B64))
print("synthetic + nightsky ready:", sorted(p.name for p in DATA.glob("*")))
"""))

cells.append(code("""# 공개 이미지 내려받기(실패 이미지는 건너뜀)
NAMES = [n for n in RULE if n != "nightsky_wide"]
for n, u in IMAGE_URLS.items():
    if n not in RULE:
        continue
    p = DATA / f"{n}.jpg"
    if p.exists() and p.stat().st_size > 10000:
        continue
    for attempt in range(3):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "ByeolSoriVisionExp/1.0 (research)"})
            with urllib.request.urlopen(req, timeout=90) as r:
                p.write_bytes(r.read())
            break
        except Exception as e:
            print("retry", n, type(e).__name__, e)
            time.sleep(3)
missing = [n for n in RULE if not any((DATA / f"{n}.{e}").exists() for e in ("jpg", "png"))]
print("missing:", missing)
NAMES = [n for n in RULE if n not in missing]
print("usable images:", len(NAMES))
"""))

cells.append(md("## 3. 후보 영역 크롭 (픽셀 단위)"))
cells.append(code("""import numpy as np
from PIL import Image

def load(name):
    for e in ("jpg", "png"):
        p = DATA / f"{name}.{e}"
        if p.exists():
            return Image.open(p).convert("RGB")
    raise FileNotFoundError(name)

def crop_ctx(im, bbox, pad=0.30, size=224):
    x, y, w, h = bbox
    px, py = w * pad, h * pad
    box = (max(0, x - px), max(0, y - py), min(im.width, x + w + px), min(im.height, y + h + py))
    c = im.crop(tuple(int(v) for v in box))
    s = max(c.width, c.height)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(c, ((s - c.width) // 2, (s - c.height) // 2))
    return canvas.resize((size, size), Image.LANCZOS)

NAMES = [n for n in RULE if any((DATA / f"{n}.{e}").exists() for e in ("jpg", "png"))]
crops, ids, img_of, area_of = [], [], [], []
for name in NAMES:
    im = load(name)
    sc = 1024.0 / im.width
    for k, o in enumerate(RULE[name]["objs"], 1):
        cid = f"{name}__c{k:02d}"
        crops.append(crop_ctx(im, [v * sc for v in o["bbox"]]))
        ids.append(cid); img_of.append(name); area_of.append(o["area"])
y = [LABELS["labels"].get(c, ["?", "weak"])[0] for c in ids]
conf = [LABELS["labels"].get(c, ["?", "weak"])[1] for c in ids]
# 라벨이 없는(키 불일치) 후보는 제외
keep = [i for i in range(len(ids)) if y[i] != "?"]
crops = [crops[i] for i in keep]; ids = [ids[i] for i in keep]
img_of = [img_of[i] for i in keep]; area_of = [area_of[i] for i in keep]
y = [y[i] for i in keep]; conf = [conf[i] for i in keep]
CLEAR = [i for i, c in enumerate(conf) if c == "clear"]
CLASSES = ["Nebula", "Spiral Galaxy", "Elliptical Galaxy", "Star Cluster", "Night Sky & Horizon"]
NONOBJ = CLASSES[-1]
print("영역", len(ids), "clear", len(CLEAR), {c: y.count(c) for c in CLASSES})
"""))

cells.append(md("""## 4. 모델들

| 태그 | 모델 | 성격 |
|---|---|---|
| B32 | ViT-B/32 (openai) | 로컬 ONNX 실험과 같은 모델(비교 기준) |
| L14 | ViT-L/14 (openai) | 약 3배 큰 CLIP |
| SigLIP | ViT-B-16-SigLIP (webli) | sigmoid 손실로 학습된 최신 대조 모델 |

각 모델에서 이미지 임베딩·텍스트 임베딩(프롬프트 v1/v2 평균)을 만들고 같은 지표로 채점한다.
"""))
cells.append(code("""import open_clip
PROMPTS = """ + json.dumps(PROMPTS, ensure_ascii=False) + """
PROMPTS_V2 = """ + json.dumps(PROMPTS_V2, ensure_ascii=False) + """

MODELS = [("B32", "ViT-B-32", "openai"), ("L14", "ViT-L-14", "openai"), ("SigLIP", "ViT-B-16-SigLIP", "webli")]

def embed(model, preprocess, images, batch=8):
    outs = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.stack([preprocess(im) for im in images[i:i + batch]]).to(device)
            f = model.encode_image(x).float()
            outs.append(f / f.norm(dim=-1, keepdim=True))
    return torch.cat(outs).cpu().numpy()

def text_embeds(model, tokenizer, prompts):
    classes, embs = [], []
    with torch.no_grad():
        for c, ps in prompts.items():
            tok = tokenizer(ps).to(device)
            if isinstance(tok, dict): tok = tok["input_ids"] if "input_ids" in tok else list(tok.values())[0]
            t = model.encode_text(tok).float()
            t = t / t.norm(dim=-1, keepdim=True)
            m = t.mean(0)
            classes.append(c); embs.append((m / m.norm()).cpu().numpy())
    return classes, np.stack(embs)

RESULTS = {}
for tag, name, pretrained in MODELS:
    print("=" * 60, tag, name, pretrained)
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained, device=device)
        model.eval()
        tokenizer = open_clip.get_tokenizer(name)
        t0 = time.time(); F = embed(model, preprocess, crops); t_crops = time.time() - t0
        t0 = time.time(); FI = embed(model, preprocess, [load(n) for n in NAMES]); t_imgs = time.time() - t0
        n_par = sum(p.numel() for p in model.parameters())
        # 배치1 지연(웜업 후 20회)
        with torch.no_grad():
            x = torch.stack([preprocess(crops[0])]).to(device)
            for _ in range(3): model.encode_image(x)
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(20): model.encode_image(x)
            if device == "cuda": torch.cuda.synchronize()
            ms = (time.time() - t0) / 20 * 1000
        RESULTS[tag] = {"params_m": round(n_par / 1e6, 1), "size_fp32_mb": round(n_par * 4 / 1e6, 0),
                        "ms_per_crop": round(ms, 1), "F": F, "FI": FI,
                        "classes_v1": text_embeds(model, tokenizer, PROMPTS),
                        "classes_v2": text_embeds(model, tokenizer, PROMPTS_V2),
                        "sec_crops": round(t_crops, 1), "sec_images": round(t_imgs, 1)}
        print(f"params {n_par/1e6:.1f}M  crop {ms:.1f} ms  (images {t_imgs:.1f}s)")
    except Exception as e:
        print("FAILED", tag, type(e).__name__, e)
"""))

cells.append(md("## 5. 채점 (로컬 run_exp.py 와 같은 지표)"))
cells.append(code("""from scipy.stats import rankdata

def macro_f1(yt, yp):
    out = {}
    for c in CLASSES:
        tp = sum(1 for a, b in zip(yt, yp) if a == c and b == c)
        fp = sum(1 for a, b in zip(yt, yp) if a != c and b == c)
        fn = sum(1 for a, b in zip(yt, yp) if a == c and b != c)
        p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
        out[c] = 2 * p * r / (p + r) if p + r else 0
    return round(sum(out.values()) / len(out), 3), out

def auc(yb, s):
    yb = np.asarray(yb, float); r = rankdata(s); P, N = yb.sum(), (1 - yb).sum()
    return float((r[yb == 1].sum() - P * (P + 1) / 2) / (P * N))

def sweep(yb, s):
    yb = np.asarray(yb, int); rows = []
    for thr in np.unique(s)[::-1]:
        pr = s >= thr; tp = int((pr & (yb == 1)).sum()); fp = int((pr & (yb == 0)).sum())
        fn = int(((~pr) & (yb == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
        rows.append((thr, p, r, 2 * p * r / (p + r) if p + r else 0, tp, fp))
    return max(rows, key=lambda t: (t[3], t[2], t[0]))

yb = [t != NONOBJ for t in y]
summary = []
for tag, R in RESULTS.items():
    for pv in ("v1", "v2"):
        classes, T = R[f"classes_{pv}"]
        lg = R["F"] @ T.T; pred = [classes[i] for i in lg.argmax(1)]
        sm = np.exp(lg * 20); sm /= sm.sum(1, keepdims=True)
        score = 1 - sm[:, classes.index(NONOBJ)]
        thr, p, r, f1, tp, fp = sweep(yb, score)
        f1m, _ = macro_f1(y, pred)
        kept_obj = sum(1 for i in range(len(y)) if yb[i] and score[i] >= thr)
        kept_non = sum(1 for i in range(len(y)) if not yb[i] and score[i] >= thr)
        # 이미지 단위(영역 필터 후 최대 영역 대표)
        hyb = {}
        for n in NAMES:
            sel = [(area_of[i], pred[i]) for i in range(len(y)) if img_of[i] == n and score[i] >= thr and pred[i] != NONOBJ]
            sel.sort(reverse=True); hyb[n] = sel[0][1] if sel else NONOBJ
        acc_img = sum(hyb.get(n, NONOBJ) == LABELS["image_gt"][n] for n in NAMES) / max(1, len(NAMES))
        lg_i = R["FI"] @ T.T; pred_i = [classes[i] for i in lg_i.argmax(1)]
        acc_whole = sum(pred_i[k] == LABELS["image_gt"][n] for k, n in enumerate(NAMES)) / max(1, len(NAMES))
        summary.append({"model": tag, "prompt": pv, "region_acc": round(sum(a == b for a, b in zip(y, pred)) / len(y), 3),
                        "region_acc_clear": round(sum(y[i] == pred[i] for i in CLEAR) / len(CLEAR), 3),
                        "macro_f1": f1m, "auc": round(auc(yb, score), 3),
                        "precision_at_best": round(p, 3), "recall_at_best": round(r, 3),
                        "obj_kept": f"{kept_obj}/{sum(yb)}", "fp_kept": f"{kept_non}/{len(yb)-sum(yb)}",
                        "image_acc_hybrid": round(acc_img, 3), "image_acc_whole": round(acc_whole, 3),
                        "ms_per_crop": R["ms_per_crop"], "params_m": R["params_m"], "size_fp32_mb": R["size_fp32_mb"]})
        if pv == "v2":
            print(f"--- {tag} v2 이미지별: " + ", ".join(f"{n.replace('_',' ')[:14]}:{'O' if hyb.get(n)==LABELS['image_gt'][n] else 'X'}"
                                                          for n in NAMES))

import pandas as pd
df = pd.DataFrame(summary)
display(df)
df.to_json("/content/results_gpu_compare.json", orient="records", force_ascii=False, indent=1)
print("saved /content/results_gpu_compare.json")
"""))

cells.append(md("""## 6. 정리해서 볼 것

1. **모델을 키우면 오르는가?** `region_acc_clear`(경계 사례 제외)와 `macro_f1` 비교. 특히 타원은하·성단.
2. **오브젝트 필터**: `auc` 와 `recall_at_best`/`precision_at_best`, `fp_kept`.
   별소리에는 "오탐을 줄이면서 정답을 놓치지 않는" 지점이 중요하다.
3. **비용**: `ms_per_crop`(GPU, 배치1) vs 로컬 ONNX CPU 39~52ms, 브라우저 WASM 217ms.
   `size_fp32_mb` 는 브라우저/모바일 탑재 판단의 기준(int8 양자화 시 약 1/4).
4. 결과 JSON(`/content/results_gpu_compare.json`)을 `vision_model_exp/` 로 내려받아 요약표에 합친다.

> 주의: 이미지 13장·영역 52개는 **작은 표본**이다. 모델 간 차이가 1~2개 샘플 차이로 뒤집힐 수 있으니
> 절대 수치보다 "어떤 오류가 줄어드는가"를 보라.
"""))

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "cells": cells}
out = HERE / "Astro_Vision_AI_Exp.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out, round(out.stat().st_size / 1e6, 2), "MB", len(cells), "cells")
