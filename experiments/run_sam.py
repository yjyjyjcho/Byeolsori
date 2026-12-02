#!/usr/bin/env python3
"""경량 세그멘테이션(slimSAM-77-uniform, ONNX int8) 측정 — 용량·추론 속도·마스크 품질.

질문: 규칙 기반이 낸 사각 bbox 대신 SAM 마스크를 쓰면 (a) 크기를 줄일 수 있나, (b) 브라우저에서
쓸 만한가. 정답 bbox 가 있는 합성 이미지 2장 + 실제 이미지 4장에서 점 프롬프트(bbox 중심)로 측정.

출력: results_sam.json, crops/_sam_masks.png
"""
import json, pathlib, time
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
M = HERE / "models"
SIZE = 1024

IDS = {"nebula": ["Nebula", 0], "galaxy": ["Spiral Galaxy", 0]}


def session(path, threads=2):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def preprocess(im):
    im = im.convert("RGB")
    w, h = im.size
    s = SIZE / max(w, h)
    nw, nh = round(w * s), round(h * s)
    im2 = im.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (SIZE, SIZE), (0, 0, 0))
    canvas.paste(im2, (0, 0))
    a = np.asarray(canvas, dtype=np.float32) / 255.0
    a = (a - 0.5) / 0.5
    return a.transpose(2, 0, 1)[None].astype(np.float32), s


def find(name):
    for d in (HERE.parent / "webapp" / "test_astro", HERE / "images_extra"):
        for ext in (".jpg", ".png"):
            p = d / f"{name}{ext}"
            if p.exists():
                return p
    raise FileNotFoundError(name)


def iou_box(mask, box):
    x, y, w, h = box
    m = np.zeros_like(mask, dtype=bool)
    m[int(y):int(y + h), int(x):int(x + w)] = True
    inter = (mask & m).sum()
    union = (mask | m).sum()
    return float(inter / max(1, union)), float(inter / max(1, mask.sum())), float(inter / max(1, m.sum()))


def main():
    base = json.loads((HERE / "baseline_out" / "results.json").read_text(encoding="utf-8"))
    gt = json.loads((HERE.parent / "webapp" / "test_astro" / "_synth_gt.json").read_text(encoding="utf-8"))
    enc = session(M / "vision_encoder_quantized.onnx")
    dec = session(M / "prompt_encoder_mask_decoder_quantized.onnx")

    # 정답 bbox(합성)는 1024 캔버스 기준 이미
    targets = []
    targets.append(("_synth_nebula", gt["nebula"]["nebula_bbox"], "정답 성운 bbox"))
    targets.append(("_synth_galaxy", gt["galaxy"]["galaxy_bbox"], "정답 은하 bbox"))
    targets.append(("_synth_galaxy", gt["galaxy"]["elliptical_bbox"], "정답 타원은하 bbox"))
    for n in ["cluster_omega_centauri", "galaxy_m51_whirlpool", "galaxy_m87_elliptical", "nightsky_wide",
              "nebula_orion_hubble"]:
        objs = [o for o in base[n]["objects"] if o["kind"] != "star"]
        objs.sort(key=lambda o: -o["area"])
        if objs:
            targets.append((n, objs[0]["bbox"], f"v1.1 {objs[0]['label']} bbox"))

    out = {"model": "Xenova/slimsam-77-uniform (SAM 77% pruned) ONNX int8",
           "sizes_mb": {"vision_encoder": round((M / "vision_encoder_quantized.onnx").stat().st_size / 1e6, 1),
                        "mask_decoder": round((M / "prompt_encoder_mask_decoder_quantized.onnx").stat().st_size / 1e6, 1)},
           "items": []}
    out["sizes_mb"]["total"] = round(out["sizes_mb"]["vision_encoder"] + out["sizes_mb"]["mask_decoder"], 1)

    cache = {}
    tiles = []
    for name, box, note in targets:
        p = find(name)
        im = Image.open(p)
        if name not in cache:
            x, s = preprocess(im)
            t0 = time.time()
            emb, pos = enc.run(None, {"pixel_values": x})
            enc_ms = (time.time() - t0) * 1000
            cache[name] = (emb, pos, s, im, enc_ms)
        emb, pos, s, im, enc_ms = cache[name]
        # bbox 중심을 1024 좌표계의 점으로
        cx, cy = (box[0] + box[2] / 2) * s, (box[1] + box[3] / 2) * s
        pts = np.array([[[[cx, cy]]]], dtype=np.float32)
        lbl = np.array([[[1]]], dtype=np.int64)
        t0 = time.time()
        iou_scores, masks = dec.run(None, {"input_points": pts, "input_labels": lbl,
                                           "image_embeddings": emb, "image_positional_embeddings": pos})
        dec_ms = (time.time() - t0) * 1000
        # 3개 후보 마스크 중 (a) 예측 IoU 최고, (b) 참조 박스와 가장 잘 맞는 것(오라클 상한)
        best_oracle, k_oracle, area_oracle = -1, 0, 0.0
        for kk in range(3):
            mk = masks[0, 0, kk] > 0.0
            mi = Image.fromarray((mk * 255).astype(np.uint8)).resize((SIZE, SIZE), Image.NEAREST)
            mfull = np.asarray(mi) > 127
            i_, _, _ = iou_box(mfull, [v * s for v in box])
            if i_ > best_oracle:
                best_oracle, k_oracle = i_, kk
                area_oracle = float(mfull.sum() / max(1, box[2] * s * box[3] * s))
        k = int(np.argmax(iou_scores[0, 0]))
        mask = masks[0, 0, k] > 0.0
        # 256 -> 원본 프레임(캔버스 1024) 크기로
        mimg = Image.fromarray((mask * 255).astype(np.uint8)).resize((SIZE, SIZE), Image.NEAREST)
        mask_full = np.asarray(mimg) > 127
        iou, prec, rec = iou_box(mask_full, [v * s for v in box])
        area_ratio = float(mask_full.sum() / max(1, box[2] * s * box[3] * s))
        out["items"].append({"image": name, "ref_box": [round(v, 1) for v in box], "note": note,
                             "encoder_ms": round(enc_ms, 0), "decoder_ms": round(dec_ms, 0),
                             "sam_iou_score": round(float(iou_scores[0, 0, k]), 3),
                             "mask_vs_ref_iou": round(iou, 3), "mask_precision": round(prec, 3),
                             "mask_recall": round(rec, 3), "mask_area_over_bbox": round(area_ratio, 2),
                             "oracle_best_iou": round(best_oracle, 3),
                             "oracle_best_area_over_bbox": round(area_oracle, 2)})
        # 시각화 타일
        ov = Image.new("RGB", (SIZE, SIZE), (0, 0, 0))
        _w, _h = im.size
        _s = SIZE / max(_w, _h)
        ov.paste(im.convert("RGB").resize((round(_w * _s), round(_h * _s)), Image.BICUBIC), (0, 0))
        alpha = Image.fromarray((0.55 * np.asarray(mimg)).astype(np.uint8)).convert("L")
        ov = Image.composite(Image.new("RGB", (SIZE, SIZE), (255, 60, 200)), ov, alpha.point(lambda v: int(v * 0.6)))
        d = ImageDraw.Draw(ov)
        d.rectangle([box[0] * s, box[1] * s, (box[0] + box[2]) * s, (box[1] + box[3]) * s], outline=(0, 255, 120), width=4)
        ov = ov.resize((300, 300))
        tiles.append((f"{name} | {note.split(' ')[0]} IoU={iou:.2f}", ov))

    sheet = Image.new("RGB", (4 * 310, ((len(tiles) + 3) // 4) * 330), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Regular.otf", 15)
    for i, (cap, im) in enumerate(tiles):
        x, y = (i % 4) * 310 + 5, (i // 4) * 330 + 5
        sheet.paste(im, (x, y))
        dr.text((x, y + 302), cap[:40], fill=(255, 220, 120), font=font)
    sheet.save(HERE / "crops" / "_sam_masks.png")

    out["mean_encoder_ms"] = round(float(np.mean([i["encoder_ms"] for i in out["items"]])), 0)
    out["mean_decoder_ms"] = round(float(np.mean([i["decoder_ms"] for i in out["items"]])), 0)
    (HERE / "results_sam.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, ensure_ascii=False))
    for it in out["items"]:
        print(f"  {it['image']:24s} {it['note']:16s} enc {it['encoder_ms']:5.0f}ms dec {it['decoder_ms']:4.0f}ms "
              f"IoU(마스크-박스) {it['mask_vs_ref_iou']:.2f} 면적/박스 {it['mask_area_over_bbox']:.2f} | 최선 {it['oracle_best_iou']:.2f}")


if __name__ == "__main__":
    main()
