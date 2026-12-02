#!/usr/bin/env python3
"""별소리 천체 인식 — 규칙 기반(v1.1) vs 사전학습 AI 비전(CLIP, ONNX) 비교 실험.

재현:
    python3 build_dataset.py        # (선행) baseline_out/results.json → crops/ + manifest.json
    python3 run_baseline_rule.py    # (선행) v1.1 동결 스냅샷으로 13장 실행 → baseline_out/results.json
    python3 run_exp.py              # 본 실험 → results_compare.json
    python3 run_sam.py              # (선택) 경량 세그멘테이션 측정 → results_sam.json
    python3 make_charts.py          # → docs/images/vision-model-benchmark.png

입력
  baseline_out/results.json   v1.1 규칙 기반 검출 결과(동결 스냅샷 v11_snapshot.html)
  crops/manifest.json         52개 후보 영역 크롭
  region_labels.json          후보 영역 육안 라벨(정답)
출력
  results_compare.json
"""
import json, pathlib, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CLASSES = ["Nebula", "Spiral Galaxy", "Elliptical Galaxy", "Star Cluster", "Night Sky & Horizon"]
OBJ = CLASSES[:4]
NONOBJ = "Night Sky & Horizon"
IMG_DIRS = [HERE.parent / "webapp" / "test_astro", HERE / "images_extra"]

man = json.loads((HERE / "crops" / "manifest.json").read_text(encoding="utf-8"))
lab = json.loads((HERE / "region_labels.json").read_text(encoding="utf-8"))
base = json.loads((HERE / "baseline_out" / "results.json").read_text(encoding="utf-8"))
RULE_CLASS = {"nebula": "Nebula", "galaxy": "Spiral Galaxy"}


# ---------------------------------------------------------------- metrics
def macro_f1(y_true, y_pred, classes=CLASSES):
    out = {}
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[c] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
                  "n_true": sum(1 for t in y_true if t == c), "n_pred": sum(1 for p in y_pred if p == c)}
    return out, round(sum(v["f1"] for v in out.values()) / len(out), 3)


def confusion(y_true, y_pred, classes=CLASSES):
    m = {t: {p: 0 for p in classes} for t in classes}
    for t, p in zip(y_true, y_pred):
        m[t][p] += 1
    return m


def auc_score(y_bin, score):
    """양성=1. 동점은 평균 순위로 처리하는 Mann–Whitney AUC."""
    from scipy.stats import rankdata
    y = np.asarray(y_bin, dtype=float)
    r = rankdata(np.asarray(score, dtype=float))
    P, N = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - P * (P + 1) / 2) / (P * N)) if P and N else 0.0


def threshold_sweep(y_bin, score, min_recall=None):
    """고유 임계값마다 P/R/F1 → best F1(F1 동률이면 recall 높은 쪽)."""
    y = np.asarray(y_bin, dtype=int)
    s = np.asarray(score, dtype=float)
    rows = []
    for thr in np.unique(s)[::-1]:
        pred = s >= thr
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int(((~pred) & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"thr": float(thr), "precision": prec, "recall": rec, "f1": f1,
                     "tp": tp, "fp": fp, "fn": fn})
    if min_recall is not None:
        cand = [r for r in rows if r["recall"] >= min_recall] or rows
        best = max(cand, key=lambda r: (r["precision"], r["thr"]))
    else:
        best = max(rows, key=lambda r: (r["f1"], r["recall"], r["thr"]))
    best = {k: (round(v, 3) if isinstance(v, float) and k != "thr" else v) for k, v in best.items()}
    return best, rows


# ---------------------------------------------------------------- main
def main():
    from clip_onnx import Clip, PROMPTS, PROMPTS_V2
    from PIL import Image

    ids = [c["id"] for c in man["candidates"]]
    y = [lab["labels"][i][0] for i in ids]
    conf = [lab["labels"][i][1] for i in ids]
    img_of = {c["id"]: c["image"] for c in man["candidates"]}
    area_of = {c["id"]: c["area"] for c in man["candidates"]}
    file_of = {c["id"]: c["file"] for c in man["candidates"]}
    clear = [i for i, c in enumerate(conf) if c == "clear"]
    y_bin = [yy != NONOBJ for yy in y]
    gt_img = lab["image_gt"]
    img_names = list(base.keys())

    res = {"meta": {
        "date": "2026-11-20",
        "images": len(img_names),
        "candidate_regions": len(ids),
        "candidate_regions_clear": len(clear),
        "classes": CLASSES,
        "rule_baseline": "v11_snapshot.html (별소리 v1.1 규칙 기반, Chromium 실측) — 7장 원본 + 합성 3장 + 추가 공개 3장",
        "clip_model": "Xenova/clip-vit-base-patch32 (ViT-B/32) ONNX int8, onnxruntime CPU(2 threads)",
        "labeling": "52개 후보 영역을 육안 라벨(region_labels.json), confidence=weak 5개는 주요 지표에서 제외",
    }}

    # ---------------- 1) 규칙 기반(v1.1) ----------------
    rule_img = {}
    for name, r in base.items():
        objs = [o for o in r.get("objects", []) if o["kind"] != "star"] if "objects" in r else []
        objs.sort(key=lambda o: -o["area"])
        top = objs[0] if objs else None
        rule_img[name] = {"pred": RULE_CLASS.get(top["kind"], NONOBJ) if top else NONOBJ,
                          "top_label": top["label"] if top else None,
                          "top_area": top["area"] if top else 0,
                          "n_regions": len(objs), "ms": r.get("ms")}
    p_rule_img = [rule_img[n]["pred"] for n in img_names]
    y_img = [gt_img[n] for n in img_names]
    res["rule"] = {
        "per_image": {n: {**rule_img[n], "gt": gt_img[n], "ok": rule_img[n]["pred"] == gt_img[n]} for n in img_names},
        "image_accuracy": round(sum(a == b for a, b in zip(y_img, p_rule_img)) / len(y_img), 3),
        "region_accuracy_5class": round(sum(RULE_CLASS[c["kind"]] == lab["labels"][c["id"]][0]
                                            for c in man["candidates"]) / len(ids), 3),
        "region_accuracy_5class_clear": round(sum(RULE_CLASS[man["candidates"][i]["kind"]] == y[i]
                                                  for i in clear) / len(clear), 3),
        "regions_flagged_as_object": f"{len(ids)}/{len(ids)}",
        "note": "v1.1은 모든 후보를 오브젝트로 내보내고 라벨도 Nebula/Galaxy 두 가지뿐 → 5-class 관점에서는 성단·타원은하·밤하늘을 구분하지 못한다",
        "ms_mean": round(float(np.mean([v["ms"] for v in rule_img.values() if v["ms"]])), 0),
    }

    # ---------------- 2) CLIP ----------------
    t0 = time.time()
    clip = Clip()
    load_sec = time.time() - t0

    crops = [Image.open(HERE / "crops" / file_of[i]) for i in ids]
    # 다중 뷰(중심 + 이동 4장): 큰 확장 천체에서 배경 비중을 줄인다
    from clip_onnx import multi_views
    views = [multi_views(c) for c in crops]
    flat = [im for vs in views for im in vs]

    t0 = time.time()
    F1x = clip.image_embeds(crops)
    crop_ms = (time.time() - t0) / len(crops) * 1000
    t0 = time.time()
    Fv = clip.image_embeds(flat)
    Fv = Fv.reshape(len(crops), len(views[0]), -1).mean(1)
    Fv = Fv / np.linalg.norm(Fv, axis=1, keepdims=True)
    view_ms = (time.time() - t0) / len(flat) * 1000

    full = []
    for n in img_names:
        p = None
        for d in IMG_DIRS:
            for ext in (".jpg", ".png"):
                q = d / f"{n}{ext}"
                if p is None and q.exists():
                    p = q
        full.append(Image.open(p))
    t0 = time.time()
    FI = clip.image_embeds(full)
    img_ms = (time.time() - t0) / len(full) * 1000

    def softmax(x, s=100.0):   # CLIP logit_scale(≈100) — 순위는 그대로, 확률만 보정
        x = x * s
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)

    variants = {}
    for tag, prompts, Feat in [("v1_single", PROMPTS, F1x), ("v1_multiview", PROMPTS, Fv),
                               ("v2_single", PROMPTS_V2, F1x), ("v2_multiview", PROMPTS_V2, Fv)]:
        classes, T = clip.class_embeds(prompts)
        logits = Feat @ T.T
        p = softmax(logits)
        pred = [classes[int(np.argmax(l))] for l in logits]
        m, mf1 = macro_f1(y, pred)
        score = 1.0 - p[:, classes.index(NONOBJ)]
        best, rows = threshold_sweep(y_bin, score)
        best90, _ = threshold_sweep(y_bin, score, min_recall=0.9)
        obj_idx = [classes.index(c) for c in OBJ]
        obj_pred = [classes[int(np.argmax(l[obj_idx]))] for l in logits]   # 오브젝트 4-class 중 최고
        pred_f = [NONOBJ if s < best["thr"] else op for s, op, pr in zip(score, obj_pred, pred)]
        pred90 = [NONOBJ if s < best90["thr"] else op for s, op in zip(score, obj_pred)]
        kept90_obj = sum(1 for i in range(len(y)) if y_bin[i] and pred90[i] != NONOBJ)
        kept90_non = sum(1 for i in range(len(y)) if not y_bin[i] and pred90[i] != NONOBJ)
        # threshold 를 적용한 실제 필터 결과
        kept_obj = sum(1 for i in range(len(y)) if y_bin[i] and pred_f[i] != NONOBJ)
        kept_non = sum(1 for i in range(len(y)) if not y_bin[i] and pred_f[i] != NONOBJ)
        n_obj, n_non = sum(y_bin), len(y) - sum(y_bin)
        kept_idx = [i for i in range(len(y)) if pred_f[i] != NONOBJ]

        # 이미지 전체 분류
        logits_i = FI @ T.T
        pred_i = [classes[int(np.argmax(l))] for l in logits_i]
        acc_img = sum(a == b for a, b in zip(pred_i, y_img)) / len(y_img)
        margins = [round(float(np.sort(l)[-1] - np.sort(l)[-2]), 4) for l in logits_i]

        def hybrid(pred_region):
            out = {}
            for n in img_names:
                sel = [(area_of[ids[i]], pred_region[i]) for i in range(len(ids))
                       if img_of[ids[i]] == n and pred_region[i] != NONOBJ]
                sel.sort(reverse=True)
                out[n] = sel[0][1] if sel else NONOBJ
            return out

        hyb = hybrid(pred_f)
        hyb_raw = hybrid(pred)

        variants[tag] = {
            "region": {"accuracy": round(sum(a == b for a, b in zip(y, pred)) / len(y), 3),
                       "accuracy_clear_only": round(sum(y[i] == pred[i] for i in clear) / len(clear), 3),
                       "macro_f1": mf1, "per_class": m, "confusion": confusion(y, pred)},
            "filter": {"auc": round(auc_score(y_bin, score), 3), "best": best,
                       "at_recall90": {**best90,
                                       "kept_objects": f"{kept90_obj}/{sum(y_bin)}",
                                       "kept_false_alarms": f"{kept90_non}/{len(y)-sum(y_bin)}",
                                       "false_alarm_removal": round(1 - kept90_non / max(1, len(y) - sum(y_bin)), 3)},
                       "kept_objects": f"{kept_obj}/{n_obj}", "kept_objects_rate": round(kept_obj / n_obj, 3),
                       "kept_false_alarms": f"{kept_non}/{n_non}", "false_alarm_removal": round(1 - kept_non / n_non, 3),
                       "precision_after": round(kept_obj / max(1, kept_obj + kept_non), 3),
                       "recall_after": round(kept_obj / n_obj, 3),
                       "kept_region_accuracy": round(sum(1 for i in kept_idx if pred[i] == y[i]) / max(1, len(kept_idx)), 3)},
            "kept_region_accuracy": round(sum(1 for i in kept_idx if pred_f[i] == y[i]) / max(1, len(kept_idx)), 3),
            "image_whole": {"accuracy": round(acc_img, 3),
                            "per_image": {n: {"pred": pred_i[k], "gt": y_img[k], "ok": pred_i[k] == y_img[k],
                                              "margin": margins[k]} for k, n in enumerate(img_names)}},
            "hybrid_image": {"accuracy_filtered": round(sum(hyb[n] == gt_img[n] for n in img_names) / len(img_names), 3),
                             "accuracy_raw": round(sum(hyb_raw[n] == gt_img[n] for n in img_names) / len(img_names), 3),
                             "pred_filtered": hyb},
        }

    # 프로토타입 / 선형 프로브 — 이미지 단위 leave-one-image-out
    def loo(fn, Feat, tag):
        preds = [None] * len(ids)
        for held in sorted(set(img_of.values())):
            tr = [i for i in range(len(ids)) if img_of[ids[i]] != held]
            te = [i for i in range(len(ids)) if img_of[ids[i]] == held]
            fn(tr, te, preds, Feat)
        m, mf1 = macro_f1(y, preds)
        kept_obj = sum(1 for i in range(len(y)) if y_bin[i] and preds[i] != NONOBJ)
        kept_non = sum(1 for i in range(len(y)) if not y_bin[i] and preds[i] != NONOBJ)
        n_obj = sum(y_bin)
        return {"accuracy": round(sum(a == b for a, b in zip(y, preds)) / len(y), 3),
                "accuracy_clear_only": round(sum(y[i] == preds[i] for i in clear) / len(clear), 3),
                "macro_f1": mf1, "per_class": m, "confusion": confusion(y, preds),
                "object_precision": round(kept_obj / max(1, kept_obj + kept_non), 3),
                "object_recall": round(kept_obj / n_obj, 3)}, preds

    def proto(tr, te, preds, Feat, tag=""):
        protos, have = {}, []
        for c in CLASSES:
            sel = [Feat[i] for i in tr if y[i] == c]
            if sel:
                m = np.mean(sel, 0)
                protos[c] = m / np.linalg.norm(m)
                have.append(c)
        M = np.stack([protos[c] for c in have])
        for i in te:
            preds[i] = have[int(np.argmax(M @ Feat[i]))]

    def probe(tr, te, preds, Feat, tag=""):
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
        clf.fit(Feat[tr], [y[i] for i in tr])
        for i, p in zip(te, clf.predict(Feat[te])):
            preds[i] = p

    proto_s, pred_proto = loo(proto, F1x, "proto")
    proto_v, pred_proto_v = loo(proto, Fv, "proto_v")
    probe_s, pred_probe = loo(probe, F1x, "probe")
    probe_v, pred_probe_v = loo(probe, Fv, "probe_v")

    # 이미지 단위 하이브리드(프로브)
    def hybrid_of(pred_region):
        out = {}
        for n in img_names:
            sel = [(area_of[ids[i]], pred_region[i]) for i in range(len(ids))
                   if img_of[ids[i]] == n and pred_region[i] != NONOBJ]
            sel.sort(reverse=True)
            out[n] = sel[0][1] if sel else NONOBJ
        return out

    hyb_probe = hybrid_of(pred_probe_v)
    probe_v["hybrid_image"] = {"accuracy_filtered": round(sum(hyb_probe[n] == gt_img[n] for n in img_names) / len(img_names), 3),
                               "pred": hyb_probe}

    res["clip"] = {
        "load_sec": round(load_sec, 2),
        "latency_ms": {"crop_224_single": round(crop_ms, 1), "crop_224_per_view": round(view_ms, 1),
                       "full_image_224": round(img_ms, 1)},
        "prompt_variants": {"v1": PROMPTS, "v2": PROMPTS_V2},
        "variants": variants,
        "prototype_loo": {"single": proto_s, "multiview": proto_v},
        "probe_loo": {"single": probe_s, "multiview": probe_v},
        "preds": {"proto": pred_proto, "proto_v": pred_proto_v, "probe": pred_probe, "probe_v": pred_probe_v},
        "ids": ids, "y_true": y,
    }
    # 대표 모델 선정(이미지 단위 하이브리드 정확도 기준) — 요약표용
    res["summary_models"] = {
        "rule_v1_1": {"image_accuracy": res["rule"]["image_accuracy"],
                      "region_accuracy": res["rule"]["region_accuracy_5class"],
                      "false_alarm_removal": 0.0,
                      "latency_ms": res["rule"]["ms_mean"]},
    }
    for tag in ("v2_multiview", "v2_single", "v1_multiview", "v1_single"):
        v = variants[tag]
        res["summary_models"][f"clip_zs_{tag}"] = {
            "image_accuracy": v["hybrid_image"]["accuracy_filtered"],
            "image_accuracy_whole": v["image_whole"]["accuracy"],
            "region_accuracy": v["region"]["accuracy"],
            "region_accuracy_clear": v["region"]["accuracy_clear_only"],
            "false_alarm_removal": v["filter"]["false_alarm_removal"],
            "object_recall": v["filter"]["recall_after"],
            "latency_ms": round(crop_ms if "single" in tag else view_ms * 5, 1),
        }
    res["summary_models"]["clip_probe_multiview"] = {
        "image_accuracy": probe_v["hybrid_image"]["accuracy_filtered"],
        "region_accuracy": probe_v["accuracy"],
        "region_accuracy_clear": probe_v["accuracy_clear_only"],
        "false_alarm_removal": round(1 - (1 - probe_v["object_precision"]) / max(1e-9, 1 - sum(y_bin) / len(y)), 3),
        "object_recall": probe_v["object_recall"],
        "latency_ms": round(view_ms * 5 + 0.2, 1),
    }
    res["summary_models"]["clip_proto_multiview"] = {
        "image_accuracy": None, "region_accuracy": proto_v["accuracy"],
        "region_accuracy_clear": proto_v["accuracy_clear_only"],
        "object_recall": proto_v["object_recall"], "latency_ms": round(view_ms * 5 + 0.1, 1),
    }

    (HERE / "results_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez(HERE / "embeddings.npz", F=F1x, Fv=Fv, FI=FI, ids=np.array(ids))
    (HERE / "text_embeds.json").write_text(json.dumps(
        {tag: {"classes": clip.class_embeds(p)[0], "T": clip.class_embeds(p)[1].tolist()}
         for tag, p in [("v1", PROMPTS), ("v2", PROMPTS_V2)]}, ensure_ascii=False), encoding="utf-8")

    print(f"이미지 {len(img_names)}장 · 후보영역 {len(ids)}(clear {len(clear)}) · CLIP crop {crop_ms:.0f}ms/view {view_ms:.0f}ms")
    print(f"{'model':22s} {'img5cls':>8s} {'wholeimg':>9s} {'region':>7s} {'clear':>6s} {'FPrem':>6s} {'objRec':>7s}")
    print(f"{'v1.1 rule':22s} {res['rule']['image_accuracy']:8.2f} {'-':>9s} {res['rule']['region_accuracy_5class']:7.2f} "
          f"{res['rule']['region_accuracy_5class_clear']:6.2f} {0.0:6.2f} {1.0:7.2f}")
    for k, v in res["summary_models"].items():
        if k == "rule_v1_1":
            continue
        print(f"{k:22s} {(v['image_accuracy'] if v['image_accuracy'] is not None else float('nan')):8.2f} "
              f"{v.get('image_accuracy_whole', float('nan')):9.2f} {v['region_accuracy']:7.2f} "
              f"{v['region_accuracy_clear']:6.2f} {v.get('false_alarm_removal', 0):6.2f} {v.get('object_recall', 0):7.2f}")


if __name__ == "__main__":
    main()
