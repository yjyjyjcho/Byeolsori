#!/usr/bin/env python3
"""발표용 비교 차트: docs/images/vision-model-benchmark.png (2x2)

입력: results_compare.json, results_sam.json, results_browser.json
"""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "docs" / "images" / "vision-model-benchmark.png"
FONT = "/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Regular.otf"
fm.fontManager.addfont(FONT)
plt.rcParams["font.family"] = "Noto Sans CJK KR"
plt.rcParams["axes.unicode_minus"] = False

R = json.loads((HERE / "results_compare.json").read_text(encoding="utf-8"))
S = json.loads((HERE / "results_sam.json").read_text(encoding="utf-8"))
B = json.loads((HERE / "results_browser.json").read_text(encoding="utf-8"))

SHORT = {"rule_v1_1": "v1.1\n규칙 기반", "clip_zs_v1_single": "CLIP zs\nv1프롬프트",
         "clip_zs_v2_single": "CLIP zs\nv2프롬프트", "clip_zs_v1_multiview": "CLIP zs\nv1 다중뷰",
         "clip_zs_v2_multiview": "CLIP zs\nv2 다중뷰", "clip_probe_multiview": "CLIP+선형\n프로브",
         "clip_proto_multiview": "CLIP\n프로토타입"}
ORDER = ["rule_v1_1", "clip_zs_v1_single", "clip_zs_v2_single", "clip_zs_v1_multiview",
         "clip_zs_v2_multiview", "clip_proto_multiview", "clip_probe_multiview"]

fig = plt.figure(figsize=(15, 10.5), dpi=110)
fig.suptitle("별소리 — 규칙 기반 CV(v1.1) vs 사전학습 AI 비전 모델 비교 (2026-11-20, 이미지 13장 · 후보영역 52개)",
             fontsize=17, fontweight="bold", y=0.985)
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.24, left=0.07, right=0.97, top=0.90, bottom=0.09)

# ---------- (A) 영역 5-class 정확도 & 오탐 제거율 ----------
ax = fig.add_subplot(gs[0, 0])
acc, f1, fp = [], [], []
for k in ORDER:
    v = R["summary_models"][k]
    acc.append(v["region_accuracy"])
    if k == "rule_v1_1":
        f1.append(None); fp.append(0.0)
    elif k.startswith("clip_zs"):
        tag = k.replace("clip_zs_", "")
        f1.append(R["clip"]["variants"][tag]["region"]["macro_f1"])
        fp.append(R["clip"]["variants"][tag]["filter"]["best"]["precision"])
    elif "probe" in k:
        f1.append(R["clip"]["probe_loo"]["multiview"]["macro_f1"]); fp.append(0.0)
    else:
        f1.append(R["clip"]["prototype_loo"]["multiview"]["macro_f1"]); fp.append(0.0)
x = np.arange(len(ORDER)); w = 0.38
ax.bar(x - w / 2, acc, w, color="#2e6fdb", label="영역 5-class 정확도")
ax.bar(x + w / 2, [v if v is not None else 0 for v in f1], w, color="#f2a93b", label="macro-F1 (5-class)")
for i, v in enumerate(acc):
    ax.text(x[i] - w / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)
for i, v in enumerate(f1):
    if v is not None:
        ax.text(x[i] + w / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([SHORT[k] for k in ORDER], fontsize=8.5)
ax.set_ylim(0, 0.85); ax.set_ylabel("정확도 및 F1 값")
ax.set_title("(A) 후보 영역 분류 — v1.1은 성단·타원은하·밤하늘을 원리적으로 구분 못 함", fontsize=11)
ax.legend(fontsize=8.5, loc="upper left"); ax.grid(axis="y", alpha=0.25)

# ---------- (B) 오브젝트 필터: 영역 52개 구성 ----------
ax2 = fig.add_subplot(gs[0, 1])
N_OBJ, N_NON = 33, 19
rows = [("v1.1 규칙 기반\n필터 없음 · 정밀도 0.63", N_OBJ, N_NON, 0, None, "#c0392b")]
for tag, lab, color in [("v1_single", "CLIP zs v1프롬프트", "#2e6fdb"),
                        ("v2_single", "CLIP zs v2프롬프트", "#1a9e5c")]:
    f = R["clip"]["variants"][tag]["filter"]
    b = f["best"]
    rows.append((f"{lab}\nAUC {f['auc']:.2f} · 정밀도 {b['precision']:.2f}", b["tp"], b["fp"], N_NON - b["fp"], b, color))
yy = np.arange(len(rows))
for i, (lab, tp, fp, removed, b, color) in enumerate(rows):
    ax2.barh(i, tp, color=color, alpha=0.9)
    ax2.barh(i, fp, left=tp, color="#f2a93b")
    ax2.barh(i, removed, left=tp + fp, color="#cfd8dc")
    ax2.text(tp / 2, i, str(tp), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    if fp:
        ax2.text(tp + fp / 2, i, str(fp), ha="center", va="center", fontsize=10)
    if removed > 2:
        ax2.text(tp + fp + removed / 2, i, f"{removed} 제거", ha="center", va="center", fontsize=9, color="#546e7a")
    if b and b["fn"]:
        ax2.text(N_OBJ - 3, i, f"(놓침 {b['fn']})", ha="right", va="center", fontsize=8, color="#b71c1c")
ax2.set_yticks(yy); ax2.set_yticklabels([r[0] for r in rows], fontsize=9)
ax2.invert_yaxis(); ax2.set_xlim(0, 58)
ax2.set_xlabel("후보 영역 52개 중 (칸)")
ax2.set_title("(B) 오브젝트 검증 — 파랑=정답 유지, 주황=오탐 남김, 회색=오탐 제거\nv1.1 오탐 19개 중 11개를 AI가 걸러냄 (정답 33개는 모두 유지)", fontsize=10)


# ---------- (C) 비용: 속도 & 용량 ----------
ax3 = fig.add_subplot(gs[1, 0])
items = [("v1.1 규칙 기반\n(브라우저 JS, 장당)", R["rule"]["ms_mean"], 0.0, "#c0392b"),
         ("CLIP ViT-B/32\n(CPU 2스레드, 크롭당)", R["clip"]["latency_ms"]["crop_224_single"], 89.1, "#1a9e5c"),
         ("CLIP ViT-B/32\n(브라우저 WASM, 크롭당)", B["avg_ms"], 89.1, "#2e6fdb"),
         ("slimSAM 인코더\n(CPU 2스레드, 장당)", S["mean_encoder_ms"], S["sizes_mb"]["total"], "#8e44ad")]
y = np.arange(len(items))
ax3.barh(y, [i[1] for i in items], color=[i[3] for i in items], alpha=0.85)
for i, (name, ms, mb, _) in enumerate(items):
    ax3.text(ms * 1.05, i, f"{ms:,.0f} ms" + (f" · {mb:.0f} MB" if mb else " · 0 MB"), va="center", fontsize=9)
ax3.set_yticks(y); ax3.set_yticklabels([i[0] for i in items], fontsize=9)
ax3.set_xscale("log"); ax3.set_xlim(10, 30000)
ax3.set_xlabel("1회 추론 시간 (ms, 로그축)")
ax3.set_title("(C) 비용 — 규칙 기반은 픽셀 전수 연산, AI는 224 크롭 1회", fontsize=11)
ax3.grid(axis="x", alpha=0.25)

# ---------- (D) CLIP 혼동행렬 ----------
ax4 = fig.add_subplot(gs[1, 1])
conf = R["clip"]["variants"]["v2_single"]["region"]["confusion"]
CL = R["meta"]["classes"]
M = np.array([[conf[t][p] for p in CL] for t in CL])
im = ax4.imshow(M, cmap="Blues", vmin=0, vmax=M.max())
ax4.set_xticks(range(len(CL))); ax4.set_yticks(range(len(CL)))
ax4.set_xticklabels(["성운", "나선은하", "타원은하", "성단", "밤하늘"], fontsize=9)
ax4.set_yticklabels(["성운", "나선은하", "타원은하", "성단", "밤하늘"], fontsize=9)
for i in range(len(CL)):
    for j in range(len(CL)):
        if M[i, j]:
            ax4.text(j, i, M[i, j], ha="center", va="center", fontsize=11,
                     color="white" if M[i, j] > M.max() * 0.55 else "#222")
ax4.set_xlabel("CLIP 예측"); ax4.set_ylabel("사람 정답")
ax4.set_title("(D) CLIP zero-shot 혼동행렬 (영역 52개) — 필터는 강하고 세부 분류는 약함", fontsize=11)
fig.colorbar(im, ax=ax4, shrink=0.8)

fig.text(0.5, 0.022,
         f"정답 라벨은 후보 영역 52개 육안 라벨(clear 47) · v1.1은 {R['rule']['image_accuracy']:.2f}(13장 중 "
         f"{round(R['rule']['image_accuracy']*13)}장) · CLIP zero-shot 이미지 단위 "
         f"{R['clip']['variants']['v2_single']['image_whole']['accuracy']:.2f} · 표본이 작아 1~2개 차이로 순위가 뒤집힐 수 있음",
         ha="center", fontsize=9, color="#555")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT, OUT.stat().st_size // 1024, "KB")
