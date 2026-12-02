# experiments — 2026-11-20 AI 비전 모델 비교

별소리 v1.1 의 규칙 기반 검출기와 사전학습 비전 모델(CLIP 계열·SAM)을 **같은 조건에서 비교**한 실험입니다.
결과 요약과 해석은 [`VISION_EXPERIMENT.md`](VISION_EXPERIMENT.md) 에 있고, 이 문서는 파일 안내입니다.

## 구성

| 파일 | 역할 |
|---|---|
| `VISION_EXPERIMENT.md` | 실험 요약 — 결과표·비용·사례 분석(발표자료에 그대로 쓴 내용) |
| `build_dataset.py` | 13장 이미지에서 후보 영역 52개를 잘라 데이터셋 구성 |
| `run_baseline_rule.py` | 규칙 기반 기준선(v1.1 동결 스냅샷)으로 후보 판정 |
| `clip_onnx.py` | CLIP ViT-B/32 ONNX int8 실행(파이썬, CPU) + 텍스트 임베딩 생성 |
| `run_exp.py` | 본 실험 — 규칙 vs CLIP 비교, 필터 AUC·정밀도·재현율, 프롬프트 v1/v2 |
| `run_browser_bench.py` | 같은 모델을 브라우저 WASM(onnxruntime-web)으로 돌려 파이썬과 결과 일치·속도 비교 |
| `run_sam.py` | slimSAM-77 int8 세그멘테이션 비용 측정(탈락 후보) |
| `make_charts.py` | 결과 JSON → 차트(`docs/images/vision-model-benchmark.png`) |
| `build_notebook.py` / `Astro_Vision_AI_Exp.ipynb` | Colab(GPU T4) 실행용 노트북 — ViT-L/14 실험 포함 |
| `results_compare.json` | 본 실험 원자료(모델·프롬프트별 지표) |
| `results_browser.json` | 브라우저 WASM 결과 |
| `results_gpu_colab.json` | Colab T4 결과(B/32 fp32 · L/14) |
| `results_sam.json` | SAM 비용 |
| `region_labels.json` | 후보 52개의 육안 라벨(clear 47 / weak 5) |
| `embeddings.npz` | 후보 52개의 CLIP 이미지 임베딩 |
| `crops/` | 라벨링에 쓴 후보 크롭 시트 |

## 재현

이미지 13장은 공개 천체 이미지(성운·은하·성단·밤하늘 풍경)와 합성 이미지 3장이고, 저작권·용량 문제로 저장소에 넣지 않았습니다.
같은 구성으로 돌리려면 `build_dataset.py` 의 소스 목록을 채운 뒤 아래 순서로 실행합니다.

```bash
pip install numpy pillow onnxruntime open_clip_torch torch
python3 build_dataset.py        # 후보 크롭 + 라벨 시트
python3 run_baseline_rule.py    # 규칙 기반 기준선
python3 clip_onnx.py            # CLIP B/32 int8 (CPU) + 텍스트 임베딩
python3 run_exp.py              # 비교·지표
python3 make_charts.py          # 차트
```

GPU 실험(B/32 fp32, L/14)은 `Astro_Vision_AI_Exp.ipynb` 를 Colab T4 에서 실행합니다.

## 한 줄 결론

**CLIP 은 "천체가 있는 영역인가"를 판정하는 필터로 강하고(AUC 0.87~0.89, 오탐 58% 제거, 정답 유지 100%),
5-class 세부 분류는 모델을 키워야 오른다(0.35 → 0.69, ViT-L/14 필요).**
그래서 별소리 v2.0 은 B/32 를 **필터**로만 쓰고, 검출 기하·세부 채점은 경량 CV 에 맡겼습니다.
