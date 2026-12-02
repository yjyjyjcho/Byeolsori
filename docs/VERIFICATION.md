# 검증 기록 — 별소리 v2.0

측정 시점: **2026-12-02**. 브라우저 검증은 Playwright Chromium(헤드리스, 1440×900 · 834×1112 · 390×844)에서 수행했다.
개발 중 사용한 Playwright 회귀 스크립트는 이 저장소에 포함하지 않았다(작업 환경 경로에 묶여 있다). 아래 표는 그 실행 결과와, 이 저장소에서 **다시 돌릴 수 있는 검증**을 구분해 적었다.

## 1. 이 저장소에서 바로 재현할 수 있는 것

| 검증 | 방법 | 결과 |
|---|---|---|
| 빌드 재현성 | `python3 web/build.py` → `web/index.html` | 배포본과 **바이트 단위 동일**(610,696 B, sha256 `b18659a4…`) |
| CLIP API 자기검사 | `python3 clip-api/clip_api.py --self-test` | `self-test OK` — 라우팅 6종(`/`·`/health` 503·404·OPTIONS 204·잘못된 JSON 400·잘못된 크롭 400)과 CORS 헤더 확인 |
| 텍스트 임베딩 형식 | `text_embeds.json` v1·v2 각 5클래스 × 512차원 | 앱·서버가 같은 5클래스(`Nebula`·`Spiral Galaxy`·`Elliptical Galaxy`·`Star Cluster`·`Night Sky & Horizon`)를 쓴다 |
| 앱 단독 동작 | `web/index.html` 을 브라우저로 열기 | 샘플 분석·재생·오버레이 저장이 서버 없이 동작(CLIP 은 자동 폴백) |

## 2. 개발 중 회귀 (v1.7 ~ v2.0)

| 스위트 | 지키는 것 | 결과 |
|---|---|---|
| `test_webapp` | 분석·재생·오버레이·BGM 기본 흐름 | 통과 |
| `test_v16_pages` | 4페이지 해시 라우팅·새로고침·뒤로가기 | 통과 |
| `test_mobile_overlay` | 390px 오버레이·범례 클램핑 | 9/9 |
| `test_overlay_responsive` | 3해상도 오버레이 재배치 | 10/10 |
| `test_orchestra_scan` | 오케스트라 14악기 배치·스캔 5방향 | 63/63 |
| `test_crackle_fix` | 파형 피크 ≤0.70·클리핑 0·부하 상한·소프트 클립 | 16/16 |
| `test_density_modes` | 별 밀도 4모드 × 표시/연주 수 | 38/38 |
| `test_playmodes_app` | 클래식 기본값 보존·MST 간선 수·DBSCAN 화음·발음 예산·3모드 오프라인 렌더 | 38/38 |
| `test_modeC_proto` | 성운 하모니 프로토타입 | 25/25 |
| `test_bgm_layer` / `test_bgm_fixes` / `test_bgm_planet` | 루프 겹치기 30초·1분·3분·5분, 내보내기, 행성 BGM | 27/27 · 8/8 · 74/74 |
| `test_clip_filter` (v2.0 신규) | 후보 전송→오탐 제거 반영 / 서버 미응답 폴백(객체 유지) / 토글 OFF 시 요청 0건 / 실제 CLIP 서버 응답 | 11/11 |
| `test_mobile_audio_perf` | 4배 CPU 스로틀에서 재생 유지 | 통과 |

## 3. 이번 릴리스에서 다시 측정한 값

**CLIP API 로컬 기동** (CLIP ViT-B/32 ONNX int8, CPU 3스레드, `CLIP_DROP_P=0.7`)

```
GET /health → {"ok": true, "service": "byeolsori-clip", "version": "2.0.0",
               "model": "CLIP ViT-B/32 ONNX int8", "text_embeds": "v2",
               "warmup_ms": 83.1, "threads": 3, "device": "cpu"}
```

**앱 + 필터 end-to-end** (샘플 이미지, 1440×900 / 390×844)

| 화면 | 필터 상태 문구 | 콘솔 오류 | 가로 넘침 |
|---|---|---|---|
| 데스크톱 | `후보 8개 중 오탐 3개 제거 · 천체 5개 유지 · CLIP 1241ms` | 0 | 0px |
| 모바일 390 | `후보 8개 중 오탐 3개 제거 · 천체 5개 유지 · CLIP 1094ms` | 0 | 0px |

> 1241ms 는 크롭 인코딩 + 전송 + 추론을 모두 포함한 브라우저 체감 시간이다. 모델 추론 자체는 크롭당 48ms(CPU) 수준이며, 후보 8개를 한 요청으로 보낸다.
> 이 값은 로컬 루프백 측정이라 네트워크가 붙으면 늘어난다. 앱은 6초에서 끊고 폴백한다.

**폴백 확인** — 서버를 끄고 같은 화면을 열면 상태 문구가
`🤖 M8 CLIP 응답 없음(Failed to fetch) — 기존 경량 CV 결과로 계속합니다.` 로 바뀌고, 객체·오버레이·연주는 그대로 동작한다(v2.0 배포 직후 실측).

## 4. AI 비전 실험 (2026-11-20, `experiments/`)

13장(공개 천체 이미지 10 + 합성 3) · 후보 영역 52개(육안 라벨, clear 47 / weak 5) 기준.

| 모델 | 영역 정확도 | macro-F1 | 필터 AUC | 오탐 제거 | 정답 유지 | 추론 |
|---|---|---|---|---|---|---|
| v1.1 규칙 기반 | 0.35 | – | – | 0/19 | 33/33 | 1,269 ms/장 |
| CLIP B/32 int8 · v2 · CPU | 0.60 | 0.48 | 0.87 | 11/19 (58%) | 33/33 | 48 ms/크롭 |
| CLIP B/32 int8 · v2 · 브라우저 WASM | 0.58 | 0.56 | 0.78 | 8/19 | 33/33 | 217 ms/크롭 |
| CLIP ViT-L/14 · v1 · T4 | 0.69 | 0.71 | 0.89 | 10/19 | 32/33 | 56.6 ms/크롭 |
| slimSAM-77 int8 (세그멘테이션) | – | – | – | – | – | 6,008 ms/장 |

- 정밀도 0.63 → 0.81 (B/32 v2, 임계값 테스트셋 선택).
- 소량 학습은 역효과: 이미지 단위 LOO 정확도 프로브 0.48, 프로토타입 0.40 < zero-shot 0.77.
- 원자료: `experiments/results_compare.json`, `results_gpu_colab.json`, `results_sam.json`, `results_browser.json`, 라벨 `region_labels.json`.

## 5. 보안 점검 (공개 배포 전)

| 항목 | 결과 |
|---|---|
| API 키·토큰·비밀번호 | 없음 — 저장소 전체 정규식 스캔(`sk-`·`ghp_`·`AIza`·`Bearer`·`token=`·`password`) 0건 |
| 내부 IP·호스트명 | 없음 — 사설/터널 대역(`100.64.0.0/10` 등)·`192.168`·`.local` 0건 |
| 개인정보 | 웹앱·서버 코드에 이름·메일·전화·계정 링크 없음. 발표자료(PDF)에 발표자 이름만 표기 |
| 외부 스크립트 | `<script src>` 0건 — 인라인만. 앱이 호출하는 외부 주소는 실시간 관측 5계열과 CLIP 엔드포인트뿐 |
| 서버 로그 | 요청 본문·쿼리를 남기지 않음(`log_message` 비활성), 응답은 상태·크롭 수·소요시간만 |
| 모델 무결성 | `install.sh` 가 내려받은 ONNX 의 sha256 을 고정값과 대조, 불일치 시 중단 |
