# 별소리 (ByeolSori) — 천체 사진을 소리로

**Astronomical Image Sonification Web App powered by Vision AI (CLIP + DoG/DBSCAN/MST) & Web Audio**

밤하늘 사진 한 장을 넣으면 **별·성운·은하·행성을 찾아 표시하고, 그 배치를 12초 음악으로** 들려주는 웹앱입니다.
설치·로그인·서버 없이 `index.html` 파일 하나로 동작합니다.

**🔊 라이브 데모 — <https://jdeepfish.com/byeolsori/>**

![별소리 v2.2 데스크톱 화면](docs/images/byeolsori-v22-desktop.jpg)

<img src="docs/images/byeolsori-v22-mobile.jpg" width="320" alt="별소리 v2.2 모바일 화면 (390×844)">
<img src="docs/images/byeolsori-v22-lab.jpg" width="320" alt="별소리 v2.2 실험실 — 매핑 규칙·비교">

*데스크톱 1440×900 · 모바일 390×844 — 같은 단일 HTML, 같은 코드 경로.*
*왼쪽: v2.2의 모바일 — 4개 페이지 내비에 번호를 붙이고, 설정 카드는 요약만 남긴다.*

> *A single HTML page that reads an astronomical photograph — where the objects are, how bright and how hot
> they are, how they are arranged — and turns that structure into music in the browser.
> Object detection is classic CV (multi-scale DoG) verified by CLIP zero-shot; the layout becomes a score
> through DBSCAN clustering and a minimum spanning tree; sound is synthesized with the Web Audio API.*

---

## 왜 소리인가

천체 사진의 정보 — **무엇이, 어디에, 얼마나 밝게, 어떤 색으로, 어떻게 배열되어 있는가** — 는 전부 시각 채널에만 실려 있습니다.
같은 정보를 소리로 옮기면

- **시각장애 사용자**가 사진을 "들을" 수 있고,
- 눈으로는 구분이 어려운 **구조(성단의 밀집, 성운의 덩어리, 은하의 나선)** 를 귀로 비교할 수 있습니다.

핵심 주장은 하나입니다. **위치·색온도·밝기·공간 구조는 검출·구조화 가능한 정보이고, 그 정보는 좌표와 위상만 바꾸면 그대로 소리의 구조가 된다.**
그래서 별소리는 "이미지를 소리로 바꾸는 생성 모델"이 아니라, **검출 → 구조화 → 매핑**을 각각 설명 가능한 단계로 나눠 만들었습니다.

## 전체 구조

```mermaid
flowchart LR
    A[천체 사진<br/>업로드 · 촬영 · 실시간 관측] --> B[전처리<br/>EXIF 회전 · 리사이즈 · 3차 곡면 광해 차감]
    B --> C[1차 검출 — 경량 CV<br/>다중 스케일 DoG · 고리 대비 SNR · 성운 채점]
    C --> D{후보 크롭}
    D -->|96×96 JPEG| E[CLIP ViT-B/32 zero-shot<br/>성운 · 은하 · 성단 · 밤하늘]
    E -->|광해로 확신되는 후보만 제거| F[확정 객체]
    D -.->|서버 미응답 · 6초 타임아웃| F
    F --> G[구조화<br/>DBSCAN 성단 묶기 · MST 성좌 경로]
    G --> H[매핑<br/>X→시간 Y→음높이 밝기→세기 색온도→악기]
    H --> I[Web Audio 합성<br/>오케스트라 14악기 · 3가지 재생 모드]
    I --> J[BGM 루프 스튜디오<br/>WAV · MP3 내보내기]
```

| 단계 | 하는 일 | 구현 |
|---|---|---|
| **입력** | 파일 선택·촬영, 샘플 이미지, NASA 실시간 관측 5계열 | 브라우저 `File`/`<canvas>`, CORS 실측 통과 소스만 |
| **전처리** | EXIF 회전 보정, 1024px 리사이즈, 3차 다항 곡면으로 지평선 광해 차감 | 순수 JS |
| **1차 검출** | 다중 스케일 DoG(가우시안 차) + 고리 대비 SNR + 성운·은하 5점 채점 + 행성 5종 판별 | 순수 JS 경량 CV (모델 없음) |
| **AI 검증** | 검출 후보를 잘라 **CLIP ViT-B/32 (ONNX int8, 89MB) zero-shot 5-class** 로 재판정 → 광해·건물 불빛 오탐 제거 | `clip-api/` HTTP 서버(선택) |
| **구조화** | 밝은 별 DBSCAN 클러스터링, 성좌 경로 MST, 성운 마스크 연결 성분 | 순수 JS |
| **매핑** | X→시간, Y→음높이(C 펜타토닉), 밝기→세기, 색온도→악기 | 순수 JS |
| **합성** | 오케스트라 14악기(현악·목관·금관·발현·저음/타악), 홀 리버브·스테레오 패닝 | Web Audio API |
| **출력** | 12초 연주, 인식 오버레이 PNG, BGM 루프 WAV·MP3 | Canvas, lamejs 128kbps |

### 3가지 재생 모드

| 모드 | 규칙 | 소리 |
|---|---|---|
| 🎼 **클래식** | 이미지를 고른 방향으로 훑으며 위→높은 음 | 기준선. 스캔 방향 동·서·남·북·방사 |
| ✨ **성좌 경로 (MST)** | 밝은 별들을 **최소 신장 트리**로 이어 하나의 선율로 | 별의 밝기가 경로의 순서를 만든다 |
| 🌫️ **성운 하모니** | 성운을 성가대 패드로, 가까운 별은 **DBSCAN** 으로 묶어 7th·9th 화음 | Rhodes EP + 스트링 패드 + D 서브 드론 |

세 모드는 **같은 사진으로 번갈아 들어 비교**할 수 있고, 방향 스캔(동→·서←·남↓·북↑·방사◎)은 클래식·성운 모드에 적용됩니다.

### v2.0 — AI 정밀 필터 (CLIP) 와 자동 폴백

![AI 정밀 필터 카드](docs/images/byeolsori-v2-clip-filter-card.jpg)

경량 CV 만으로는 **가로등·건물 불빛·비네팅** 같은 밝은 덩어리를 성운으로 오인합니다.
v2.0은 1차 검출이 뽑은 성운·은하 후보와 오탐 의심 별을 **96×96 JPEG 로 잘라 CLIP 서버에 보내고**,
`밤하늘·광해` 확률이 임계값(0.7)을 넘는 후보만 지웁니다.

- 화면에는 `🤖 AI 정밀 필터: 후보 8개 중 오탐 3개 제거 · 천체 5개 유지 · CLIP 1241ms` 처럼 결과가 배지로 표시됩니다.
- **안전장치**: 서버 미응답·6초 타임아웃·CORS 실패면 **아무것도 지우지 않고** 경량 CV 결과로 계속하며, 실패 후 2분간은 재시도하지 않습니다.
- 토글 상태는 브라우저에 기억됩니다. 서버가 꺼져 있어도 앱의 나머지 기능은 전부 동작합니다.

### v2.1 — 전 페이지 배너 접기·펼치기

![모바일 접힌 카드](docs/images/byeolsori-v21-collapsed.jpg)

폰에서 화면을 내리면 설정 카드·설명 문단이 길게 이어져 정작 사진과 결과에 닿기 어려웠습니다.
v2.1은 **메인·우주 이미지·스튜디오·실험실 4개 페이지의 패널 14개**를 제목 줄을 눌러 접고 펼 수 있게 했습니다.

- **접힌 채로도 현재 값이 보인다** — 헤더 오른쪽에 요약(`잔잔 40음 · 150개 · AI ON`, `오케스트라 · 동 →`, `🎼 클래식`, `v1.0 → v2.1 · 12개`)과 `▸/▾` 화살표를 둡니다. 칩을 바꾸면 요약이 즉시 갱신됩니다.
- **기본값은 화면 폭** — 폰·태블릿(≤900px)은 부가 설정·긴 설명이 접힌 채로 열리고, 데스크톱은 펼쳐집니다(버전 기록은 항상 접힘). 사용자가 직접 여닫은 패널만 `localStorage`에 저장됩니다.
- **기존 동작은 그대로** — 14개 패널은 본문을 래퍼로 감싸고 헤더에 버튼을 넣은 것뿐이라, id·이벤트 핸들러·`window.__byeolsori` API·오디오·CLIP·미리보기 캔버스가 모두 그대로입니다. 헤더 터치 영역은 44px입니다.
- **모바일 문서 높이** — 메인 3,334 → 1,927px(−42%), 실험실 3,983 → 871px(−78%), 스튜디오 2,114 → 1,629px(−23%), 우주 이미지 1,957 → 1,667px(−15%).
- 자동 검증용 API도 함께 노출합니다: `window.__byeolsori.ui = { expandAll, collapseAll, open(id), close(id), isOpen(id), state() }`.

### v2.2 — 천문 관측소 다크 에디토리얼 (UI 리디자인)

![v2.2 데스크톱](docs/images/byeolsori-v22-desktop.jpg)

기능은 그대로 두고 **시각 언어만** 다시 짰습니다. v1.6~v2.1의 유리 효과·네온 그라데이션·회전 conic 테두리·그라데이션 글자·이모지 배지가 화면마다 겹쳐 "AI가 만든 티"가 났고, 그 톤이 관측 데이터보다 앞에 섰습니다.
v2.2는 NASA-JPL·Stellarium 계열의 **평평한 다크 계기판**으로 바꿉니다.

- **면은 평평하게** — 배경 `#07090e`~`#0c1018`, 카드 단색, 1px 헤어라인, 반경 4~6px. blur·glow·그라데이션 배경·반짝임 애니메이션을 모두 제거했습니다.
- **포인트 색은 상태에만** — 성광 골드 `#e2b857`(활성·현재·강조 수치), 계기 시안 `#64b5f6`(포커스·계기 값). 그 외는 무채색.
- **숫자는 계기판처럼** — 통계·타임코드·패널 요약에 `tabular-nums`와 모노스페이스 라벨.
- **카피 정제** — "놀라운·직관적인" 같은 추상 형용사와 감탄조를 걷어내고 관측·음향 용어로 정리(치환 72곳). 이모지 배지는 제거하고, 내비게이션 아이콘은 `01`~`04` 번호로 바뀌었습니다.
- **기존 계약 유지** — JS 로직·DOM id 123개·오디오 엔진·CLIP 연동·14개 접기 패널(`window.__byeolsori.ui`)은 한 줄도 바꾸지 않았습니다. 새 CSS는 `<style id="design-v22">` 한 겹을 마지막에 더한 것과 문구 치환뿐입니다(치환표는 커밋 메시지와 `web/src/design_v22.css` 참고).
- **검증** — v2.1 회귀 50/50 재통과, 라이브(https://jdeepfish.com/byeolsori/) 11/11: 본문이 로컬 빌드와 바이트 동일(Cloudflare 비콘 제외), 390·1440 콘솔 오류 0, 패널 14개, CLIP 203ms.

## 실측 근거

### CLIP 을 필터로 쓰는 이유 — 2026-11-20 실험 (13장 · 후보 영역 52개 · 육안 라벨)

| 모델 | 영역 5-class 정확도 | 필터 AUC | 오탐 제거 | 정답 유지 |
|---|---|---|---|---|
| v1.1 규칙 기반 CV | 0.35 | – | 0/19 | 33/33 |
| **CLIP ViT-B/32 int8 · v2 · CPU** | 0.60 | **0.87** | **11/19 (58%)** | **33/33** |
| CLIP ViT-L/14 · T4 GPU | 0.69 | 0.89 | 9/19 | 32/33 |

- 오탐 제거로 **정밀도 0.63 → 0.81**. 임계값은 테스트셋에서 고른 값이므로 낙관적 상한으로 읽어야 합니다.
- 5-class 세부 분류는 모델을 키워야 오르고(0.35 → 0.69) ViT-L/14 급이 필요해, **B/32 는 "천체 영역인가"를 판정하는 필터**로 쓰고 세부 분류는 경량 CV 채점에 맡겼습니다.
- 비용: B/32 int8 은 **48ms/크롭**(CPU 파이썬), **217ms/크롭**(브라우저 WASM), 89MB. 폰 브라우저에 상주시키기엔 무거워 **서버 + 자동 폴백** 구조를 골랐습니다.
- 전체 실험표·비용·사례 분석: [`experiments/VISION_EXPERIMENT.md`](experiments/VISION_EXPERIMENT.md)

### 검증

| 항목 | 결과 |
|---|---|
| 회귀 테스트 | webapp · 4페이지 · 모바일 오버레이 · 오케스트라 63/63 · 지직거림 16/16 · 밀도 38/38 · 재생모드 38/38 · BGM 8/8·27/27·74/74 · 모드C 25/25 — 전부 통과 |
| 접기·펼치기 UI (v2.1) | 14개 패널 × 접기/펼치기 · 요약 갱신 · 분석/재생/CLIP/BGM/라우팅 회귀 · 390×844·1440×900 콘솔 오류 0 · 가로 넘침 0 — **50/50** |
| v2.2 리디자인 회귀 | 같은 50/50 재통과(CSS·문구만 교체, JS·id·오디오·CLIP 무변경) + 라이브 11/11 (바이트 동일·콘솔 0·CLIP 203ms) |
| CLIP 필터 | `test_clip_filter.py` 9/9 (2026-12-02 재측정 — 오탐 제거 반영 · 서버 미응답 폴백 · 토글 OFF 시 요청 0건 · 실제 서버 응답 151ms) |
| 실사진 | 폰 밤하늘 사진에서 후보 8개 중 광해 덩어리 3개 제거, 천체 5개 유지 |
| 재현성 | `python3 web/build.py` 가 배포본 `web/index.html` 과 **바이트 단위로 동일**한 파일을 만든다 |

자세한 검증 기록: [`docs/VERIFICATION.md`](docs/VERIFICATION.md)

## 저장소 구조

```
.
├── web/                      # 앱 — 이 폴더를 정적 호스팅하면 끝
│   ├── index.html            #   빌드 산출물 v2.2 (단일 파일, 640KB)
│   ├── build.py              #   src/app.html → index.html (자리표시자 3종 치환)
│   ├── src/
│   │   ├── app.html          #   앱 전체 소스(마크업·CSS·엔진·검출·합성)
│   │   ├── playback_modes.js #   3가지 재생 모드 (app.html 에 인라인)
│   │   ├── design_v16.css    #   디자인 시스템 (app.html 에 인라인)
│   │   ├── design_v22.css    #   v2.2 관측소 다크 레이어 (마지막 style 블록, app.html 에 인라인)
│   │   └── bgm_preset.json   #   BGM 루프 프리셋
│   ├── vendor/lame.min.js    #   MP3 인코더 (LGPL)
│   └── sample/sample_space.png
├── clip-api/                 # v2.0 CLIP 추론 API (선택 — 없으면 자동 폴백)
│   ├── clip_api.py           #   stdlib http.server + onnxruntime
│   ├── clip_filter.js        #   브라우저 측 필터 모듈(후보 추리기·타임아웃·폴백)
│   ├── install.sh            #   모델 내려받기(sha256 검증) + systemd --user 등록
│   ├── text_embeds.json      #   클래스별 텍스트 임베딩 (v1·v2)
│   └── requirements.txt
├── experiments/              # 2026-11-20 AI 비전 모델 비교 실험
│   ├── VISION_EXPERIMENT.md  #   실험 요약(표·비용·사례)
│   ├── *.py                  #   데이터셋 구성·규칙 기준선·CLIP CPU/GPU·브라우저 WASM·SAM
│   ├── Astro_Vision_AI_Exp.ipynb
│   ├── results_*.json        #   원자료
│   └── crops/                #   라벨링한 후보 크롭 시트
└── docs/
    ├── ARCHITECTURE.md       # 설계 결정과 트레이드오프
    ├── VERIFICATION.md       # 회귀·실측 기록
    ├── presentation/별소리_천체소리화_발표_v3.pdf   # 발표자료 34장 (본문 20 + 부록 14)
    └── images/
```

## 로컬에서 실행

### 1) 앱만 (서버 없이)

```bash
git clone https://github.com/yjyjyjcho/Byeolsori.git
cd Byeolsori
open web/index.html          # Windows: start web/index.html
```

`index.html` 을 브라우저로 열면 됩니다. **샘플** 버튼을 누르면 예시 우주 이미지로 바로 시작합니다.
소스에서 다시 빌드하려면:

```bash
pip install pillow
python3 web/build.py         # → web/index.html (배포본과 동일한 바이트)
```

정적 호스팅(GitHub Pages·S3·Nginx)에 `web/` 를 그대로 올려도 됩니다.
실시간 관측 5계열(NOAA GOES-19 태양 / NASA Worldview 지구 / JWST·허블 / APOD / Pan-STARRS1)만 인터넷이 필요합니다.

### 2) CLIP API 까지 (선택)

```bash
cd clip-api
python3 -m pip install -r requirements.txt
bash install.sh              # 모델(89MB, sha256 검증) 내려받고 systemd --user 로 기동
curl http://127.0.0.1:8788/health
```

앱은 기본적으로 `https://clip.jdeepfish.com` 을 호출합니다. 로컬 서버를 쓰려면 브라우저 콘솔에서

```js
window.ByeolSoriCLIP.setEndpoint('http://127.0.0.1:8788')
```

를 한 번 실행하거나, `web/src/app.html` 의 `CLIP2.endpoint` 값을 바꿔 다시 빌드하세요.
(다른 출처에서 열었다면 서버가 CORS `*` 를 허용하므로 그대로 동작합니다.)

## 만든 것 · 쓰는 것

- **만든 것**: 화면·검출·구조화·합성·빌드·테스트 전체. 검출은 OpenCV식 규칙 기반 CV(모델 없음), 소리는 Web Audio 직접 합성.
- **가져다 쓴 것**: CLIP ViT-B/32 (Xenova ONNX int8, MIT), lamejs(LGPL), 디자인 참고(shadcn/ui·Tremor·daisyUI·Aladin Lite·GridSound·wavesurfer.js — 값과 패턴만).
- **비교한 선행 연구**: NASA Chandra「A Universe of Sound」, STScI Astronify(BSD-3), Audio Universe STRAUSS(Apache-2.0).
- 실시간 관측 이미지는 제공처(NASA·ESA·NOAA·StScI)의 표기를 따르며, 앱은 이미지를 저장·재배포하지 않고 표시만 합니다.

## 정직한 한계

- **End-to-End 모델이 아니다.** 검출은 규칙 기반 CV + CLIP 필터이고, 구조화·매핑은 손으로 설계한 규칙입니다. 새 천체 유형(예: 암흑성운, 행성상성운)은 규칙을 고쳐야 합니다.
- **CLIP 필터의 정밀도는 라벨 52개에서 나온 값**입니다. 임계값 0.7은 테스트셋에서 고른 값이라 실제 사진에서는 다를 수 있습니다.
- **소리의 미학은 검증되지 않았습니다.** "어떤 사진이 더 예쁘게 들리는가"는 사용자 청취 피드백으로만 다듬었고, 인지·접근성 실험(시각장애 사용자 대상)은 아직 하지 않았습니다.
- **실기기 확인**: 데스크톱·모바일 Chromium(390×844·834×1112·1440×900)에서 검증했고, iOS Safari 실기기와 Android Chrome 실기기는 일부만 확인했습니다.
- 앱은 단일 HTML(640KB)이라 첫 로드가 가볍지 않습니다. CDN·외부 폰트를 쓰지 않는 대신 생긴 트레이드오프입니다.

## 문서

- 설계 결정과 트레이드오프 — [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- 검증 기록 — [`docs/VERIFICATION.md`](docs/VERIFICATION.md)
- AI 비전 모델 비교 실험 — [`experiments/VISION_EXPERIMENT.md`](experiments/VISION_EXPERIMENT.md)
- 발표자료 (34장, PDF) — [`docs/presentation/별소리_천체소리화_발표_v3.pdf`](docs/presentation/%EB%B3%84%EC%86%8C%EB%A6%AC_%EC%B2%9C%EC%B2%B4%EC%86%8C%EB%A6%AC%ED%99%94_%EB%B0%9C%ED%91%9C_v3.pdf)

---

DGIST 컴퓨터비전 기말 프로젝트 (2026). 발표자: 조연제.
