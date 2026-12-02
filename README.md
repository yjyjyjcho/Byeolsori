# ByeolSori (별소리) 🌌🎵

> **Astronomical Image Sonification Web App powered by Vision AI & Web Audio**  
> 밤하늘 사진의 시각적 구조(별·성운·은하의 좌표, 밝기, 색온도)를 해석하여 12초 음악으로 합성하는 반응형 웹 애플리케이션입니다.

[![Live Demo](https://img.shields.io/badge/Demo-Live_Web_App-blue?style=flat&logo=safari)](https://jdeepfish.com/byeolsori/)
[![Vision AI](https://img.shields.io/badge/Model-CLIP_ViT--B%2F32_Zero--Shot-purple?style=flat)](clip-api/)
[![Web Audio](https://img.shields.io/badge/Audio-Web_Audio_API-orange?style=flat)](web/)
[![Documentation](https://img.shields.io/badge/Docs-Architecture_&_Slides-success?style=flat)](docs/)

---

## Overview

**별소리(ByeolSori)** 는 천체 관측 사진에 담긴 2차원 공간 정보를 시각 채널에서 청각 채널로 변환하는 Cross-Modal 소리화(Sonification) 파이프라인입니다. 

단순히 전체 이미지를 오디오로 변환하는 End-to-End 블랙박스 방식 대신, **컴퓨터 비전(CV) 검출 → 그래프 구조화 → 음향 매핑**의 3단계로 명확히 분리하여 사용자가 각 단계의 파라미터를 직접 탐색하고 제어할 수 있도록 설계되었습니다.

- **무설치 단일 실행**: 프론트엔드는 외장 라이브러리 설치나 로그인 없이 단일 `index.html` 파일로 브라우저에서 즉시 구동됩니다.
- **하이브리드 비전 파이프라인**: 브라우저 내 경량 CV(Multi-scale DoG)로 1차 고속 검출을 수행하고, CLIP ViT-B/32 Zero-Shot 분류기가 도심 광해 및 지상 불빛 오탐을 정밀 필터링합니다.
- **실시간 우주망원경 연동**: NASA APOD, 제임스웹(JWST), 허블(HST), NOAA GOES-19 등 실시간 천체 피드를 직접 불러와 소리화할 수 있습니다.

---

## Preview

| 데스크톱 관측 콘솔 | 모바일 반응형 UI |
|:---:|:---:|
| ![데스크톱 화면](docs/images/byeolsori-v24-desktop.jpg) | <img src="docs/images/byeolsori-v24-mobile.jpg" width="300" alt="모바일 화면"> |

| 오프라인 별자리 패턴 매칭 | 2×2 콜라주 패널별 분석 |
|:---:|:---:|
| ![오리온자리 오버레이](docs/images/byeolsori-v24-orion.jpg) | ![4분할 콜라주](docs/images/byeolsori-v24-collage.jpg) |

---

## System Architecture

```mermaid
flowchart LR
    A[천체 사진<br/>업로드 / 실시간 관측] --> B[전처리<br/>EXIF 회전 · 3차 곡면 광해 차감]
    B --> C[1차 검출 — 경량 CV<br/>다중 스케일 DoG · SNR 분석]
    C --> D{후보 패치 추출<br/>96×96 JPEG}
    D -->|선택적 추론| E[CLIP ViT-B/32 Zero-Shot<br/>광해·지상 불빛 오탐 판정]
    E -->|오탐 58% 제거| F[확정 천체 객체]
    D -.->|서버 미응답 시 자동 폴백| F
    F --> G[공간 구조화<br/>DBSCAN 성단군집 · MST 성좌경로]
    G --> H[음향 매핑 엔진<br/>X좌표→시간 / Y좌표→음고 / B-V색온도→악기]
    H --> I[Web Audio 합성기<br/>14종 오케스트라 가상 음원]
    I --> J[출력<br/>실시간 연주 / MP3·WAV 내보내기]
```

### 파이프라인 단계별 사양

| 단계 | 주요 기능 | 구현 기술 |
|---|---|---|
| **입력 및 전처리** | EXIF 회전 보정, 1024px 리사이즈, 3차 다항 곡면 피팅을 통한 지평선 광해 배경 차감 | HTML5 Canvas, 순수 JavaScript |
| **1차 객체 검출** | 다중 스케일 가우시안 차(DoG), 고리 대비 국소 SNR 계산, 성운·은하 형태학적 채점 | 규칙 기반 Computer Vision |
| **Zero-Shot AI 검증** | 96×96 크롭 패치 5-Class Zero-Shot 분류를 통한 지상 불빛·비네팅 오탐 제거 | CLIP ViT-B/32 (ONNX int8, 89MB) |
| **공간 구조화** | 주요 항성 간 연결성(MST, 최소 신장 트리) 구성 및 성단 영역 밀도 기반 클러스터링 | DBSCAN, Kruskal MST 알고리즘 |
| **음향 매핑** | 좌표(시간·피치), 플럭스(벨로시티), B-V 색지수(악기 음색), 성운 영역(화음 패드) 매핑 | C 펜타토닉 / 모달 스케일 맵 |
| **오디오 합성** | 14종 오케스트라 음색 합성(현악·목관·금관·발현·타악), 컨볼루션 리버브, 스테레오 패닝 | Web Audio API (무외부 엔진) |

---

## Key Features

### 1. 4가지 재생 모드 (Playback Modes)
* **🎼 클래식 (Classic Scan)**: 이미지를 설정된 방향(동·서·남·북·방사형)으로 스캔하며 천체의 X, Y 좌표를 시간과 음높이로 직관적으로 재생합니다.
* **✨ 성좌 경로 (Constellation MST)**: 밝은 주요 별들을 가중치 최소 신장 트리(Minimum Spanning Tree)로 연결하여 별자리를 따라 흐르는 단일 멜로디 라인을 생성합니다.
* **🌫️ 성운 하모니 (Nebula Harmony)**: 넓게 퍼진 가스 성운을 앰비언트 패드 드론으로 변환하고, 근접한 항성들을 DBSCAN 군집으로 묶어 풍성한 7th·9th 재즈/모던 화음을 연주합니다.
* **🎬 시네마틱 (Cinematic, 96초)**: 성당 파이프 오르간 랭크(32′~2′)와 우주 드론 패드가 24마디 한 곡을 쌓고, 그 위로 사진의 별이 12초마다 벨로 흐릅니다. 음원 파일 없이 Web Audio로만 합성하며, 폰 스피커에서 지직거리지 않도록 동시 발음·오실레이터 상한과 55Hz 하이패스를 둡니다.

### 2. 하이브리드 CLIP 오탐 제거 & 무중단 폴백
* 모바일 환경의 성능과 배터리를 고려하여 무거운 모델을 브라우저에 직접 탑재하는 대신 초경량 백엔드 API와 통신합니다.
* 네트워크 지연, 서버 오프라인, CORS 차단 상황 발생 시 **0.1초 내 순수 규칙 기반 검출로 자동 무중단 폴백(Graceful Degradation)** 되어 끊김 없는 재생을 보장합니다.

### 3. 오프라인 별자리 패턴 매칭 (Plate Solving)
* 폰으로 찍은 밤하늘 사진에서 검출한 별들로 **인터넷 없이** 별자리를 찾습니다. Vmag ≤ 4.5 별 919개와 IAU 88개 별자리 연결선 695개를 52KB 카탈로그로 앱에 내장했습니다.
* 삼각형 변 비율 해시(회전·스케일 불변)로 후보를 찾고 RANSAC으로 유사변환을 추정해 **중심 RA/Dec·화각·회전각**을 확정합니다. 성공하면 그 별자리의 공식 연결선·이름·주요 항성(베텔게우스·리겔 등)을 사진 위에 겹쳐 그리고, 실패하면 거짓 별자리를 그리지 않고 미매칭으로 표시합니다.
* 같은 카탈로그·같은 알고리즘의 파이썬 모듈(`clip-api/plate_solve.py`)을 두어 M8 같은 로컬 서버에서 배치 처리·교차 검증에 쓸 수 있습니다.

### 4. 2×2 콜라주('인생네컷') 패널별 분석
* 허블·제임스웹 최신 사진의 2×2 비교 콜라주는 가운데 십자 분할선과 패널마다 다른 배경 밝기 때문에 단일 배경 추정으로는 천체가 사라지고 분할선이 별로 오탐됩니다.
* 중앙 띠의 세로·가로 밝기 프로파일에서 균일한 틈을 찾아 콜라주를 감지하고, 틈을 뺀 네 사분면을 **각각 독립적으로 배경 추정·검출**한 뒤 원본 좌표로 합칩니다. `4분할 콜라주 감지됨` 뱃지와 `전체 4패널 / 1·2·3·4` 토글로 원하는 컷만 크게 볼 수 있습니다.

### 5. 반응형 천문 관측소 콘솔 UI
* 불필요한 장식과 시각적 노이즈를 배제하고 천문 데이터 관측에 집중할 수 있는 미니멀 다크 에디토리얼 테마를 적용했습니다.
* 모바일 뷰포트에서는 설정 섹션이 자동으로 접히며 한 손 조작에 최적화된 컴팩트 내비게이션을 제공합니다.

---

## Technical Evaluation

실제 천체 사진 13장 및 52개 후보 영역(육안 정답 라벨셋)을 대상으로 규칙 기반 검출과 딥러닝 비전 모델의 성능을 비교 평가했습니다.

| 모델 | 5-Class 분류 정확도 | 필터 AUC | 오탐 제거율 | 정답 유지율 | 추론 시간 (CPU) |
|---|:---:|:---:|:---:|:---:|:---:|
| 규칙 기반 경량 CV (v1.1) | 0.35 | – | 0/19 (0%) | **33/33 (100%)** | **< 10ms** |
| **CLIP ViT-B/32 (ONNX int8)** | **0.60** | **0.87** | **11/19 (58%)** | **33/33 (100%)** | **48ms** |
| CLIP ViT-L/14 (FP16, T4 GPU) | 0.69 | 0.89 | 9/19 (47%) | 32/33 (97%) | 120ms |

* CLIP ViT-B/32 모델을 Zero-Shot 필터로 결합했을 때, 정답 천체의 누락 없이 **오탐을 58% 제거하며 최종 Precision이 0.63에서 0.81로 향상**되었습니다.
* 세부 실험 데이터 및 비용 분석은 [`experiments/VISION_EXPERIMENT.md`](experiments/VISION_EXPERIMENT.md)를 참고하세요.

---

## Quick Start

### 1. 웹 애플리케이션 실행 (로컬 구동)

별도의 백엔드 없이 정적 파일만으로 전체 기능을 로컬에서 즉시 실행할 수 있습니다.

```bash
git clone https://github.com/yjyjyjcho/Byeolsori.git
cd Byeolsori

# 브라우저에서 실행
open web/index.html    # macOS
start web/index.html   # Windows
```

> 온라인 라이브 데모는 [https://jdeepfish.com/byeolsori/](https://jdeepfish.com/byeolsori/) 에서 바로 확인하실 수 있습니다.

### 2. CLIP 비전 필터 서버 실행 (선택 사항)

도심 광해 필터링 기능을 로컬 서버에서 직접 구동할 경우:

```bash
cd clip-api
pip install -r requirements.txt
python3 clip_api.py --port 8788
```

서버 구동 후 브라우저 콘솔에서 로컬 엔드포인트를 지정하거나 배포 기본 엔드포인트(`https://clip.jdeepfish.com`)를 그대로 이용할 수 있습니다.

```javascript
window.ByeolSoriCLIP.setEndpoint('http://127.0.0.1:8788');
```

---

## Project Structure

```
Byeolsori/
├── web/                       # 프론트엔드 정적 웹 애플리케이션
│   ├── index.html             # 배포용 단일 실행 번들 (HTML/CSS/JS 통합)
│   ├── build.py               # 소스 모듈 병합 및 바이트 검증 빌드 스크립트
│   └── src/                   # 컴포넌트별 소스 파일
│       ├── app.html           # 메인 애플리케이션 템플릿
│       ├── playback_modes.js  # 3가지 소리화 재생 알고리즘
│       ├── design_v22.css     # 관측소 다크 디자인 시스템
│       └── bgm_preset.json    # BGM 스튜디오 기본 프리셋
├── clip-api/                  # 경량 CLIP 추론 백엔드
│   ├── clip_api.py            # ONNX Runtime 기반 경량 HTTP 서버
│   ├── clip_filter.js         # 클라이언트 통신 및 자동 폴백 모듈
│   └── text_embeds.json       # 5-Class 사전 임베딩 벡터
├── tools/                     # 재현용 스크립트
│   └── build_star_catalog.py  # 내장 별 카탈로그 생성(HYG + Stellarium IAU 88)
├── experiments/               # 비전 모델 벤치마크 및 실험 기록
│   ├── VISION_EXPERIMENT.md   # 정량 평가 보고서 및 비교 표
│   └── Astro_Vision_AI_Exp.ipynb
└── docs/                      # 아키텍처 문서 및 발표 자료
    ├── ARCHITECTURE.md        # 시스템 설계 결정 및 기술 트레이드오프
    ├── PLATE_SOLVING.md       # 오프라인 별자리 매칭·4분할 콜라주 설계와 검증
    ├── VERIFICATION.md        # 테스트 스위트 및 재현성 검증 보고서
    └── presentation/          # 기말 프로젝트 최종 발표자료 (v3 PDF)
```

---

## Documentation

* [시스템 아키텍처 및 설계 결정 (Architecture Decisions)](docs/ARCHITECTURE.md)
* [오프라인 별자리 매칭 · 4분할 콜라주 (Plate Solving)](docs/PLATE_SOLVING.md)
* [비전 AI 모델 비교 실험 리포트 (Vision Experiment)](experiments/VISION_EXPERIMENT.md)
* [프로젝트 발표 자료 (Slide Deck PDF)](docs/presentation/)

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

내장 별자리 카탈로그(`catalog`)는 [HYG Database v4.1](https://github.com/astronexus/HYG-Database)(CC BY-SA 4.0)과
[Stellarium](https://github.com/Stellarium/stellarium) `skycultures/modern`(GPL-2.0+)에서 생성했으며,
해당 데이터 부분은 원 라이선스를 따릅니다. 재생성: `python3 tools/build_star_catalog.py`.
