# clip-api — 별소리 CLIP 정밀 필터 서버

천체 검출 후보를 **CLIP ViT-B/32 zero-shot** 으로 다시 판정해, 광해·건물 불빛처럼 "천체가 아닌 밝은 덩어리"를 걷어내는 작은 HTTP API 입니다.
표준 라이브러리 `http.server` + `onnxruntime` + `numpy` + `Pillow` 만 씁니다. FastAPI·uvicorn 없음.

```
clip_api.py       서버 (GET /health, POST /filter, CORS *, 요청당 24크롭·8MB)
clip_filter.js    브라우저 측 모듈 (후보 추리기 → 크롭 → 요청 → 폴백·토글·2분 백오프)
install.sh        설치 (모델 89MB 내려받기 + sha256 검증 + systemd --user 등록)
text_embeds.json  클래스별 텍스트 임베딩 (v1·v2, 각 5클래스 × 512차원)
```

## 설치·기동

```bash
python3 -m pip install -r requirements.txt
python3 clip_api.py --self-test          # 모델 없이 라우팅·CORS 만 확인
bash install.sh                          # 모델 내려받고 서비스 등록 (권장)
# 또는 직접:
python3 clip_api.py --port 8788 --model-dir ~/byeolsori-clip
```

`--model-dir` 에는 다음 두 가지가 있어야 합니다.

```
<model-dir>/models/vision_model_quantized.onnx   CLIP ViT-B/32 vision tower, ONNX int8, 89MB
<model-dir>/text_embeds.json                     이 폴더의 파일
```

모델은 `install.sh` 가 HuggingFace(`Xenova/clip-vit-base-patch32`)에서 받아 **sha256 을 대조**합니다.
모델이 없거나 로드에 실패하면 `/health` 가 503 을 돌려주고, 앱은 자동 폴백합니다.

## API

### `GET /health`

```json
{"ok": true, "service": "byeolsori-clip", "version": "2.0.0",
 "model": "CLIP ViT-B/32 ONNX int8",
 "classes": ["Nebula", "Spiral Galaxy", "Elliptical Galaxy", "Star Cluster", "Night Sky & Horizon"],
 "text_embeds": "v2", "uptime_s": 123.4, "requests": 12,
 "warmup_ms": 83.1, "last_ms": 96.5, "avg_ms": 101.3, "threads": 3, "device": "cpu"}
```

### `POST /filter`

```json
{"crops": [{"id": "obj-7", "kind": "nebula", "image": "data:image/jpeg;base64,..."}],
 "threshold": 0.7, "text_version": "v2"}
```

- `kind`: `nebula` · `galaxy` · `star` · `unknown`
- `image`: `data:` URL 또는 순수 base64. 크롭 1개 디코드 후 **400KB** 이하, 요청 전체 **8MB** 이하, 최대 **24개**.
- `threshold` 생략 시 `CLIP_DROP_P`(기본 0.5, 배포 설정 0.7) — `밤하늘·광해` 확률이 이 값을 넘으면 제거.

응답 (크롭별 판정)

```json
{"ok": true, "model": "CLIP ViT-B/32 ONNX int8", "ms": 210.4, "count": 8, "kept": 5, "removed": 3,
 "threshold": 0.7,
 "results": [{"id": "obj-7", "kind": "nebula", "label": "nebula", "label_ko": "성운",
              "cls": "Nebula", "p": 0.62, "p_artifact": 0.11, "keep": true,
              "reason": "성운 판정(0.62)", "probs": {"Nebula": 0.62, "...": 0.0}}]}
```

오류는 `{"ok": false, "error": "...", "code": "E_..."}`. 한 크롭만 실패하면 그 크롭에 `error` 를 담고 나머지는 정상 처리합니다.
`E_CROPS`·`E_PARAM`·`E_LENGTH`·`E_SIZE`·`E_BUSY`·`E_MODEL`·`E_INFER` 등.

## 동작 규칙

- ONNX 세션 1개를 락으로 공유, `intra_op_num_threads=3`. 동시 실행 1 + 대기 4(세마포어), 가득 차면 503.
- 요청 사이즈 제한은 헤더 검사 → 본문 길이 → 크롭 수 → 픽셀 수 순서로 먼저 걸러냅니다.
- 요청 본문·쿼리를 **로그에 남기지 않습니다**(상태·크롭 수·소요시간만).
- CORS `*` — 정적 페이지 어디에서든 호출할 수 있게 한 대신, 인증은 없습니다. 공개 배포 시 리버스 프록시에서 호스트·레이트 제한을 거는 것을 권합니다.

## 앱과 연결

앱 기본 엔드포인트는 `https://clip.jdeepfish.com`(라이브 데모용)입니다. 로컬 서버로 바꾸려면:

```js
window.ByeolSoriCLIP.setEndpoint('http://127.0.0.1:8788')
```

`setEndpoint` 는 `http`/`https` 만 받고, 자격증명·쿼리·해시가 붙은 주소는 거부합니다.

## 실측

| 항목 | 값 |
|---|---|
| 모델 | CLIP ViT-B/32, ONNX int8, 89MB |
| 세션 로드(웜업) | 83~110ms |
| 추론 | 48ms/크롭 (CPU 3스레드, 224×224) |
| 앱 체감(8크롭 1요청) | 약 1.1~1.4초 (크롭 인코딩·전송 포함, 루프백) |
| 효과 | 오탐 58% 제거, 정밀도 0.63 → 0.81 (라벨 52개, `../experiments/`) |
