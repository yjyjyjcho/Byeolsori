#!/bin/bash
# 별소리 v2.0 — CLIP 추론 API 설치/기동 (한 번만 실행하면 됩니다)
#
#   bash ~/byeolsori-clip/install.sh
#
# 하는 일
#   1) 파이썬 환경 준비 (venv 우선, 안 되면 사용자 라이브러리 폴더) + onnxruntime·numpy·Pillow
#   2) CLIP ViT-B/32 ONNX int8 모델(89MB)을 HuggingFace에서 받아 sha256 검증
#   3) systemd --user 서비스 byeolsori-clip 등록·기동 (재부팅 뒤에도 자동)
#   4) http://127.0.0.1:8788/health 자체 점검
# 실패해도 기존 파일을 지우지 않고, 원인만 로그에 남깁니다. 다시 돌려도 안전합니다.
set -uo pipefail

APP="$HOME/byeolsori-clip"
LOG="$APP/install.log"
PORT="${CLIP_PORT:-8788}"
MODEL_URL="https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx"
MODEL_SHA="583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
UNIT_DIR="$HOME/.config/systemd/user"

mkdir -p "$APP/models" "$UNIT_DIR" 2>/dev/null
exec > >(tee -a "$LOG") 2>&1
echo "===== $(date -Is) 시작 ====="
fail() { echo "[실패] $*"; echo "===== $(date -Is) 중단 ====="; exit 1; }
WORKERS="$(nproc 2>/dev/null || echo 4)"

# ── 1. 파이썬 환경 ───────────────────────────────────────────────────────────
# (a) 이미 만든 venv·libs 가 정상이면 재사용, (b) 없으면 venv 생성, (c) venv 가 안 되면 --target 설치
PY=""
EXTRA_ENV=""
if [ -x "$APP/.venv/bin/python" ] && "$APP/.venv/bin/python" -c 'import onnxruntime,numpy,PIL' >/dev/null 2>&1; then
  PY="$APP/.venv/bin/python"; echo "[1/4] 기존 venv 재사용"
elif [ -d "$APP/libs" ] && PYTHONPATH="$APP/libs" python3 -c 'import onnxruntime,numpy,PIL' >/dev/null 2>&1; then
  PY="$(command -v python3)"; EXTRA_ENV="$APP/libs"; echo "[1/4] 기존 사용자 라이브러리 재사용"
else
  for cand in /usr/bin/python3.13 /usr/bin/python3.12 /usr/bin/python3.11 /usr/local/bin/python3 /usr/bin/python3.14 /usr/bin/python3 "$(command -v python3)"; do
    [ -x "$cand" ] || continue
    echo "[1/4] $cand 시도 ($($cand -V 2>&1))"
    # (b) venv
    rm -rf "$APP/.venv"
    if "$cand" -m venv "$APP/.venv" >/dev/null 2>&1; then
      "$APP/.venv/bin/python" -m pip install --quiet --upgrade pip >/dev/null 2>&1
      if "$APP/.venv/bin/python" -m pip install --quiet onnxruntime numpy pillow >/dev/null 2>&1 \
         && "$APP/.venv/bin/python" -c 'import onnxruntime,numpy,PIL' >/dev/null 2>&1; then
        PY="$APP/.venv/bin/python"; break
      fi
      echo "  venv 설치 실패(pip/휠 없음) — 다음 방법"
      rm -rf "$APP/.venv"
    else
      echo "  venv 모듈 없음 — 다음 방법"
    fi
    # (c) 시스템 파이썬 + --target 설치 (시스템 패키지는 건드리지 않는다)
    if "$cand" -m pip --version >/dev/null 2>&1; then
      rm -rf "$APP/libs"; mkdir -p "$APP/libs"
      if "$cand" -m pip install --quiet --target "$APP/libs" onnxruntime numpy pillow >/dev/null 2>&1 \
         || "$cand" -m pip install --quiet --break-system-packages --target "$APP/libs" onnxruntime numpy pillow >/dev/null 2>&1; then
        if PYTHONPATH="$APP/libs" "$cand" -c 'import onnxruntime,numpy,PIL' >/dev/null 2>&1; then
          PY="$cand"; EXTRA_ENV="$APP/libs"; break
        fi
      fi
      echo "  --target 설치 실패 — 다음 인터프리터"
    fi
  done
  [ -n "$PY" ] || fail "onnxruntime을 설치할 수 있는 파이썬을 찾지 못했습니다. (로그: $LOG)"
fi
if [ -n "$EXTRA_ENV" ]; then
  echo "  → $PY ($($PY -V 2>&1)) · 라이브러리 $EXTRA_ENV"
else
  echo "  → $PY ($($PY -V 2>&1), onnxruntime $(PYTHONPATH='' "$PY" -c 'import onnxruntime;print(onnxruntime.__version__)' 2>/dev/null))"
fi

# ── 2. 모델 ──────────────────────────────────────────────────────────────────
MODEL="$APP/models/vision_model_quantized.onnx"
if [ -f "$MODEL" ] && [ "$(sha256sum "$MODEL" | cut -d' ' -f1)" = "$MODEL_SHA" ]; then
  echo "[2/4] 모델 있음 · sha256 일치"
else
  echo "[2/4] 모델 내려받기 (89MB) …"
  curl -fL --retry 2 --connect-timeout 20 --progress-bar -o "$MODEL.part" "$MODEL_URL" || fail "모델 다운로드 실패(네트워크)"
  [ "$(sha256sum "$MODEL.part" | cut -d' ' -f1)" = "$MODEL_SHA" ] || { rm -f "$MODEL.part"; fail "모델 sha256 불일치"; }
  mv "$MODEL.part" "$MODEL"; echo "  → sha256 확인"
fi
[ -f "$APP/text_embeds.json" ] || fail "text_embeds.json 이 없습니다(패키지 누락)"
[ -f "$APP/clip_api.py" ] || fail "clip_api.py 가 없습니다(패키지 누락)"

# ── 3. systemd --user 서비스 ─────────────────────────────────────────────────
{
  echo "[Unit]"
  echo "Description=ByeolSori CLIP API (CLIP ViT-B/32 ONNX int8)"
  echo "After=network-online.target"
  echo
  echo "[Service]"
  echo "Type=simple"
  echo "WorkingDirectory=%h/byeolsori-clip"
  echo "ExecStart=$PY %h/byeolsori-clip/clip_api.py --port $PORT --model-dir %h/byeolsori-clip"
  echo "Environment=PYTHONUNBUFFERED=1"
  echo "Environment=CLIP_DROP_P=0.7"
  [ -n "$EXTRA_ENV" ] && echo "Environment=PYTHONPATH=$EXTRA_ENV"
  echo "Restart=always"
  echo "RestartSec=3"
  echo
  echo "[Install]"
  echo "WantedBy=default.target"
} > "$UNIT_DIR/byeolsori-clip.service"

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
if systemctl --user daemon-reload >/dev/null 2>&1 && systemctl --user enable --now byeolsori-clip.service >/dev/null 2>&1; then
  echo "[3/4] systemd --user 서비스 등록·기동 (byeolsori-clip.service)"
else
  echo "[3/4] systemd --user 로 못 띄웠습니다 — 백그라운드로 기동합니다(재부팅 후에는 다시 실행 필요)"
  pkill -f "clip_api.py --port $PORT" 2>/dev/null
  CLIP_DROP_P=0.7 PYTHONPATH="$EXTRA_ENV" nohup "$PY" "$APP/clip_api.py" --port "$PORT" --model-dir "$APP" >> "$APP/server.log" 2>&1 &
fi

# ── 4. 자체 점검 ─────────────────────────────────────────────────────────────
echo "[4/4] 점검 중 … (모델 로드에 몇 초 걸립니다)"
for i in $(seq 1 30); do
  sleep 2
  if BODY="$(curl -fsS --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null)"; then
    echo "  ← $BODY"
    echo
    echo "[완료] CLIP API 준비됨 → http://127.0.0.1:$PORT/health"
    echo "       별소리 웹앱에서 사진을 넣으면 '🤖 AI 정밀 필터'가 켜집니다."
    echo "===== $(date -Is) 성공 ====="
    exit 0
  fi
done
echo "  서비스 상태: $(systemctl --user is-active byeolsori-clip.service 2>/dev/null)"
tail -n 20 "$APP/server.log" 2>/dev/null
systemctl --user status byeolsori-clip.service --no-pager -n 10 2>/dev/null
fail "health 응답 없음 — 로그: $LOG"
