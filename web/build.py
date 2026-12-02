#!/usr/bin/env python3
"""별소리 단일 HTML 빌드 — src/app.html 의 자리표시자를 채워 index.html 을 만든다.

    python3 web/build.py            # → web/index.html

자리표시자
  __SAMPLE_DATA__  샘플 우주 이미지(JPEG data URL)  ← sample/sample_space.png
  __LAME_JS__      MP3 인코더 lamejs               ← vendor/lame.min.js
  __BGM_PRESET__   BGM 루프 프리셋(JSON)            ← src/bgm_preset.json
"""
import base64
import io
import pathlib

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent
SAMPLE = ROOT / "sample" / "sample_space.png"


def sample_data_url(path: pathlib.Path, max_side: int = 1024, quality: int = 86) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True, progressive=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build(src: pathlib.Path = ROOT / "src" / "app.html",
          out: pathlib.Path = ROOT / "index.html") -> pathlib.Path:
    html = src.read_text(encoding="utf-8")
    for need in ("__SAMPLE_DATA__", "__LAME_JS__", "__BGM_PRESET__"):
        assert need in html, f"placeholder missing: {need}"
    html = html.replace("__LAME_JS__", (ROOT / "vendor" / "lame.min.js").read_text(encoding="utf-8"))
    preset = ROOT / "src" / "bgm_preset.json"
    html = html.replace("__BGM_PRESET__", preset.read_text(encoding="utf-8").strip() if preset.exists() else "{}")
    html = html.replace("__SAMPLE_DATA__", sample_data_url(SAMPLE))
    out.write_text(html, encoding="utf-8")
    print(f"{out}  {out.stat().st_size/1024:.1f} KB")
    return out


if __name__ == "__main__":
    build()
