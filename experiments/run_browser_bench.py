#!/usr/bin/env python3
"""브라우저(ONNX Runtime Web / WASM)에서 CLIP ViT-B/32 int8 추론 속도 실측.

정적 HTTP 서버를 잠깐 띄워 web/ort_test.html 을 Chromium(Playwright)으로 열고,
후보 영역 크롭 5장에 대해 세션 초기화·추론 시간을 잰다. 결과는 결과 벡터를 파이썬
(onnxruntime CPU) 임베딩과 코사인 비교해 경로가 같은 모델임을 확인한다.

출력: results_browser.json
사용: PLAYWRIGHT_BROWSERS_PATH=... python3 run_browser_bench.py
"""
import json, pathlib, subprocess, time, sys
import numpy as np
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
PORT = 8781


def main():
    names = [f"/crops/{p.name}" for p in sorted(HERE.glob("crops/*__c01.png"))[:5]]
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "--bind", "127.0.0.1"],
                           cwd=str(HERE), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(args=["--no-sandbox"])
            p = b.new_page()
            errs = []
            p.on("pageerror", lambda e: errs.append(str(e)))
            p.add_init_script("window.__images=" + json.dumps(names))
            p.goto(f"http://127.0.0.1:{PORT}/web/ort_test.html")
            p.wait_for_function("() => window.__result !== null", timeout=400000)
            r = p.evaluate("() => window.__result")
            r["console_errors"] = errs
            b.close()
    finally:
        srv.terminate()

    # 파이썬 경로 임베딩과 비교
    from PIL import Image
    from clip_onnx import Clip
    br = np.array(r["emb"], dtype=float)
    br /= np.linalg.norm(br)
    py = Clip().image_embeds([Image.open(HERE / names[-1].lstrip("/"))])[0]
    r["cosine_vs_python"] = round(float(py @ br), 4)
    r["model_mb"] = round((HERE / "models" / "vision_model_quantized.onnx").stat().st_size / 1e6, 1)
    r["ort_wasm_mb"] = round((HERE / "web" / "ort" / "ort-wasm-simd-threaded.wasm").stat().st_size / 1e6, 1)
    r["ort_js_mb"] = round((HERE / "web" / "ort" / "ort.min.js").stat().st_size / 1e6, 2)
    r["note"] = "Chromium(WASM, 1 thread, SIMD) — 이 컨테이너의 데스크톱 CPU 기준. 모바일은 더 느리다."
    (HERE / "results_browser.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"모델 {r['model_mb']}MB · fetch {r['fetch_ms']:.0f}ms · init {r['init_ms']:.0f}ms · "
          f"추론 평균 {r['avg_ms']:.0f}ms(중앙 {r['median_ms']:.0f}ms) · 파이썬 대비 코사인 {r['cosine_vs_python']}")


if __name__ == "__main__":
    main()
