#!/usr/bin/env python3
"""v1.1 규칙 기반 검출기(동결본 webapp/bench/baseline_v1.html)를 13종 테스트 이미지에 실행해
검출 JSON(별·성운·은하 오브젝트)을 모은다. Chromium(Playwright)이 필요하다.

결과: vision_model_exp/baseline_out/results.json, canvas PNG
사용: python3 run_baseline_rule.py
"""
import base64, json, pathlib, time
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
APP = HERE / "v11_snapshot.html"
TEST = HERE.parent / "webapp" / "test_astro"
EXTRA = HERE / "images_extra"
OUT = HERE / "baseline_out"
OUT.mkdir(exist_ok=True)

GET_STATE = """() => {
  const s = window.__byeolsori.state;
  const cv = document.querySelector('#view');
  return {w:s.w, h:s.h, nStars:s.nStars, nNeb:s.nNeb, ms:+(document.querySelector('#msTxt').textContent)||null,
          objects:s.objects.map(o=>({kind:o.kind, label:o.label, x:+o.x.toFixed(1), y:+o.y.toFixed(1),
              area:o.area, bbox:o.bbox, brightness:+(o.brightness||0).toFixed(1), ratio:o.ratio?+o.ratio.toFixed(2):null,
              fill:o.fill?+o.fill.toFixed(3):null, ellFill:o.ellFill!=null?+o.ellFill.toFixed(3):null}))};
}"""


def images():
    out = sorted(TEST.glob("*.jpg")) + sorted(TEST.glob("*.png"))
    out = [p for p in out if not p.name.startswith("_gt")]
    out += sorted(EXTRA.glob("*.jpg"))
    return out


def main():
    res = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--no-sandbox", "--allow-file-access-from-files"])
        page = b.new_context(viewport={"width": 1440, "height": 940}).new_page()
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.goto(APP.as_uri())
        page.wait_for_timeout(500)
        for p in images():
            name = p.stem
            t0 = time.time()
            page.set_input_files("#file", str(p))
            try:
                page.wait_for_function(
                    "() => { const s=window.__byeolsori.state; return s.objects.length>0 && s.w===1024; }",
                    timeout=180000)
            except Exception as e:
                res[name] = {"error": str(e)}
                print(name, "TIMEOUT")
                continue
            page.wait_for_timeout(600)
            st = page.evaluate(GET_STATE)
            st["wall_sec"] = round(time.time() - t0, 2)
            res[name] = st
            data = page.evaluate("() => document.querySelector('#view').toDataURL('image/png')")
            (OUT / f"{name}.png").write_bytes(base64.b64decode(data.split(",", 1)[1]))
            print(f"{name}: stars={st['nStars']} neb={st['nNeb']} ms={st['ms']}")
        b.close()
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("errors:", errs)


if __name__ == "__main__":
    main()
