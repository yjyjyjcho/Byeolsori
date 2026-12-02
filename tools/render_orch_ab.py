#!/usr/bin/env python3
"""오케스트라 A/B 비교 WAV — 수정 전(v2.4)·후(v2.4.1)를 같은 샘플 사진·같은 악보로 12초 렌더.

사용: python3 tools/render_orch_ab.py <before.html> <after.html> <out_dir>
    → orch_v24_before.wav, orch_v241_after.wav
"""
import base64, pathlib, sys, json
from playwright.sync_api import sync_playwright

BEFORE, AFTER, OUT = (pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(),
                      pathlib.Path(sys.argv[3]).resolve())
OUT.mkdir(parents=True, exist_ok=True)

RENDER = r"""
async () => {
  const B = window.__byeolsori, S = B.Synth, SR = 44100;
  B.setPalette && B.setPalette("orchestra");
  document.getElementById('btnSample').click();
  const t0 = Date.now();
  while (!(B.state.notes && B.state.notes.length) && Date.now() - t0 < 90000) await new Promise(r => setTimeout(r, 300));
  await new Promise(r => setTimeout(r, 800));
  const notes = B.state.notes.slice();
  const dur = B.state.dur + 2.5;
  S.ensure();
  const off = new OfflineAudioContext(2, Math.round(SR * dur), SR);
  const chain = S._masterChain(off, 0.50);
  const keep = { ctx: S.ctx, master: S.master, active: S.active, b: S._b };
  S.ctx = off; S.master = chain.master; S.active = []; S._b = null;
  for (const n of notes)
    S.voice(n.prog, 440 * Math.pow(2, (n.pitch - 69) / 12), 0.08 + n.t, Math.max(0.1, n.dur), n.vel, n.pan || 0, (n.det || 0) / 1200);
  const buf = await off.startRendering();
  S.ctx = keep.ctx; S.master = keep.master; S.active = keep.active; S._b = keep.b;

  /* 16-bit PCM WAV */
  const L = buf.getChannelData(0), R = buf.getChannelData(1), n = L.length;
  const ab = new ArrayBuffer(44 + n * 4), dv = new DataView(ab);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
  ws(0, "RIFF"); dv.setUint32(4, 36 + n * 4, true); ws(8, "WAVE"); ws(12, "fmt ");
  dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 2, true);
  dv.setUint32(24, SR, true); dv.setUint32(28, SR * 4, true); dv.setUint16(32, 4, true); dv.setUint16(34, 16, true);
  ws(36, "data"); dv.setUint32(40, n * 4, true);
  let o = 44, peak = 0;
  for (let i = 0; i < n; i++) {
    for (const ch of [L[i], R[i]]) {
      const v = Math.max(-1, Math.min(1, ch)); if (Math.abs(v) > peak) peak = Math.abs(v);
      dv.setInt16(o, v < 0 ? v * 0x8000 : v * 0x7fff, true); o += 2;
    }
  }
  const bytes = new Uint8Array(ab);
  let s = "";
  const CH = 0x8000;
  for (let i = 0; i < bytes.length; i += CH) s += String.fromCharCode.apply(null, bytes.subarray(i, i + CH));
  return { b64: btoa(s), secs: +(n / SR).toFixed(1), peak: +peak.toFixed(3), notes: notes.length,
           rms: +Math.sqrt(Array.from(L).reduce((a, x) => a + x * x, 0) / n).toFixed(4),
           progs: notes.reduce((m, x) => (m[x.prog] = (m[x.prog] || 0) + 1, m), {}) };
}
"""


def render(app: pathlib.Path, out: pathlib.Path):
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        page = b.new_page(viewport={"width": 1280, "height": 950})
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.add_init_script("window.__CLIP_DISABLE__=true")
        page.goto(app.as_uri())
        page.wait_for_function("() => !!window.__byeolsori", timeout=60000)
        res = page.evaluate(RENDER)
        b.close()
    out.write_bytes(base64.b64decode(res.pop("b64")))
    res["errors"] = errs
    res["file"] = str(out)
    res["bytes"] = out.stat().st_size
    return res


if __name__ == "__main__":
    r = {"before": render(BEFORE, OUT / "orch_v24_before.wav"),
         "after": render(AFTER, OUT / "orch_v241_after.wav")}
    (OUT / "orch_ab.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))
