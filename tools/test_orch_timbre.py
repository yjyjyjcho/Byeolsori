#!/usr/bin/env python3
"""오케스트라 음색(프로그램 200~213) 음향 측정 — Playwright OfflineAudioContext.

각 악기를 같은 음형(C4·E4·G4, vel 90)으로 오프라인 렌더해
  · 피크·클리핑·RMS
  · 스펙트럼 중심(밝기, Hz)
  · 3.5kHz 초과 에너지 비율
  · 5~8차 고차 배음 대역(2.5~7kHz) 비율
을 잰다. v2.4(수정 전)와 v2.4.1(수정 후)를 같은 조건으로 비교하는 것이 목적.

사용:
  python3 tools/test_orch_timbre.py <앱 HTML> <출력 JSON>
"""
import json, pathlib, sys
from playwright.sync_api import sync_playwright

APP = pathlib.Path(sys.argv[1]).resolve()
OUT = pathlib.Path(sys.argv[2]).resolve()

MEASURE = r"""
async () => {
  const B = window.__byeolsori, S = B.Synth;
  const SR = 22050;
  S.ensure();
  const PROGS = [200,201,202,203,204,205,206,207,208,209,210,211,212,213];

  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const ur = re[i+k], ui = im[i+k];
          const vr = re[i+k+len/2]*cr - im[i+k+len/2]*ci;
          const vi = re[i+k+len/2]*ci + im[i+k+len/2]*cr;
          re[i+k] = ur + vr; im[i+k] = ui + vi;
          re[i+k+len/2] = ur - vr; im[i+k+len/2] = ui - vi;
          const ncr = cr*wr - ci*wi; ci = cr*wi + ci*wr; cr = ncr;
        }
      }
    }
  }

  function spectrum(L, R) {
    const N = 4096, hop = 2048, win = new Float64Array(N);
    for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1));
    const mag = new Float64Array(N / 2);
    let frames = 0;
    for (let s = 0; s + N <= L.length; s += hop) {
      const re = new Float64Array(N), im = new Float64Array(N);
      for (let i = 0; i < N; i++) re[i] = (L[s+i] + R[s+i]) * 0.5 * win[i];
      fft(re, im);
      for (let k = 0; k < N / 2; k++) mag[k] += Math.hypot(re[k], im[k]);
      frames++;
    }
    if (frames) for (let k = 0; k < mag.length; k++) mag[k] /= frames;
    return mag;
  }

  function bandStats(mag, sr, N) {
    const df = sr / N;
    let num = 0, den = 0, total = 0, hf = 0, hi = 0;
    for (let k = 1; k < mag.length; k++) {
      const f = k * df, p = mag[k] * mag[k];
      if (f > 10000) break;
      total += p; num += f * p; den += p;
      if (f > 3500) hf += p;
      if (f >= 2500 && f <= 7000) hi += p;
    }
    return { centroid: den ? num / den : 0, hfRatio: total ? hf / total : 0, hiRatio: total ? hi / total : 0 };
  }

  async function renderProg(prog, freqList, dur, step, vel) {
    const total = step * (freqList.length - 1) + dur + 2.2;
    const off = new OfflineAudioContext(2, Math.round(SR * total), SR);
    const chain = S._masterChain(off, 0.50);
    const keep = { ctx: S.ctx, master: S.master, active: S.active, b: S._b };
    S.ctx = off; S.master = chain.master; S.active = []; S._b = null;
    try {
      freqList.forEach((f, i) => S.voice(prog, f, 0.1 + i * step, dur, vel, 0, 0));
      const buf = await off.startRendering();
      const L = buf.getChannelData(0), R = buf.getChannelData(1);
      let peak = 0, clip = 0, sum = 0;
      for (let i = 0; i < L.length; i++) {
        const a = Math.abs(L[i]), b = Math.abs(R[i]), m = Math.max(a, b);
        if (m > peak) peak = m;
        if (a >= 0.999 || b >= 0.999) clip++;
        sum += L[i]*L[i] + R[i]*R[i];
      }
      const P = B.PRESET(prog);
      const mag = spectrum(L, R);
      const st = bandStats(mag, SR, 4096);
      return { peak:+peak.toFixed(4), clipped:clip, rms:+Math.sqrt(sum/(2*L.length)).toFixed(4),
               centroid:+st.centroid.toFixed(0), hf35:+st.hfRatio.toFixed(4), hi25_7:+st.hiRatio.toFixed(4),
               lp:P.lp, lpEff:+(P.lp*0.88).toFixed(0), q:P.q, level:P.level,
               partials:P.partials.length, partialGains:P.partials.map(p=>[p.ratio,p.gain]) };
    } finally { S.ctx = keep.ctx; S.master = keep.master; S.active = keep.active; S._b = keep.b; }
  }

  /* 분석기 자체 검증 — 4kHz 사인은 hf35≈1·중심≈4000, 500Hz 사인은 hf35≈0·중심≈500 이어야 한다 */
  async function tone(freq, sec) {
    const off = new OfflineAudioContext(2, Math.round(SR * sec), SR);
    const o = off.createOscillator(), g = off.createGain();
    o.frequency.value = freq; g.gain.value = 0.4; o.connect(g); g.connect(off.destination); o.start(0);
    const buf = await off.startRendering();
    const st = bandStats(spectrum(buf.getChannelData(0), buf.getChannelData(1)), SR, 4096);
    return { centroid: +st.centroid.toFixed(0), hf35: +st.hfRatio.toFixed(3) };
  }
  const selftest = { t4k: await tone(4000, 2), t500: await tone(500, 2) };

  const C4 = 261.63, E4 = 329.63, G4 = 392.00;
  const A5 = 880.00, C6 = 1046.50;
  const out = { perInstrument: {}, mix: null, selftest, rmsConst: B.ORCH_RMS };
  for (const p of PROGS) {
    const mid = await renderProg(p, [C4, E4, G4], 1.4, 0.55, 90);
    const high = await renderProg(p, [A5, C6], 1.2, 0.5, 90);
    out.perInstrument[p] = Object.assign(mid, {
      highCentroid: high.centroid, highHf35: high.hf35, highHi25_7: high.hi25_7, highPeak: high.peak });
  }

  /* 실제 앱이 만든 오케스트라 악보 그대로(샘플 사진) — 사용자가 듣는 것과 같은 조건 */
  try {
    B.setPalette && B.setPalette("orchestra");
    document.querySelector('#btnSample') && document.getElementById('btnSample').click();
    const t0 = Date.now();
    while (!(B.state.notes && B.state.notes.length) && Date.now() - t0 < 90000) await new Promise(r => setTimeout(r, 300));
    await new Promise(r => setTimeout(r, 800));
    const notes = B.state.notes.slice();
    const progs = {};
    for (const n of notes) progs[n.prog] = (progs[n.prog] || 0) + 1;
    const dur = Math.min(14, B.state.dur + 2);
    const off = new OfflineAudioContext(2, Math.round(SR * dur), SR);
    const chain = S._masterChain(off, 0.50);
    const keep = { ctx: S.ctx, master: S.master, active: S.active, b: S._b };
    S.ctx = off; S.master = chain.master; S.active = []; S._b = null;
    let scheduled = 0;
    for (const n of notes) {
      if (n.t > dur - 1) continue;
      S.voice(n.prog, 440 * Math.pow(2, (n.pitch - 69) / 12), 0.05 + n.t, Math.max(0.1, n.dur), n.vel, n.pan || 0, (n.det || 0) / 1200);
      scheduled++;
    }
    const buf = await off.startRendering();
    S.ctx = keep.ctx; S.master = keep.master; S.active = keep.active; S._b = keep.b;
    const L = buf.getChannelData(0), R = buf.getChannelData(1);
    let peak = 0, clip = 0, sum = 0;
    for (let i = 0; i < L.length; i++) {
      const a = Math.abs(L[i]), b = Math.abs(R[i]), m = Math.max(a, b);
      if (m > peak) peak = m;
      if (a >= 0.999 || b >= 0.999) clip++;
      sum += L[i]*L[i] + R[i]*R[i];
    }
    const st = bandStats(spectrum(L, R), SR, 4096);
    out.mix = { notes: notes.length, scheduled, progs, peak:+peak.toFixed(4), clipped:clip,
                rms:+Math.sqrt(sum/(2*L.length)).toFixed(4),
                centroid:+st.centroid.toFixed(0), hf35:+st.hfRatio.toFixed(4), hi25_7:+st.hiRatio.toFixed(4) };
  } catch (e) { out.mix = { error: String(e) }; }
  return out;
}
"""


def main():
    res = {"app": str(APP), "errors": []}
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        page = b.new_page(viewport={"width": 1280, "height": 950})
        page.on("console", lambda m: res["errors"].append(f"{m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda e: res["errors"].append(f"pageerror: {e}"))
        page.add_init_script("window.__CLIP_DISABLE__=true")
        page.goto(APP.as_uri())
        page.wait_for_function("() => !!window.__byeolsori", timeout=60000)
        res.update(page.evaluate(MEASURE))
        b.close()

    rows = res.get("perInstrument", {})
    summary = {}
    if rows:
        summary = {
            "peakMax": max(v["peak"] for v in rows.values()),
            "clippedTotal": sum(v["clipped"] for v in rows.values()),
            "centroidAvg": round(sum(v["centroid"] for v in rows.values()) / len(rows)),
            "hf35Avg": round(sum(v["hf35"] for v in rows.values()) / len(rows), 4),
            "hi25_7Avg": round(sum(v["hi25_7"] for v in rows.values()) / len(rows), 4),
            "highCentroidAvg": round(sum(v["highCentroid"] for v in rows.values()) / len(rows)),
            "highHf35Avg": round(sum(v["highHf35"] for v in rows.values()) / len(rows), 4),
            "highHi25_7Avg": round(sum(v["highHi25_7"] for v in rows.values()) / len(rows), 4),
            "highPeakMax": max(v["highPeak"] for v in rows.values()),
        }
    res["summary"] = summary
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("rmsConst", "selftest", "summary", "mix")}, ensure_ascii=False, indent=1))
    for p, v in rows.items():
        print(p, "lp", v["lp"], "eff", v["lpEff"], "peak", v["peak"], "clip", v["clipped"],
              "cent", v["centroid"], ">3.5k", v["hf35"], "2.5-7k", v["hi25_7"],
              "| highCent", v["highCentroid"], "high>3.5k", v["highHf35"], "high2.5-7k", v["highHi25_7"])


if __name__ == "__main__":
    main()
