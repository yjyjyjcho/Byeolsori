/* ============================================================================
   v1.9 재생 방식 3모드 — 클래식(좌→우) · 성좌 경로(MST) · 성운 하모니(패드+화음)
   ─ 설계: Astra(ChatGPT 제이) 「ByeolSori v1.8 — MST / Harmony Note Builders」를
     본편 엔진(Synth.playNotes · PRESET 0~105/200~213 · C 펜타노닉 공통 조성)에 맞춰 적응.
   ─ 클래식 모드는 기존 toNotes() 를 그대로 호출한다(동작 100% 보존).
   ─ 성운 하모니의 화음은 C 근음(Cmaj7·Cmaj9·C9·Cm9)만 써서 BGM 루프 스튜디오의
     'C 펜타토닉 → 옥타브만 이동' 전제와 충돌하지 않게 했다.
   ========================================================================== */
const PLAYBACK={
  mode:"classic",
  modes:{
    classic:{ko:"클래식", emoji:"🎼", sub:"좌 → 우", hint:"기존 방식"},
    mst:{ko:"성좌 경로", emoji:"✨", sub:"MST", hint:"성좌선"},
    harmony:{ko:"성운 하모니", emoji:"🎹", sub:"패드+화음", hint:"웜 EP"}
  },
  desc:{
    classic:"사진을 왼쪽에서 오른쪽으로 읽으며 별을 하나씩 울립니다. 지금까지의 기본 동작 그대로입니다.",
    mst:"밝은 별 24개를 최소신장트리(MST)로 이어, 별 사이 거리에 따라 프레이즈가 흐르는 하나의 선율로 잇습니다. 무대에 성좌선이 함께 그려지고, 지나온 가지가 밝아집니다.",
    harmony:"성운·은하는 성가대 패드로 깔고, 가까이 모인 별들은 DBSCAN으로 묶어 7th/9th 화음으로 함께 울립니다. 화음은 웜 EP + 성가대 패드, 클러스터 밖 별은 EP 낱음입니다."
  }
};

/* Astra 설계 모듈 — 낱음은 C 펜타토닉, 화음은 C 근음 확장화음.
   edges/order/clusters.ids 는 state.objects 의 인덱스다(오버레이에서 그대로 쓴다). */
const BS18 = (() => {
  const PENTA = [0, 2, 4, 7, 9];
  const clampv = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const avg = a => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const HARMONY = {
    blue:  { label:'Cmaj9', scaleName:'C 리디안',     intervals:[0,4,7,11,14] },
    white: { label:'Cmaj7', scaleName:'C 아이오니안', intervals:[0,4,7,11] },
    gold:  { label:'C9',    scaleName:'C 믹솔리디안', intervals:[0,4,7,10,14] },
    red:   { label:'Cm9',   scaleName:'C 도리안',     intervals:[0,3,7,10,14] }
  };
  /* 낱음만 펜타토닉으로 양자화(화음은 확장음 허용) */
  function pentatonic(pitch) {
    let best = 48, err = Infinity;
    pitch = clampv(Number.isFinite(pitch) ? pitch : 60, 48, 84);
    for (let p = 48; p <= 84; p++) {
      if (!PENTA.includes(p % 12)) continue;
      const e = Math.abs(p - pitch);
      if (e < err) { best = p; err = e; }
    }
    return best;
  }
  function starsOf(objects) {
    return objects.map((o, id) => ({ ...o, id }))
      .filter(o => o.kind === 'star' && Number.isFinite(o.x) && Number.isFinite(o.y));
  }
  function pan(x, W) { return clampv((x / Math.max(1, W) * 2 - 1) * .85, -.85, .85); }
  function velocity(b, min = 24, max = 88) {
    return Math.round(min + (max - min) * Math.pow(clampv((b ?? 128) / 255, 0, 1), .7));
  }
  /* Hue 0~180(내부 hsv), Sat 0~100 — 색군 분류 */
  function colorClass(hsv) {
    const [h = 0, s = 0] = hsv ?? [];
    if (s < 16) return 'white';
    if (h <= 12 || h >= 165) return 'red';
    if (h >= 85 && h <= 145) return 'blue';
    if (h > 12 && h <= 42) return 'gold';
    return 'white';
  }
  /* hue 경계(0/180) 문제를 피하려고 색군 가중 투표 */
  function groupHarmony(group) {
    const votes = { blue:0, white:0, gold:0, red:0 };
    for (const s of group) {
      const k = colorClass(s.hsv);
      votes[k] += .35 + .65 * clampv((s.brightness ?? 128) / 255, 0, 1);
    }
    const key = Object.keys(votes).sort((a, b) => votes[b] - votes[a])[0];
    return HARMONY[key];
  }
  function makeNote(t, dur, pitch, vel, prog, panVal = 0, det = 0, pad = false) {
    return { t, dur, pitch: Math.round(clampv(pitch, 48, 84)), vel: Math.round(clampv(vel, 1, 127)),
             prog, pan: clampv(panVal, -1, 1), det, pad };
  }
  function fitNote(n, T) {
    if (!Number.isFinite(n.t) || !Number.isFinite(n.dur)) return null;
    if (n.t < 0 || n.t >= T - .06) return null;
    n.dur = Math.min(n.dur, T - n.t);
    return n.dur >= .06 ? n : null;
  }
  /* 발음 예산: 낱음 100ms 슬롯 2개·1초 4개, 패드 동시 8개, 동시 음표 44개 */
  function createBudget(T) {
    const notes = [], starTimes = [], slots = new Map();
    let starCount = 0, padCount = 0;
    function peakWith(cand) {
      const ev = [];
      for (const n of [...notes, ...cand]) { ev.push([n.t, 1], [n.t + n.dur, -1]); }
      ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      let act = 0, peak = 0;
      for (const [, d] of ev) { act += d; peak = Math.max(peak, act); }
      return peak;
    }
    /* 화음은 일부 음만 잘리지 않도록 통째로 승인/거부 */
    function addGroup(group) {
      const clean = group.map(n => fitNote({ ...n }, T));
      if (!clean.length || clean.some(n => !n)) return false;
      const newPads = clean.filter(n => n.pad).length;
      if (padCount + newPads > 8) return false;
      if (peakWith(clean) > 44) return false;
      notes.push(...clean);
      padCount += newPads;
      return true;
    }
    function addStar(n) {
      n = fitNote({ ...n }, T);
      if (!n || starCount >= 96) return false;
      const slot = Math.floor((n.t + 1e-8) / .10);
      if ((slots.get(slot) ?? 0) >= 2) return false;
      const times = [...starTimes, n.t].sort((a, b) => a - b);
      for (let i = 4; i < times.length; i++) if (times[i] - times[i - 4] < 1 - 1e-8) return false;
      if (!addGroup([n])) return false;
      starTimes.push(n.t);
      slots.set(slot, (slots.get(slot) ?? 0) + 1);
      starCount++;
      return true;
    }
    return { addGroup, addStar, result: () => notes.sort((a, b) => a.t - b.t || a.pitch - b.pitch) };
  }
  function primMST(points) {
    const N = points.length;
    if (N < 2) return [];
    const used = new Uint8Array(N), best = new Float64Array(N).fill(Infinity), parent = new Int16Array(N).fill(-1);
    const edges = [];
    best[0] = 0;
    for (let k = 0; k < N; k++) {
      let u = -1;
      for (let j = 0; j < N; j++) if (!used[j] && (u < 0 || best[j] < best[u])) u = j;
      if (u < 0) break;
      used[u] = 1;
      if (parent[u] >= 0) edges.push([parent[u], u]);
      for (let v = 0; v < N; v++) {
        if (used[v]) continue;
        const d = dist(points[u], points[v]);
        if (d < best[v]) { best[v] = d; parent[v] = u; }
      }
    }
    return edges;
  }
  function preorder(points, edges) {
    if (!points.length) return [];
    const adj = points.map(() => []), order = [];
    for (const [a, b] of edges) { adj[a].push(b); adj[b].push(a); }
    const visit = (i, parent) => {
      order.push(i);
      adj[i].sort((a, b) => dist(points[i], points[a]) - dist(points[i], points[b]));
      for (const j of adj[i]) if (j !== parent) visit(j, i);
    };
    visit(0, -1);
    return order;
  }
  function dbscan(points, eps, minPts = 3) {
    const N = points.length, labels = new Int32Array(N).fill(-2), eps2 = eps * eps;
    let cid = 0;
    const region = i => {
      const out = [], p = points[i];
      for (let j = 0; j < N; j++) {
        const dx = p.x - points[j].x, dy = p.y - points[j].y;
        if (dx * dx + dy * dy <= eps2) out.push(j);
      }
      return out;
    };
    for (let i = 0; i < N; i++) {
      if (labels[i] !== -2) continue;
      const nb = region(i);
      if (nb.length < minPts) { labels[i] = -1; continue; }
      labels[i] = cid;
      const queue = [...nb], seen = new Set(queue);
      for (let k = 0; k < queue.length; k++) {
        const j = queue[k];
        if (labels[j] === -1) labels[j] = cid;
        if (labels[j] !== -2) continue;
        labels[j] = cid;
        const more = region(j);
        if (more.length < minPts) continue;
        for (const v of more) if (!seen.has(v)) { seen.add(v); queue.push(v); }
      }
      cid++;
    }
    const groups = Array.from({ length: cid }, () => []), noise = [];
    points.forEach((p, i) => { if (labels[i] >= 0) groups[labels[i]].push(p); else noise.push(p); });
    return { groups, noise, labels };
  }
  return { HARMONY, clamp:clampv, avg, dist, pentatonic, starsOf, pan, velocity, colorClass, groupHarmony,
           makeNote, createBudget, primMST, preorder, dbscan };
})();

/* 팔레트에 맞는 대체 악기 — 오케스트라면 오케스트라 음색, 천체 신스면 신스 음색 */
function playbackProg(orch, synth){ return PALETTE.mode === "orchestra" ? orch : synth; }

/* ── 1. 성좌 경로: 밝은 앵커 24별 → Prim MST → preorder → 거리 비례 프레이즈 ── */
function buildMSTNotes(objects, W, H, dur = 12) {
  const { clamp:cl, dist, pentatonic, starsOf, pan, velocity, makeNote, createBudget, primMST, preorder } = BS18;
  const T = cl(dur, 1, 12);
  const budget = createBudget(T);
  const stars = starsOf(objects);
  const anchors = [...stars].sort((a, b) => (b.brightness ?? 0) - (a.brightness ?? 0)).slice(0, 24);
  if (!anchors.length) return { notes:[], edges:[], order:[], visits:[] };
  const localEdges = primMST(anchors);
  const localOrder = preorder(anchors, localEdges);
  const seq = localOrder.map(i => anchors[i]);
  const edges = localEdges.map(([a, b]) => [anchors[a].id, anchors[b].id]);
  const order = seq.map(s => s.id);
  const N = seq.length;
  const side = Math.max(1, W, H);
  /* 낮은 지속 드론 — 성좌 아래를 받친다 */
  budget.addGroup([ makeNote(0, T - .10, 48, 28, playbackProg(203, 89), 0, 0, true) ]);
  const start = .24, end = T - .65;
  const available = Math.max(0, end - start);
  const minGap = Math.min(.255, available / Math.max(1, N - 1));
  const distances = seq.slice(1).map((s, i) => Math.pow(dist(seq[i], s) / side, .80));
  const weightSum = distances.reduce((a, b) => a + b, 0);
  const extra = Math.max(0, available - minGap * (N - 1));
  const gaps = distances.map(d => minGap + extra * (weightSum > 0 ? d / weightSum : 1 / Math.max(1, N - 1)));
  const times = [start];
  for (let i = 0; i < gaps.length; i++) times.push(times[i] + gaps[i]);
  const visits = [];
  seq.forEach((s, i) => {
    const gap = gaps[i] ?? .55;
    const noteDur = cl(gap * .78, .16, .72);
    const ok = budget.addStar(makeNote(times[i], noteDur, pentatonic(s.pitch),
      velocity(s.brightness, 36, 96), s.program != null ? s.program : playbackProg(211, 11),
      pan(s.x, W), 0, false));
    if (ok) visits.push({ t: times[i], id: s.id });
  });
  /* 비앵커 별: 프레이즈 사이 빈틈에 보조음(첼레스타/뮤직박스) — 성좌선은 그대로 */
  const anchorIds = new Set(order);
  const secondary = stars.filter(s => !anchorIds.has(s.id))
    .sort((a, b) => (b.brightness ?? 0) - (a.brightness ?? 0));
  const slots = [];
  for (let i = 0; i < N - 1; i++) {
    const gap = times[i + 1] - times[i];
    if (gap < .40) continue;
    slots.push({ t: times[i] + gap * .50, anchor: seq[i], used: false });
  }
  let ornaments = 0;
  for (const s of secondary) {
    if (ornaments >= 24) break;
    const cand = slots.filter(q => !q.used).sort((a, b) => dist(a.anchor, s) - dist(b.anchor, s));
    for (const q of cand) {
      const ok = budget.addStar(makeNote(q.t, .15, pentatonic(s.pitch), velocity(s.brightness, 18, 43),
        playbackProg(212, 10), pan(s.x, W), 0, false));
      if (ok) { q.used = true; ornaments++; break; }
    }
  }
  return { notes: budget.result(), edges, order, visits };
}

/* ── 2. 성운 하모니: DBSCAN 클러스터 → C 근음 7th/9th 화음(웜 EP + 성가대 패드) ── */
function buildHarmonyNotes(objects, W, H, dur = 12) {
  const { HARMONY, clamp:cl, avg, dist, pentatonic, starsOf, pan, velocity, colorClass, groupHarmony,
          makeNote, createBudget, dbscan } = BS18;
  const T = cl(dur, 1, 12);
  const budget = createBudget(T);
  const stars = starsOf(objects);
  const side = Math.max(1, W, H);
  const { groups, noise } = dbscan(stars, side * .055, 3);
  const clusters = groups.map(group => {
    const cx = avg(group.map(s => s.x)), cy = avg(group.map(s => s.y));
    const r = Math.max(side * .018, ...group.map(s => dist(s, { x: cx, y: cy }))) + side * .012;
    const harmony = groupHarmony(group);
    return { cx, cy, r, ids: group.map(s => s.id), label:`${harmony.label} · ${harmony.scaleName}`,
             scaleName:harmony.scaleName, harmony, brightness:avg(group.map(s => s.brightness ?? 128)), size:group.length };
  }).sort((a, b) => a.cx - b.cx);
  const chords = [];
  const score = c => c.brightness * (1 + .16 * Math.log2(Math.max(1, c.size)));
  const selected = [...clusters].sort((a, b) => score(b) - score(a)).slice(0, 6).sort((a, b) => a.cx - b.cx);

  /* 성운·은하 패드 — C3/C4 + 장·단 3도, 동시 패드 8음 상한 */
  const regions = objects.map((o, id) => ({ ...o, id })).filter(o =>
    (o.kind === 'nebula' || o.kind === 'galaxy') && Array.isArray(o.bbox) && o.bbox.length >= 4 &&
    o.bbox.slice(0, 4).every(Number.isFinite) && o.bbox[2] > 0 && o.bbox[3] > 0)
    .sort((a, b) => b.bbox[2] * b.bbox[3] - a.bbox[2] * a.bbox[3]).slice(0, 3);
  let usedPadNotes = 0;
  for (const region of regions) {
    const [x, y, bw, bh] = region.bbox;
    const left = cl(x / Math.max(1, W), 0, 1), width = cl(bw / Math.max(1, W), 0, 1);
    const centerX = cl(x + bw * .5, 0, W);
    const Hm = HARMONY[colorClass(region.hsv)];
    const minor = Hm.intervals.includes(3);
    const t = cl(left * (T - 1.5), 0, T - .9);
    const length = cl(width * T + 1.0, .8, Math.min(T - t, 10.8));
    const overlapping = selected.filter(c => c.cx >= x && c.cx <= x + bw && c.cy >= y && c.cy <= y + bh);
    const mixed = overlapping.some(c => c.harmony.intervals.includes(3) !== minor);
    /* 장·단 3도가 섞이면 근음 옥타브만 남겨 충돌을 피한다 */
    let pitches = mixed ? [48, 60] : [48, 60, 60 + (minor ? 3 : 4)];
    pitches = pitches.slice(0, 8 - usedPadNotes);
    if (!pitches.length) break;
    const v = cl(Math.round((region.velocity ?? 55) * .38), 14, 34);
    const weights = [.75, 1, .72], spread = [-.16, .16, .34], detunes = [-4, 4, 0];
    const layer = pitches.map((p, i) => makeNote(t, length, p, v * weights[i], 221,
      pan(centerX, W) * .65 + spread[i], detunes[i], true));
    if (budget.addGroup(layer)) usedPadNotes += layer.length;
  }

  /* 클러스터 화음 — 웜 EP(220) + 성가대 패드(221) 동시. 높은 클러스터는 C4, 낮은 클러스터는 C3 근음 */
  const N = selected.length;
  const spread = [-.24, .19, -.10, .32, .04], detunes = [-5, 5, -3, 6, 0];
  selected.forEach((c, i) => {
    const Hm = c.harmony;
    const root = c.cy / H < .58 ? 60 : 48;
    const count = c.size >= 5 ? 5 : 4;
    const intervals = Hm.intervals.slice(0, count);
    const pitches = intervals.map(p => root + p);
    const chordName = intervals.length === 5 ? Hm.label
      : Hm === HARMONY.red ? 'Cm7' : Hm === HARMONY.gold ? 'C7' : 'Cmaj7';
    const spacing = Math.max(0, T - 2.35) / Math.max(1, N - 1);
    const t = .25 + i * spacing;
    const epDur = cl(spacing * .64, .58, 1.45), choirDur = cl(spacing * .88, .85, 1.90);
    const baseVel = velocity(c.brightness, 34, 82);
    const center = pan(c.cx, W) * .75;
    const ep = pitches.map((p, j) => makeNote(t, epDur, p, baseVel * .76 * (j === 0 ? 1 : .83),
      220, center + spread[j] * .75, 0, false));
    const choir = pitches.map((p, j) => makeNote(t, choirDur, p, baseVel * .36 * (j === 0 ? .85 : 1),
      221, center + spread[j], detunes[j], false));
    if (budget.addGroup([...ep, ...choir])) {
      c.label = `${chordName} · ${Hm.scaleName}`;
      chords.push({ t, label: c.label, scaleName: Hm.scaleName });
    }
  });

  /* 클러스터 밖 별 — EP 낱음 소량 */
  const solos = [...noise].sort((a, b) => (b.brightness ?? 0) - (a.brightness ?? 0))
    .slice(0, N ? 12 : 32).sort((a, b) => a.x - b.x);
  solos.forEach(s => {
    const t = .42 + cl(s.x / Math.max(1, W), 0, 1) * (T - 1.5);
    for (const time of [t, t + .13, t + .26, t - .13, t - .26]) {
      if (budget.addStar(makeNote(time, .38, pentatonic(s.pitch), velocity(s.brightness, 19, 52),
        220, pan(s.x, W), 0, false))) break;
    }
  });

  const overlayClusters = clusters.map(c => ({ cx:c.cx, cy:c.cy, r:c.r, ids:c.ids, label:c.label, scaleName:c.scaleName, size:c.size }));
  return { notes: budget.result(), clusters: overlayClusters, chords: chords.sort((a, b) => a.t - b.t) };
}

/* ── 3. 지금 재생 방식의 악보 만들기 (클래식은 기존 경로 그대로) ── */
function buildScore() {
  const objs = state.objects, W = state.w, H = state.h, dur = state.dur;
  if (PLAYBACK.mode === "mst") {
    const r = buildMSTNotes(objs, W, H, dur);
    return { notes:r.notes, meta:{ kind:"mst", edges:r.edges, order:r.order, visits:r.visits || [] } };
  }
  if (PLAYBACK.mode === "harmony") {
    const r = buildHarmonyNotes(objs, W, H, dur);
    return { notes:r.notes, meta:{ kind:"harmony", clusters:r.clusters, chords:r.chords } };
  }
  return { notes: toNotes(objs, W, dur), meta:{ kind:"classic" } };
}

/* ── 4. 무대 오버레이: 성좌선(지나온 가지 밝게) · 클러스터 점선 + 화음 이름 ── */
function drawScoreOverlay(w, h, S) {
  const m = state.scoreMeta;
  if (!m || PLAYBACK.mode === "classic") return;
  const F = fontStack(), lw = Math.max(1, S);
  if (m.kind === "mst" && m.edges && m.edges.length) {
    const t = state.cursorT;
    const visited = new Set();
    for (const v of (m.visits || [])) if (t != null && t >= v.t - .02) visited.add(v.id);
    const p = i => state.objects[i];
    ctx2d.save();
    ctx2d.lineWidth = lw * 1.1;
    ctx2d.strokeStyle = "rgba(150,190,255,.34)";
    for (const [a, b] of m.edges) {
      if (!p(a) || !p(b)) continue;
      ctx2d.beginPath(); ctx2d.moveTo(p(a).x, p(a).y); ctx2d.lineTo(p(b).x, p(b).y); ctx2d.stroke();
    }
    if (visited.size > 1) {
      ctx2d.strokeStyle = "rgba(255,214,150,.92)";
      ctx2d.lineWidth = lw * 1.8;
      ctx2d.shadowColor = "rgba(255,200,130,.75)"; ctx2d.shadowBlur = 6 * S;
      for (const [a, b] of m.edges) {
        if (!visited.has(a) || !visited.has(b) || !p(a) || !p(b)) continue;
        ctx2d.beginPath(); ctx2d.moveTo(p(a).x, p(a).y); ctx2d.lineTo(p(b).x, p(b).y); ctx2d.stroke();
      }
      ctx2d.shadowBlur = 0;
    }
    ctx2d.fillStyle = "rgba(200,220,255,.85)";
    ctx2d.font = `700 ${10 * S}px ${F}`;
    ctx2d.textBaseline = "middle";
    const ids = (m.order || []).filter(i => p(i));
    if (ids.length > 1) {
      const first = p(ids[0]), last = p(ids[ids.length - 1]);
      ctx2d.fillText("성좌 경로 " + ids.length + "별", first.x + 8 * S, first.y - 12 * S);
      if (last) ctx2d.fillText("끝", last.x + 8 * S, last.y + 12 * S);
    }
    ctx2d.restore();
  }
  if (m.kind === "harmony" && m.clusters) {
    ctx2d.save();
    ctx2d.setLineDash([4 * S, 4 * S]);
    ctx2d.font = `700 ${9.5 * S}px ${F}`;
    ctx2d.textBaseline = "middle";
    m.clusters.forEach((c, i) => {
      const active = state.cursorT != null && (m.chords || []).some(q => q.t <= state.cursorT + .08 && q.t > state.cursorT - .9);
      ctx2d.strokeStyle = active ? "rgba(255,208,138,.85)" : "rgba(255,208,138,.38)";
      ctx2d.lineWidth = lw * (active ? 1.6 : 1);
      ctx2d.beginPath(); ctx2d.arc(c.cx, c.cy, Math.max(6 * S, c.r), 0, Math.PI * 2); ctx2d.stroke();
      if (c.label) {
        ctx2d.setLineDash([]);
        ctx2d.fillStyle = "rgba(255,224,180,.92)";
        ctx2d.fillText("C" + (i + 1) + " " + c.label, c.cx - Math.max(6 * S, c.r), c.cy - Math.max(6 * S, c.r) - 6 * S);
        ctx2d.setLineDash([4 * S, 4 * S]);
      }
    });
    ctx2d.restore();
  }
}

/* ── 5. 카드 문구 · 모드 전환 ── */
function renderPlaybackNote() {
  const box = $("#playNote"); if (!box) return;
  document.querySelectorAll("#playChips .chip").forEach(b =>
    b.setAttribute("aria-pressed", String(b.getAttribute("data-play") === PLAYBACK.mode)));
  const P = PLAYBACK.modes[PLAYBACK.mode], m = state.scoreMeta || {};
  const lines = [`<b>${P.emoji} ${P.ko}</b> · ${PLAYBACK.desc[PLAYBACK.mode]}`];
  if (state.objects.length) {
    const padN = (state.notes || []).filter(n => n.pad).length;
    const melN = (state.notes || []).length - padN;
    if (PLAYBACK.mode === "mst") {
      lines.push(`앵커 <b>${(m.order || []).length}별</b> · 성좌선 <b>${(m.edges || []).length}개</b> · 연주 <b>${melN}음</b>(패드 ${padN}) — 지나온 가지가 금색으로 밝아집니다.`);
    } else if (PLAYBACK.mode === "harmony") {
      const cl = (m.clusters || []), ch = (m.chords || []);
      lines.push(`클러스터 <b>${cl.length}개</b> · 화음 <b>${ch.length}개</b> · 연주 <b>${(state.notes || []).length}음</b>(지속 패드 ${padN})`);
      if (ch.length) lines.push("화음: " + ch.slice(0, 4).map(q => `C${ch.indexOf(q) + 1} ${q.label}`).join(" · ") + (ch.length > 4 ? " …" : ""));
    } else {
      lines.push(`연주 <b>${melN}음</b> · 지속음 ${padN} — 스캔 방향은 위 카드의 <b>스캔 방향</b>을 따릅니다.`);
    }
  } else {
    lines.push("사진을 열면 이 방식으로 연주할 음과 무대 표시를 여기에 보여 드립니다.");
  }
  box.innerHTML = lines.join("<br>");
}
function setPlaybackMode(key) {
  if (!PLAYBACK.modes[key]) key = "classic";
  PLAYBACK.mode = key;
  if (state.playing) stopPlay();
  __dens = { sig:null, p:null };
  if (state.starPool) rebuildStars(); else { state.scoreMeta = { kind:"classic" }; drawScene(); }
  renderPlaybackNote();
  const P = PLAYBACK.modes[key];
  toast(`${P.emoji} 재생 방식 — ${P.ko}${key === "classic" ? "" : " · " + P.sub}`);
  return key;
}
document.querySelectorAll("#playChips .chip").forEach(b => {
  b.onclick = () => setPlaybackMode(b.getAttribute("data-play"));
});
