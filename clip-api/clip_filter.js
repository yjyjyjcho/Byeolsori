(function () {
  'use strict';
  var endpoint = 'https://clip.jdeepfish.com', timeout = 6000;
  var enabled = true, diagnosed = false, key = 'byeolsori.clip';
  try { enabled = localStorage.getItem(key) !== 'false'; } catch (_) {}
  const now = () => performance.now();
  const finite = Number.isFinite;
  function pickCandidates(res, w, h) {
    const objects = res.objects.filter(o => o && Array.isArray(o.bbox) &&
      o.bbox.length === 4 && o.bbox.every(finite) && o.bbox[2] > 0 && o.bbox[3] > 0 &&
      (typeof o.id === 'string' || Number.isSafeInteger(o.id)));
    const diffuse = objects.filter(o => o.kind === 'nebula' || o.kind === 'galaxy');
    // snr는 신호/잡음 비, sharp는 0~1 척도로 가정한다. 누락 시 위치만 사용한다.
    const stars = objects.filter(o => o.kind === 'star' && (o.y > .75*h ||
      (finite(o.snr) && finite(o.sharp) && o.snr >= 5 && o.sharp <= .3)));
    return diffuse.sort((a,b) => b.area-a.area).slice(0,12).concat(
      stars.sort((a,b) => b.brightness-a.brightness).slice(0,8));
  }
  function crop(o, src, w, h, g) {
    const b = o.bbox, side = Math.min(160,Math.max(48,1.6*Math.max(b[2],b[3])));
    const x = b[0]+b[2]/2-side/2, y = b[1]+b[3]/2-side/2;
    const sx = src.width/w, sy = src.height/h;
    g.fillStyle = '#000'; g.fillRect(0,0,96,96);
    g.drawImage(src,x*sx,y*sy,side*sx,side*sy,0,0,96,96);
    const px = g.getImageData(0,0,96,96).data;
    let sum = 0, sq = 0, n = px.length/4;
    for (let i=0;i<px.length;i+=4) {
      const v = .299*px[i]+.587*px[i+1]+.114*px[i+2];
      sum += v; sq += v*v;
    }
    if (sq/n-(sum/n)*(sum/n) < 9) return null;
    return {id:o.id, kind:o.kind, w:96, h:96, image:g.canvas.toDataURL('image/jpeg',.72)};
  }
  async function request(url, opts, ms) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(),ms);
    try {
      opts.signal = ctrl.signal; opts.credentials = 'omit'; opts.cache = 'no-store';
      const r = await fetch(url,opts);
      if (!r.ok) throw Error('HTTP '+r.status);
      const j = await r.json();
      if (!j || j.ok !== true) throw Error('서버 응답 오류');
      return j;
    } catch (e) {
      if (ctrl.signal.aborted) throw Error('타임아웃');
      throw e;
    } finally { clearTimeout(timer); }
  }
  async function health(ms = 2500) {
    try { return await request(endpoint+'/health',{},ms); }
    catch (e) { return {ok:false,error:e.message || '상태 확인 실패'}; }
  }
  async function filter(res,ctx) {
    const start = now(), out = {status:'empty',ms:0,healthMs:0,sent:0,removed:0,kept:0,
      avgP:0,removedIds:[],results:[],verdictOf:Object.create(null),error:null};
    let posted = false;
    try {
      if (!enabled) { out.status='off'; return out; }
      if (!res.objects.length) return out;
      const src = ctx.canvas, w = res.w || ctx.w, h = res.h || ctx.h;
      if (!(w>0 && h>0 && src.width>0 && src.height>0)) throw Error('원본 캔버스 크기 오류');
      const c = document.createElement('canvas'); c.width=c.height=96;
      const g = c.getContext('2d'), crops = [], ids = new Map();
      for (const o of pickCandidates(res,w,h)) {
        if (ids.has(String(o.id))) throw Error('중복 후보 ID');
        const item = crop(o,src,w,h,g);
        if (item) { crops.push(item); ids.set(String(o.id),item); }
      }
      if (!crops.length) return out;
      out.sent=crops.length; posted=true;
      const j = await request(endpoint+'/filter',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({crops:crops,text_version:'v2'})},timeout);
      if (!Array.isArray(j.results) || j.results.length!==crops.length) throw Error('결과 개수 오류');
      const verdict = Object.create(null), removed = [];
      let sum=0, n=0;
      for (const r of j.results) {
        const k=String(r.id), original=ids.get(k);
        if (!original || r.id!==original.id || r.kind!==original.kind) throw Error('결과 ID 또는 종류 오류');
        ids.delete(k);
        if (typeof r.error==='string') continue;
        if (typeof r.keep!=='boolean' || ![r.p,r.p_artifact].every(p=>finite(p)&&p>=0&&p<=1) ||
            ![r.label,r.label_ko,r.reason].every(s=>typeof s==='string')) throw Error('판정 형식 오류');
        verdict[k]={label:r.label,label_ko:r.label_ko,p:r.p,p_artifact:r.p_artifact,reason:r.reason};
        if (!r.keep) removed.push(original.id);
        sum+=r.p; n++;
      }
      Object.assign(out,{status:'ok',results:j.results,verdictOf:verdict,removedIds:removed,
        removed:removed.length,kept:crops.length-removed.length,avgP:n?sum/n:0});
    } catch (e) {
      out.status='fallback'; out.kept=out.sent; out.error=e.message || '필터 실패';
      if (posted && !diagnosed) {
        diagnosed=true;
        const t=now(); out.health=await health(); out.healthMs=now()-t;
      }
    } finally { out.ms=now()-start; }
    return out;
  }
  window.ByeolSoriCLIP={version:'2.0.0',get endpoint(){return endpoint;},
    setEndpoint(url){const u=new URL(url,window.location.href);
      if (!/^https?:$/.test(u.protocol)||u.username||u.password||u.search||u.hash) throw Error('API 주소 오류');
      endpoint=u.href.replace(/\/+$/,''); diagnosed=false;},
    get enabled(){return enabled;},setEnabled(bool){enabled=Boolean(bool);
      try {localStorage.setItem(key,String(enabled));} catch (_) {}},
    setTimeoutMs(ms){if (!Number.isSafeInteger(ms)||ms<1||ms>2147483647) throw Error('타임아웃 범위 오류');
      timeout=ms;},health:health,filter:filter};
}());
