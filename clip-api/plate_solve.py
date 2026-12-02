#!/usr/bin/env python3
"""별소리 오프라인 Plate Solving — Python 이식 (M8 서버 확장용 초안).

웹앱(`plate_solver.js`)과 **같은 카탈로그·같은 알고리즘**을 파이썬으로 옮긴 모듈이다.
M8(집 미니PC)에서 사진을 미리 풀거나, 여러 장을 배치로 처리하거나, 앱의 결과를
서버에서 교차 검증할 때 그대로 쓸 수 있도록 API를 맞춰 두었다.

    from plate_solve import PlateSolver
    ps = PlateSolver()                       # catalog.json + IAU 88 별자리
    stars = [{"x": 493.0, "y": 225.0, "brightness": 180}, ...]   # 검출된 별(화소)
    sol = ps.solve(stars, 1000, 1000)
    if sol["ok"]:
        print(sol["cons"]["ko"], sol["fov_w"], sol["cons"]["segs"][:3])
    overlay = ps.overlay(sol, 1000, 1000)    # 연결선·이름·항성 라벨(화소 좌표)

알고리즘 (웹앱과 동일)
  1) 카탈로그: Vmag ≤ 4.5 밝은 별 919 + 별자리 연결선용 106 = 1,025개(J2000), IAU 88 연결선 695개
  2) 삼각형 기하 해싱: 밝은 별 935개 사이 삼각형의 변 비율(b/a, c/a)은 회전·스케일 불변
  3) RANSAC: 삼각형 대응 3쌍으로 유사변환을 추정, 나머지 별이 맞는지로 채점(정상/거울상)
  4) TAN 투영으로 중심 RA/Dec·화각·회전 확정 → 별자리 선·이름·주요 항성 좌표 반환
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Iterable

import numpy as np

D2R = math.pi / 180.0
R2D = 180.0 / math.pi
Q = 150                      # 삼각형 비율 양자화(1/Q)
GRID = 25                    # 천구 격자(단위벡터 25³)


def _unit(ra_deg, dec_deg):
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    cd = np.cos(d)
    return np.stack([cd * np.cos(a), cd * np.sin(a), np.sin(d)], axis=-1)


def _base(ra_deg, dec_deg):
    a, d = ra_deg * D2R, dec_deg * D2R
    ca, sa, cd, sd = math.cos(a), math.sin(a), math.cos(d), math.sin(d)
    n = np.array([cd * ca, cd * sa, sd])
    e1 = np.array([-sa, ca, 0.0])
    e2 = np.array([-sd * ca, -sd * sa, cd])
    return n, e1, e2


class PlateSolver:
    def __init__(self, catalog_path: str | pathlib.Path | None = None):
        here = pathlib.Path(__file__).resolve().parent
        self.catalog_path = pathlib.Path(catalog_path) if catalog_path else (here / "catalog.json")
        cat = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        self.cat = cat
        self.stars = cat["stars"]
        self.names = cat["names"]
        self.cons = cat["cons"]
        self.hip = np.array([s[0] for s in self.stars], dtype=np.int64)
        self.ra = np.array([s[1] for s in self.stars], dtype=np.float64)
        self.dec = np.array([s[2] for s in self.stars], dtype=np.float64)
        self.mag = np.array([s[3] for s in self.stars], dtype=np.float64)
        self.name = np.array([s[4] for s in self.stars], dtype=np.int64)
        self.con = np.array([s[5] for s in self.stars], dtype=np.int64)
        self.u = _unit(self.ra, self.dec)
        self.bright = np.where(self.mag <= 4.6)[0]
        self._grid = self._build_sky_grid()
        self._idx = None

    # ── 천구 격자(가장 가까운 카탈로그 별 조회) ─────────────────────────────
    def _build_sky_grid(self):
        cell = 2.0 / GRID
        cells = np.clip(((self.u + 1.0) / cell).astype(int), 0, GRID - 1)
        key = (cells[:, 0] * GRID + cells[:, 1]) * GRID + cells[:, 2]
        grid: dict[int, list[int]] = {}
        for i, k in enumerate(key):
            grid.setdefault(int(k), []).append(i)
        return grid

    def _nearest(self, v: np.ndarray, tol: float):
        """v(단위벡터)에서 tol(라디안) 안의 가장 가까운 카탈로그 별."""
        cell = 2.0 / GRID
        c = np.clip(((v + 1.0) / cell).astype(int), 0, GRID - 1)
        best, bd = -1, tol * tol
        for dx in (-1, 0, 1):
            ix = c[0] + dx
            if ix < 0 or ix >= GRID:
                continue
            for dy in (-1, 0, 1):
                iy = c[1] + dy
                if iy < 0 or iy >= GRID:
                    continue
                for dz in (-1, 0, 1):
                    iz = c[2] + dz
                    if iz < 0 or iz >= GRID:
                        continue
                    for j in self._grid.get(int((ix * GRID + iy) * GRID + iz), ()):
                        d = float(np.sum((self.u[j] - v) ** 2))
                        if d < bd:
                            bd, best = d, j
        return best

    # ── 삼각형 색인 ──────────────────────────────────────────────────────
    def _build_index(self, k: int = 10, max_sep_deg: float = 36.0):
        B = self.bright
        ub = self.u[B]
        chord = np.linalg.norm(ub[:, None, :] - ub[None, :, :], axis=-1)
        max_sep = 2 * math.sin(math.radians(max_sep_deg) / 2)
        hit = (chord > 1e-9) & (chord <= max_sep)
        idx = np.argsort(np.where(hit, chord, np.inf), axis=1)[:, :k]
        tri, tri_ratios, buckets = [], [], {}
        seen = set()
        for a in range(len(B)):
            nb = [int(x) for x in idx[a] if hit[a, x]]
            for p1 in range(len(nb)):
                for p2 in range(p1 + 1, len(nb)):
                    i, j, kk = B[a], B[nb[p1]], B[nb[p2]]
                    key = tuple(sorted((int(i), int(j), int(kk))))
                    if key in seen:
                        continue
                    seen.add(key)
                    ang = _ang_deg(self.u, i, j, kk)
                    if ang is None:
                        continue
                    tri.append((int(ang[3]), int(ang[4]), int(ang[5])))
                    tri_ratios.append(ang)
                    b_, c_ = ang[1], ang[2]
                    kk_key = (round(b_ / ang[0] * Q), round(c_ / ang[0] * Q))
                    buckets.setdefault(kk_key, []).append(len(tri) - 1)
        self._idx = {"tri": tri, "ratios": np.array(tri_ratios), "buckets": buckets}
        return self._idx

    def catalog_info(self) -> dict:
        return {"stars": len(self.stars), "named": len(self.names),
                "constellations": len(self.cons),
                "segments": sum(len(c["segs"]) for c in self.cons),
                "mag_limit": self.cat.get("magLimit"), "epoch": self.cat.get("epoch")}

    # ── 해 구하기 ────────────────────────────────────────────────────────
    def solve(self, det_stars: Iterable[dict], w: int, h: int,
              max_det: int = 40, tri_stars: int = 15, budget_s: float = 3.0) -> dict:
        if self._idx is None:
            self._build_index()
        det = [s for s in det_stars if 2 <= s["x"] <= w - 2 and 2 <= s["y"] <= h - 2]
        det.sort(key=lambda s: -s.get("brightness", 0))
        det = det[:max_det]
        if len(det) < 6:
            return {"ok": False, "reason": "few-stars", "n_det": len(det)}

        P = np.array([[s["x"], s["y"]] for s in det], dtype=np.float64)
        min_side = max(24.0, min(w, h) * 0.05)
        max_side = min(w, h) * 0.62
        tris = _det_triangles(P, min(tri_stars, len(P)), min_side, max_side)
        if not tris:
            return {"ok": False, "reason": "no-match", "n_det": len(det)}

        tol0 = max(6.0, min(w, h) * 0.022)
        rms_max = max(3.0, min(w, h) * 0.012)
        min_inlier = max(8, math.ceil(len(det) * 0.5))
        strong_inlier = max(9, math.ceil(len(det) * 0.6))
        budgets = [tol0]
        rng = np.random.default_rng(20261202)
        deadline = __import__("time").time() + budget_s
        best = None
        tri = self._idx["tri"]
        ratios = self._idx["ratios"]
        for mirror in (False, True):
            for tr in tris:
                if best is not None:
                    break
                if __import__("time").time() > deadline:
                    break
                qb, qc = round(tr["b"] / tr["a"] * Q), round(tr["c"] / tr["a"] * Q)
                cands = []
                for db in (-2, -1, 0, 1, 2):
                    for dc in (-2, -1, 0, 1, 2):
                        for ci in self._idx["buckets"].get((qb + db, qc + dc), ()):
                            a, b, c = ratios[ci][:3]
                            d = abs(b / a - tr["b"] / tr["a"]) + abs(c / a - tr["c"] / tr["a"])
                            cands.append((d, ci))
                cands.sort(key=lambda t: t[0])
                for _, ci in cands[:6]:
                    for rot in range(3):
                        hyp = self._hypothesis(tr, tri[ci], rot, mirror, P, det, w, h)
                        if hyp is None:
                            continue
                        res = self._score(hyp, det, w, h, tol0, min_inlier)
                        if res and res["inliers"] >= min_inlier and res["rms"] <= rms_max \
                                and _coverage(res["pairs"], det, w, h) >= 0.18:
                            if best is None or res["inliers"] > best["inliers"]:
                                best = {**hyp, "inliers": res["inliers"], "rms": res["rms"],
                                        "pairs": res["pairs"], "mirror": mirror}
                            if res["inliers"] >= strong_inlier and res["rms"] <= rms_max * 0.6:
                                break
                    if best and best["inliers"] >= strong_inlier and best["rms"] <= rms_max * 0.6:
                        break
                if best and best["inliers"] >= strong_inlier and best["rms"] <= rms_max * 0.6:
                    break
            if best:
                break
        if not best:
            return {"ok": False, "reason": "no-match", "n_det": len(det)}

        # 정밀화: 인라이어 전체로 최소제곱 + 중심을 화면 중앙으로 옮겨 반복
        T, ref = best["T"], best["ref"]
        pairs = best["pairs"]
        for _ in range(3):
            fit = _fit_n(P, [det[i] for i, _ in pairs], [j for _, j in pairs], ref, best["mirror"], self.u)
            if fit is None:
                break
            T, ref = fit
            sc = self._score({"T": T, "ref": ref}, det, w, h, max(2.2, tol0 * 0.45), max(6, min_inlier - 4))
            if sc and sc["inliers"] >= max(6, min_inlier - 4):
                pairs = sc["pairs"]
                best["rms"] = sc["rms"]
        ra_c, dec_c = _center_of(T, ref, w, h)
        ref2 = _base(ra_c, dec_c)
        for _ in range(3):
            fit = _fit_n(P, [det[i] for i, _ in pairs], [j for _, j in pairs], ref2, best["mirror"], self.u)
            if fit is None:
                break
            T, ref2_ = fit
            ra_new, dec_new = _center_of(T, ref2_, w, h)
            if abs(ra_new - ra_c) < 1e-4 and abs(dec_new - dec_c) < 1e-4:
                ra_c, dec_c = ra_new, dec_new
                break
            ra_c, dec_c = ra_new, dec_new
            ref2 = _base(ra_c, dec_c)
        scale = math.hypot(T[0], T[1])
        fov_w, fov_h = (w / scale) * R2D, (h / scale) * R2D
        rot = math.degrees(math.atan2(T[1], T[0]))

        proj, in_frame = _project_all(self.u, ref2, T, w, h)
        cons = self._primary_constellation(proj, in_frame, w, h)
        matched = [{"x": det[i]["x"], "y": det[i]["y"], "hip": int(self.hip[j]),
                    "mag": float(self.mag[j]),
                    "name": self.names[self.name[j]] if self.name[j] >= 0 else None}
                   for i, j in pairs]
        return {"ok": True, "ra": round(ra_c, 3), "dec": round(dec_c, 3),
                "fov_w": round(fov_w, 1), "fov_h": round(fov_h, 1), "rotation": round(rot, 1),
                "scale_px_per_rad": round(scale, 1), "mirror": bool(best["mirror"]),
                "inliers": len(pairs), "rms": round(float(best.get("rms") or 0), 2),
                "n_det": len(det), "cons": cons, "matched": matched,
                "projected": [{"hip": int(self.hip[o["i"]]), "x": o["x"], "y": o["y"]} for o in proj]}

    # ── 내부 ────────────────────────────────────────────────────────────
    def _hypothesis(self, tr, cat_tri, rot, mirror, P, det, w, h):
        rot_v = [cat_tri[rot % 3], cat_tri[(rot + 1) % 3], cat_tri[(rot + 2) % 3]]
        ref = _base_from_stars(rot_v, self.u)
        n, e1, e2 = ref
        xis, etas, px, py = [], [], [], []
        for t in range(3):
            p = tr["v"][t]
            j = rot_v[t]
            un = float(self.u[j] @ n)
            if un < 0.05:
                return None
            xis.append(float(self.u[j] @ e1) / un)
            etas.append(float(self.u[j] @ e2) / un)
            px.append(P[p, 0])
            py.append(P[p, 1])
        fit = _fit3(px, py, xis, etas, mirror)
        if fit is None:
            return None
        T, ref = fit, (n, e1, e2)
        scale = math.hypot(T[0], T[1])
        fov = (w / scale) * R2D
        if not (2.5 <= fov <= 130):
            return None
        return {"T": T, "ref": ref, "fov": fov, "tri": tr, "mirror": mirror}

    def _score(self, hyp, det, w, h, tol_px, min_inlier):
        T, ref = hyp["T"], hyp["ref"]
        n, e1, e2 = ref
        a, b, tx, ty = T
        d2 = a * a + b * b
        tol = tol_px / math.hypot(a, b)
        pairs = []
        for i, s in enumerate(det):
            dx, dy = s["x"] - tx, s["y"] - ty
            xi = (a * dx + b * dy) / d2
            eta = ((b * dx - a * dy) / d2) if hyp.get("mirror") else ((-b * dx + a * dy) / d2)
            v = n + xi * e1 + eta * e2
            v = v / (np.linalg.norm(v) or 1.0)
            j = self._nearest(v, tol)
            if j >= 0:
                pairs.append((i, j))
            elif len(pairs) + (len(det) - i - 1) < min_inlier:
                break
        if not pairs:
            return None
        seen_cat, uniq = set(), []
        for i, j in pairs:
            if j in seen_cat:
                continue
            seen_cat.add(j)
            uniq.append((i, j))
        pairs = uniq
        err = 0.0
        for i, j in pairs:
            un = float(self.u[j] @ n)
            xi = float(self.u[j] @ e1) / un
            eta = float(self.u[j] @ e2) / un
            if hyp.get("mirror"):
                px, py = a * xi + b * eta + tx, b * xi - a * eta + ty
            else:
                px, py = a * xi - b * eta + tx, b * xi + a * eta + ty
            err += (px - det[i]["x"]) ** 2 + (py - det[i]["y"]) ** 2
        return {"inliers": len(pairs), "rms": math.sqrt(err / len(pairs)), "pairs": pairs}

    def _primary_constellation(self, proj, in_frame, w, h):
        counts, magsum = {}, {}
        for o in proj:
            ci = int(self.con[o["i"]])
            if ci < 0:
                continue
            counts[ci] = counts.get(ci, 0) + 1
            magsum[ci] = magsum.get(ci, 0.0) + max(0.0, 6 - float(self.mag[o["i"]]))
        best, best_score = -1, 0.0
        for ci, n in counts.items():
            if n < 3:
                continue
            s = n + magsum.get(ci, 0) * 0.35
            if s > best_score:
                best, best_score = ci, s
        if best < 0:
            return None
        C = self.cons[best]
        look = {o["i"]: (o["x"], o["y"]) for o in proj}
        segs, sx, sy, sn = [], 0.0, 0.0, 0
        for i, j in C["segs"]:
            if i not in look and j not in look:
                continue
            pA = look.get(i)
            pB = look.get(j)
            if pA is None or pB is None:
                continue
            segs.append([round(pA[0], 1), round(pA[1], 1), round(pB[0], 1), round(pB[1], 1)])
            if i in look:
                sx += pA[0]; sy += pA[1]; sn += 1
            if j in look:
                sx += pB[0]; sy += pB[1]; sn += 1
        labels = []
        named = sorted([o for o in proj if self.name[o["i"]] >= 0], key=lambda o: self.mag[o["i"]])
        for o in named:
            if len(labels) >= 8 or self.mag[o["i"]] > 3.6:
                continue
            labels.append({"name": self.names[self.name[o["i"]]], "x": round(o["x"], 1), "y": round(o["y"], 1),
                           "mag": round(float(self.mag[o["i"]]), 2)})
        lx, ly = (sx / sn, sy / sn) if sn else (w / 2, h / 2)
        return {"id": C["id"], "ko": C["ko"], "en": C["en"],
                "label": [round(min(max(lx, w * 0.07), w * 0.93), 1), round(min(max(ly, h * 0.05), h * 0.95), 1)],
                "segs": segs, "stars": labels, "in_frame": counts[best]}

    # ── 편의 API ────────────────────────────────────────────────────────
    def overlay(self, sol: dict, w: int, h: int) -> dict:
        """해를 화면에 그릴 형태로 정리(연결선·이름 위치·항성 라벨)."""
        if not sol.get("ok") or not sol.get("cons"):
            return {"ok": False, "reason": sol.get("reason", "no-match")}
        c = sol["cons"]
        return {"ok": True, "lines": c["segs"], "label": c["label"],
                "label_text": f'{c["ko"]} · {c["en"]}', "stars": c["stars"],
                "fov_w": sol["fov_w"], "rotation": sol["rotation"]}

    def project(self, ra: float, dec: float, sol: dict, w: int, h: int):
        n, e1, e2 = _base(sol["ra"], sol["dec"])
        v = _unit(ra, dec)
        un = float(v @ n)
        if un <= 0:
            return None
        xi = float(v @ e1) / un
        eta = float(v @ e2) / un
        s = w / (sol["fov_w"] * D2R)
        th = sol["rotation"] * D2R
        a, b = s * math.cos(th), s * math.sin(th)
        return (w / 2 + a * xi - b * eta, h / 2 + b * xi + a * eta)


# ── 기하 유틸 ───────────────────────────────────────────────────────────
def _ang_deg(u, i, j, k):
    def ang(p, q):
        d = max(-1.0, min(1.0, float(u[p] @ u[q])))
        return math.degrees(math.acos(d))
    sides = [(ang(i, j), k), (ang(j, k), i), (ang(k, i), j)]   # 변의 반대 꼭짓점
    sides.sort(key=lambda t: -t[0])
    a, b, c = sides[0][0], sides[1][0], sides[2][0]
    if a <= 0 or a > 45 or c / a < 0.10:
        return None
    return (a, b, c, sides[0][1], sides[1][1], sides[2][1])


def _coverage(pairs, det, w, h):
    if len(pairs) < 3:
        return 0.0
    xs = [det[i]["x"] for i, _ in pairs]
    ys = [det[i]["y"] for i, _ in pairs]
    return ((max(xs) - min(xs)) * (max(ys) - min(ys))) / (w * h)


def _det_triangles(P, n, min_side, max_side):
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                d = lambda p, q: float(np.hypot(*(P[p] - P[q])))
                sides = [(d(i, j), k), (d(j, k), i), (d(k, i), j)]
                sides.sort(key=lambda t: -t[0])
                a, b, c = sides[0][0], sides[1][0], sides[2][0]
                if a < min_side or a > max_side or c / a < 0.15:
                    continue
                out.append({"a": a, "b": b, "c": c, "v": [sides[0][1], sides[1][1], sides[2][1]]})
    out.sort(key=lambda t: abs(t["a"] - (t["b"] + t["c"]) / 2))
    return out


def _base_from_stars(idxs, u):
    v = u[list(idxs)].sum(axis=0)
    v = v / (np.linalg.norm(v) or 1.0)
    ra = math.degrees(math.atan2(v[1], v[0])) % 360
    dec = math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))
    return _base(ra, dec)


def _fit3(px, py, xi, eta, mirror):
    px, py, xi, eta = map(np.asarray, (px, py, xi, eta))
    mx, my, mxi, met = px.mean(), py.mean(), xi.mean(), eta.mean()
    dx, dy, ux, uy = px - mx, py - my, xi - mxi, eta - met
    den = float(np.sum(ux * ux + uy * uy))
    if den <= 1e-14:
        return None
    if mirror:
        a = float(np.sum(dx * ux - dy * uy)) / den
        b = float(np.sum(dx * uy + dy * ux)) / den
        tx = mx - (a * mxi + b * met)
        ty = my - (b * mxi - a * met)
    else:
        a = float(np.sum(dx * ux + dy * uy)) / den
        b = float(np.sum(dy * ux - dx * uy)) / den
        tx = mx - (a * mxi - b * met)
        ty = my - (b * mxi + a * met)
    return (a, b, tx, ty)


def _fit_n(P, dets, idxs, ref, mirror, u):
    n, e1, e2 = ref
    xis, etas, px, py = [], [], [], []
    for d, j in zip(dets, idxs):
        un = float(u[j] @ n)
        if un < 0.05:
            continue
        xis.append(float(u[j] @ e1) / un)
        etas.append(float(u[j] @ e2) / un)
        px.append(d["x"]); py.append(d["y"])
    if len(px) < 3:
        return None
    T = _fit3(px, py, xis, etas, mirror)
    return None if T is None else (T, ref)


def _center_of(T, ref, w, h):
    a, b, tx, ty = T
    n, e1, e2 = ref
    d2 = a * a + b * b
    dx, dy = w / 2 - tx, h / 2 - ty
    xi = (a * dx + b * dy) / d2
    eta = (-b * dx + a * dy) / d2
    v = n + xi * e1 + eta * e2
    v = v / (np.linalg.norm(v) or 1.0)
    return math.degrees(math.atan2(v[1], v[0])) % 360, math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))


def _project_all(u, ref, T, w, h):
    n, e1, e2 = ref
    a, b, tx, ty = T
    un = u @ n
    ok = un > 0.05
    xi = np.where(ok, (u @ e1) / np.where(ok, un, 1.0), np.nan)
    eta = np.where(ok, (u @ e2) / np.where(ok, un, 1.0), np.nan)
    X = a * xi - b * eta + tx
    Y = b * xi + a * eta + ty
    keep = ok & (X > -2) & (Y > -2) & (X < w + 2) & (Y < h + 2)
    idx = np.where(keep)[0]
    return [{"i": int(i), "x": float(X[i]), "y": float(Y[i])} for i in idx], set(int(i) for i in idx)


if __name__ == "__main__":
    import sys
    ps = PlateSolver()
    print(json.dumps(ps.catalog_info(), ensure_ascii=False))
    for name in ("synth_sky_orion", "synth_sky_uma"):
        path = pathlib.Path("/workspace/work/plate_solve") / f"{name}.json"
        if not path.exists():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        hips = set(int(s[0]) for s in ps.stars)
        stars = [{"x": s["x"], "y": s["y"], "brightness": max(1, 120 - s["mag"] * 12)}
                 for s in meta["stars"] if s["hip"] in hips]
        sol = ps.solve(stars, meta["w"], meta["h"])
        print(name, json.dumps({k: sol.get(k) for k in ("ok", "reason", "ra", "dec", "fov_w", "rotation",
                                                         "inliers", "n_det")}, ensure_ascii=False),
              sol["cons"]["ko"] if sol.get("cons") else "")
