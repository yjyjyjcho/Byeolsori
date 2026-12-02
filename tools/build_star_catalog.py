#!/usr/bin/env python3
"""별소리 내장 별 카탈로그 생성기 (오프라인 Plate Solving용).

원본 데이터(없으면 자동으로 내려받습니다)
  HYG Database v4.1            https://github.com/astronexus/HYG-Database  (CC BY-SA 4.0)
  Stellarium modern skyculture https://github.com/Stellarium/stellarium    (GPL-2.0+)

출력
  catalog.json — [[hip, raDeg, decDeg, vmag, nameIndex, conIndex], …] + names + 88 별자리 연결선
  앱을 빌드할 때 web/src/app.html 의 <script id="star-catalog"> 자리에 인라인으로 들어간다.

    python3 tools/build_star_catalog.py [-o tools/_data/catalog.json]
"""
import argparse
import urllib.request

SOURCES = {
    "hygdata_v41.csv": "https://raw.githubusercontent.com/astronexus/HYG-Database/main/hyg/CURRENT/hygdata_v41.csv",
    "stellarium_modern.json": "https://raw.githubusercontent.com/Stellarium/stellarium/master/skycultures/modern/index.json",
}


def fetch(data_dir: "pathlib.Path"):
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        p = data_dir / name
        if p.exists() and p.stat().st_size > 1000:
            continue
        print(f"download {url}")
        urllib.request.urlretrieve(url, p)


import csv, json, math, pathlib

HERE = pathlib.Path(__file__).resolve().parent
MAG_LIMIT = 4.5

# IAU 88 별자리 — 3글자 약어 → 한국어 이름
KO_CONS = {
    "And": "안드로메다자리", "Ant": "공기펌프자리", "Aps": "극락조자리", "Aqr": "물병자리",
    "Aql": "독수리자리", "Ara": "제단자리", "Ari": "양자리", "Aur": "마차부자리",
    "Boo": "목동자리", "Cae": "조각칼자리", "Cam": "기린자리", "Cnc": "게자리",
    "CVn": "사냥개자리", "CMa": "큰개자리", "CMi": "작은개자리", "Cap": "염소자리",
    "Car": "용골자리", "Cas": "카시오페이아자리", "Cen": "센타우루스자리", "Cep": "케페우스자리",
    "Cet": "고래자리", "Cha": "카멜레온자리", "Cir": "컴퍼스자리", "Col": "비둘기자리",
    "Com": "머리털자리", "CrA": "남쪽왕관자리", "CrB": "북쪽왕관자리", "Crv": "까마귀자리",
    "Crt": "컵자리", "Cru": "남십자자리", "Cyg": "백조자리", "Del": "돌고래자리",
    "Dor": "황새치자리", "Dra": "용자리", "Equ": "조랑말자리", "Eri": "에리다누스자리",
    "For": "화로자리", "Gem": "쌍둥이자리", "Gru": "두루미자리", "Her": "헤라클레스자리",
    "Hor": "시계자리", "Hya": "바다뱀자리", "Hyi": "물뱀자리", "Ind": "인디언자리",
    "Lac": "도마뱀자리", "Leo": "사자자리", "LMi": "작은사자자리", "Lep": "토끼자리",
    "Lib": "천칭자리", "Lup": "늑대자리", "Lyn": "살쾡이자리", "Lyr": "거문고자리",
    "Men": "테이블산자리", "Mic": "현미경자리", "Mon": "외뿔소자리", "Mus": "파리자리",
    "Nor": "직각자자리", "Oct": "팔분의자리", "Oph": "뱀주인자리", "Ori": "오리온자리",
    "Pav": "공작자리", "Peg": "페가수스자리", "Per": "페르세우스자리", "Phe": "봉황자리",
    "Pic": "그림자리", "Psc": "물고기자리", "PsA": "남쪽물고기자리", "Pup": "고물자리",
    "Pyx": "나침반자리", "Ret": "그물자리", "Sge": "화살자리", "Sgr": "궁수자리",
    "Sco": "전갈자리", "Scl": "조각가자리", "Sct": "방패자리", "Ser": "뱀자리",
    "Sex": "육분의자리", "Tau": "황소자리", "Tel": "망원경자리", "Tri": "삼각형자리",
    "TrA": "남쪽삼각형자리", "Tuc": "큰부리새자리", "UMa": "큰곰자리", "UMi": "작은곰자리",
    "Vel": "돛자리", "Vir": "처녀자리", "Vol": "날치자리", "Vul": "작은여우자리",
}

# 밝은 별의 한국어 이름 (HYG proper name → 한글). 모르면 영문 이름을 그대로 쓴다.
KO_STAR = {
    "Achernar": "아케르나르", "Acrux": "아크룩스", "Adhara": "아다라", "Albireo": "알비레오",
    "Alcor": "알코르", "Alcyone": "알키오네", "Aldebaran": "알데바란", "Alderamin": "알데라민",
    "Algenib": "알게니브", "Algieba": "알기에바", "Algol": "알골", "Alhena": "알헤나",
    "Alioth": "알리오스", "Alkaid": "알카이드", "Almach": "알마크", "Alnair": "알나이르",
    "Alnilam": "알닐람", "Alnitak": "알니탁", "Alphard": "알파르드", "Alphecca": "알페카",
    "Alpheratz": "알페라츠", "Alshain": "알샤인", "Altair": "알타이르", "Ankaa": "안카",
    "Antares": "안타레스", "Arcturus": "아르크투루스", "Arneb": "아르네브", "Ascella": "아스켈라",
    "Bellatrix": "벨라트릭스", "Betelgeuse": "베텔게우스", "Canopus": "카노푸스",
    "Capella": "카펠라", "Caph": "카프", "Castor": "카스토르", "Cursa": "쿠르사",
    "Dabih": "다비", "Deneb": "데네브", "Deneb Algedi": "데네브 알게디", "Denebola": "데네볼라",
    "Diphda": "디프다", "Dschubba": "드슈바", "Dubhe": "두베", "Electra": "엘렉트라",
    "Elnath": "엘나트", "Eltanin": "엘타닌", "Enif": "에니프", "Fomalhaut": "포말하우트",
    "Gacrux": "가크룩스", "Gienah": "기에나", "Hadar": "하다르", "Hamal": "하말",
    "Izar": "이자르", "Kochab": "코카브", "Kaus Australis": "카우스 오스트랄리스",
    "Lesath": "레사트", "Maia": "마이아", "Markab": "마르카브", "Megrez": "메그레즈",
    "Meissa": "메이사", "Menkalinan": "멘칼리난", "Menkar": "멘카르", "Menkent": "멘켄트",
    "Merak": "메라크", "Merope": "메로페", "Miaplacidus": "미아플라키두스", "Mimosa": "미모사",
    "Mintaka": "민타카", "Mirach": "미라크", "Mirfak": "미르파크", "Mirzam": "미르잠",
    "Mizar": "미자르", "Naos": "나오스", "Nunki": "눈키", "Peacock": "피콕",
    "Phecda": "페크다", "Pherkad": "페르카드", "Polaris": "폴라리스", "Pollux": "폴룩스",
    "Procyon": "프로키온", "Rasalgethi": "라스알게티", "Rasalhague": "라스알하게",
    "Rastaban": "라스타반", "Regulus": "레굴루스", "Rigel": "리겔",
    "Rigil Kentaurus": "리길 켄타우루스", "Ruchbah": "루크바", "Sadr": "사드르",
    "Saiph": "사이프", "Sargas": "사르가스", "Scheat": "셰아트", "Schedar": "셰다르",
    "Shaula": "샤울라", "Sheliak": "셸리아크", "Sirius": "시리우스", "Spica": "스피카",
    "Suhail": "수하일", "Sulafat": "술라파트", "Tarazed": "타라제드", "Taygeta": "타이게타",
    "Thuban": "투반", "Unukalhai": "우누칼하이", "Vega": "베가", "Vindemiatrix": "빈데미아트릭스",
    "Wezen": "웨젠", "Yildun": "일둔", "Zaurak": "자우라크", "Zosma": "조스마",
    "Zubenelgenubi": "주베넬게누비", "Zubeneschamali": "주베네슈말리", "Aludra": "알루드라",
    "Alnasl": "알나슬", "Alrescha": "알레샤", "Alsephina": "알세피나", "Aspidiske": "아스피디스케",
    "Atria": "아트리아", "Avior": "아비오르", "Sheratan": "셰라탄", "Mesarthim": "메사르팀",
    "Sadalsuud": "사달수드", "Sadalmelik": "사달멜릭", "Skat": "스카트", "Sadachbia": "사다크비아",
    "Albaldah": "알발다", "Algedi": "알게디", "Alkaphrah": "알카프라", "Alula Borealis": "알룰라 보레알리스",
    "Alula Australis": "알룰라 아우스트랄리스", "Cor Caroli": "코르 카롤리", "Muphrid": "무프리드",
    "Nekkar": "네카르", "Seginus": "세기누스", "Ras Elased Australis": "라스 엘라세드",
    "Chertan": "케르탄", "Aldhafera": "알다페라", "Subra": "수브라", "Alterf": "알테르프",
    "Rasalas": "라살라스", "Tania Australis": "타니아 아우스트랄리스",
    "Tania Borealis": "타니아 보레알리스", "Talitha": "탈리타", "Alkaphrah": "알카프라",
    "Wasat": "와사트", "Mebsuta": "멥수타", "Mekbuda": "멕부다", "Tejat": "테자트",
    "Propus": "프로푸스", "Alzirr": "알지르", "Kitalpha": "키탈파", "Sualocin": "수알로신",
    "Rotanev": "로타네브", "Deneb Algedi": "데네브 알게디", "Nashira": "나시라",
    "Dabih": "다비", "Alshat": "알샤트", "Homam": "호맘", "Matar": "마타르",
    "Sadalbari": "사달바리", "Salm": "살름", "Kerh": "케르", "Keid": "케이드",
    "Beid": "베이드", "Azha": "아자", "Zibal": "지발", "Rana": "라나",
    "Sceptrum": "스켑트룸", "Theemin": "테에민", "Cih": "치", "Ruchbah": "루크바",
    "Alpherg": "알퍼그", "Revati": "레바티", "Torcular": "토르쿨라",
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=str(HERE / "_data" / "catalog.json"))
    ap.add_argument("--data-dir", default=str(HERE / "_data"))
    args = ap.parse_args(argv)
    data_dir = pathlib.Path(args.data_dir)
    fetch(data_dir)
    out_path = pathlib.Path(args.out)
    rows = list(csv.DictReader(open(data_dir / "hygdata_v41.csv", encoding="utf-8")))
    best = {}
    for r in rows:
        if not r["hip"] or not r["mag"]:
            continue
        try:
            hip = int(float(r["hip"]))
            mag = float(r["mag"])
        except ValueError:
            continue
        if abs(mag) > 20:
            continue
        if hip not in best or mag < best[hip]["mag"]:
            best[hip] = {"hip": hip, "ra": float(r["ra"]) * 15.0, "dec": float(r["dec"]),
                         "mag": mag, "proper": (r.get("proper") or "").strip(),
                         "con": (r.get("con") or "").strip()}

    sky = json.load(open(data_dir / "stellarium_modern.json", encoding="utf-8"))
    cons = []
    line_hips = set()
    for c in sky["constellations"]:
        abbr = c["id"].split()[-1]
        segs = []
        for poly in c["lines"]:
            for a, b in zip(poly, poly[1:]):
                segs.append((int(a), int(b)))
                line_hips.add(int(a)); line_hips.add(int(b))
        cons.append({"id": abbr, "ko": KO_CONS.get(abbr, abbr), "en": c["common_name"]["native"],
                     "segs": segs})

    keep = {h for h, s in best.items() if s["mag"] <= MAG_LIMIT} | line_hips
    missing = sorted(line_hips - set(best))
    if missing:
        print("WARNING: line HIP 없음", missing[:10], len(missing))
        keep -= set(missing)

    hips = sorted(keep, key=lambda h: (best[h]["mag"], h))
    idx = {h: i for i, h in enumerate(hips)}

    names, name_of = [], {}
    for h in hips:
        s = best[h]
        p = s["proper"]
        if p and p[0].isalpha() and not p[0].isdigit() and p not in ("Sol",):
            ko = KO_STAR.get(p)
            label = ko if ko else p
            names.append(label)
            name_of[h] = len(names) - 1

    con_idx = {c["id"]: i for i, c in enumerate(cons)}
    stars = []
    for h in hips:
        s = best[h]
        stars.append([h, round(s["ra"], 3), round(s["dec"], 3), round(s["mag"], 2),
                      name_of.get(h, -1), con_idx.get(s["con"], -1)])

    out_cons = []
    for c in cons:
        segs = [[idx[a], idx[b]] for a, b in c["segs"] if a in idx and b in idx]
        # 별자리 중심 = 연결선 별들의 단위구 평균
        vs = [stars[i] for seg in segs for i in seg]
        xs = ys = zs = 0.0
        for st in vs:
            ra, dec = st[1], st[2]
            a, d = math.radians(ra), math.radians(dec)
            xs += math.cos(d) * math.cos(a); ys += math.cos(d) * math.sin(a); zs += math.sin(d)
        n = math.sqrt(xs * xs + ys * ys + zs * zs) or 1.0
        cra = math.degrees(math.atan2(ys, xs)) % 360
        cdec = math.degrees(math.asin(zs / n))
        out_cons.append({"id": c["id"], "ko": c["ko"], "en": c["en"],
                         "ra": round(cra, 2), "dec": round(cdec, 2), "segs": segs})

    cat = {
        "epoch": "J2000",
        "magLimit": MAG_LIMIT,
        "stars": stars,          # [hip, raDeg, decDeg, vmag, nameIndex, conIndex]
        "names": names,
        "cons": out_cons,        # {id, ko, en, ra, dec, segs:[[starIdx, starIdx]]}
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cat, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    stats = {
        "stars": len(stars), "stars_mag_le_limit": sum(1 for s in stars if s[3] <= MAG_LIMIT),
        "line_only_stars": len(line_hips - {h for h, s in best.items() if s["mag"] <= MAG_LIMIT}),
        "named_stars": len(names), "constellations": len(out_cons),
        "segments": sum(len(c["segs"]) for c in out_cons),
        "catalog_bytes": out_path.stat().st_size,
        "mag_range": [min(s[3] for s in stars), max(s[3] for s in stars)],
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("Ori segs", len([c for c in out_cons if c["id"] == "Ori"][0]["segs"]),
          "UMa segs", len([c for c in out_cons if c["id"] == "UMa"][0]["segs"]))


if __name__ == "__main__":
    main()
