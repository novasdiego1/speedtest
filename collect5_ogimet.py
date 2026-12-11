"""METAR completos de LEMD (hh:00, hh:30 y SPECI) desde Ogimet, para saber la maxima observada exacta del dia.

Salida: out/weather_madrid/ogimet_lemd.csv.gz con valid (UTC), tipo, tmpc y raw. Registra el formato real en el log.
"""
import re
import time

import pandas as pd

import collect2 as C

UA = {"User-Agent": "Mozilla/5.0 (research script; low volume)"}
URL = "https://www.ogimet.com/cgi-bin/getmetar"
TEMP_RE = re.compile(r"\s(M?\d{2})/(M?\d{2})(?=\s|=|$)")
STAMP_RE = re.compile(r"^(\d{12})\b")
CSV_RE = re.compile(r"^LEMD,(\d{4}),(\d{2}),(\d{2}),(\d{2}),(\d{2}),(.*)$")
RANGES = [("20241001", "20241231"), ("20251001", "20251231"), ("20260801", None)]


def month_chunks(a, b):
    s = pd.Timestamp(a)
    e = pd.Timestamp(b) if b else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() + pd.Timedelta(days=1)
    while s < e:
        n = min(s + pd.Timedelta(days=15), e)
        yield s, n
        s = n


def parse(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = STAMP_RE.match(line)
        c = CSV_RE.match(line)
        if m:
            stamp, body = m.group(1), line[12:].strip()
        elif c:
            stamp, body = "".join(c.groups()[:5]), c.group(6)
        else:
            continue
        kind = "SPECI" if "SPECI" in body[:12] else "METAR"
        t = TEMP_RE.search(" " + body)
        tmp = (-float(t.group(1)[1:]) if t.group(1).startswith("M") else float(t.group(1))) if t else None
        rows.append((pd.Timestamp(stamp[:4] + "-" + stamp[4:6] + "-" + stamp[6:8] + " " + stamp[8:10] + ":" + stamp[10:12], tz="UTC"), kind, tmp, body[:160]))
    return rows


def main():
    o = C.out("weather_madrid")
    allrows = []
    for a, b in RANGES:
        for s, e in month_chunks(a, b):
            params = {"icao": "LEMD", "begin": s.strftime("%Y%m%d0000"), "end": (e - pd.Timedelta(minutes=1)).strftime("%Y%m%d%H%M")}
            txt = None
            for i in range(4):
                try:
                    r = C.S.get(URL, params=params, headers=UA, timeout=120)
                    C.log(f"OGIMET {params['begin']}-{params['end']}: HTTP {r.status_code} bytes={len(r.text)} inicio={r.text[:160]!r}")
                    if r.status_code == 200 and len(r.text) > 100 and "<html" not in r.text[:200].lower():
                        txt = r.text
                        break
                except Exception as ex:  # noqa: BLE001
                    C.log(f"OGIMET error {ex}")
                time.sleep(20 * (i + 1))
            if txt:
                rows = parse(txt)
                C.log(f"OGIMET {s:%Y-%m-%d}: {len(rows)} reportes parseados; ejemplo {rows[:1]}")
                allrows += rows
            time.sleep(8)
    df = pd.DataFrame(allrows, columns=["valid", "tipo", "tmpc", "raw"]).drop_duplicates(["valid", "tipo"]).sort_values("valid")
    df.to_csv(f"{o}/ogimet_lemd.csv.gz", index=False)
    C.log(f"OGIMET LISTO: {len(df)} reportes | minutos: {df['valid'].dt.minute.value_counts().head(5).to_dict() if len(df) else {}}")


if __name__ == "__main__":
    main()
