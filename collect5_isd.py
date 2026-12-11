"""NOAA ISD de Madrid-Barajas (LEMD): todos los METAR, incluidos los de hh:30 (IEM solo guarda los de hh:00).

Salida: out/weather_madrid/isd_lemd.csv.gz con DATE (UTC), REPORT_TYPE, tmpc (grados C) y REM (recortado).
Registra en el log como viene el archivo para poder corregir el formato sin adivinar.
"""
import datetime as dt
import io
import re
import time

import numpy as np
import pandas as pd

import collect2 as C

STATION = "08221099999"   # Madrid-Barajas (USAF 082210, WBAN 99999)
START_YEAR = 2024
URLS = [
    "https://www.ncei.noaa.gov/data/global-hourly/access/{y}/" + STATION + ".csv",
    "https://www.ncei.noaa.gov/access/services/data/v1?dataset=global-hourly&stations=" + STATION
    + "&startDate={y}-01-01T00:00:00&endDate={y}-12-31T23:59:59&format=csv&includeStationName=false",
]
TEMP_RE = re.compile(r"\s(M?\d{2})/(M?\d{2})(?=\s|=|$)")   # grupo de temperatura/rocio del METAR crudo, p.ej. 12/03 o M02/M05


def _metar_temp(rem):
    m = TEMP_RE.search(" " + rem)
    if not m:
        return np.nan
    v = m.group(1)
    return -float(v[1:]) if v.startswith("M") else float(v)


def parse_isd(text, y):
    df = pd.read_csv(io.StringIO(text), dtype=str, low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    C.log(f"ISD {y}: {len(df)} filas | columnas {list(df.columns)[:30]}")
    if "DATE" not in df.columns:
        raise ValueError(f"sin columna DATE; inicio del texto: {text[:200]!r}")
    rem = df["REM"].fillna("") if "REM" in df.columns else pd.Series("", index=df.index)
    rtype = df["REPORT_TYPE"].fillna("").str.strip() if "REPORT_TYPE" in df.columns else pd.Series("", index=df.index)
    tmp = pd.Series(np.nan, index=df.index)
    if "TMP" in df.columns:
        tmp = pd.to_numeric(df["TMP"].fillna("").str.split(",").str[0], errors="coerce") / 10
        tmp = tmp.where(tmp.abs() < 90)
    raw = rem.map(_metar_temp)
    both = tmp.notna() & raw.notna()
    if both.any():
        C.log(f"ISD {y}: TMP vs grupo del METAR crudo: coinciden {(abs(tmp[both] - raw[both]) < 0.51).mean():.3f} de {int(both.sum())}")
    out = pd.DataFrame({"DATE": df["DATE"], "REPORT_TYPE": rtype, "tmpc": tmp.fillna(raw), "REM": rem.str.slice(0, 200)})
    dtu = pd.to_datetime(out["DATE"], utc=True, errors="coerce")
    C.log(f"ISD {y}: tipos {out['REPORT_TYPE'].value_counts().head(6).to_dict()} | con temperatura {int(out['tmpc'].notna().sum())} "
          f"| minutos de los METAR (FM-15): {dtu[out['REPORT_TYPE'] == 'FM-15'].dt.minute.value_counts().head(5).to_dict()}")
    return out


def job_isd(first=START_YEAR):
    parts = []
    for y in range(first, dt.datetime.now(dt.timezone.utc).year + 1):
        got = None
        for url in URLS:
            for i in range(3):
                try:
                    r = C.S.get(url.format(y=y), timeout=300)
                except Exception as e:  # noqa: BLE001
                    C.log(f"ISD {y} error {e}")
                    time.sleep(5 * (i + 1))
                    continue
                C.log(f"ISD {y}: HTTP {r.status_code} tipo={r.headers.get('content-type')} bytes={len(r.content)} url={url.format(y=y)[:110]}")
                if r.status_code == 200 and len(r.text) > 500:
                    try:
                        got = parse_isd(r.text, y)
                    except Exception as e:  # noqa: BLE001
                        C.log(f"ISD {y}: no pude leer ({e}); inicio: {r.text[:300]!r}")
                    break
                time.sleep(3 * (i + 1))
            if got is not None:
                break
        if got is not None:
            parts.append(got)
    if not parts:
        return pd.DataFrame(columns=["DATE", "REPORT_TYPE", "tmpc", "REM"])
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    t0 = time.time()
    o = C.out("weather_madrid")
    isd = job_isd()
    isd.to_csv(f"{o}/isd_lemd.csv.gz", index=False)
    C.log(f"ISD LISTO: {len(isd)} filas en {time.time() - t0:.0f}s")
