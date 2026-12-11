# -*- coding: utf-8 -*-
"""
=========================================================================
NOISE DESK BACKTEST v1 - NAS100 - ORB x Noise Area (Green Giraff3)
=========================================================================
QUE PRUEBA
  La estrategia "Noise Desk" del articulo (Opening Range Breakout + Noise Area),
  sobre tus velas de 1m de NAS100 de JForex4, con el mismo marco de rigor que v2.2.

  Paper 1 (ORB):   la 1a vela de 5m (09:30-09:35 NY) fija la direccion; stop en el
                   otro extremo de esa vela; target 10R.
  Paper 2 (noise): sigma(franja) = media de |close/open_dia - 1| de las ultimas 14
                   sesiones para esa franja de 5m.
                     banda sup = max(open_hoy, cierre_ayer) x (1 + VM x sigma)
                     banda inf = min(open_hoy, cierre_ayer) x (1 - VM x sigma)
                   Solo se actua en los checks de :00 y :30 (10:00 ... 15:30 NY).
                   Ruptura = la vela de 5m CIERRA fuera de la banda. Salida si en un
                   check posterior el cierre vuelve detras de max(banda, VWAP) (largos)
                   o min(banda, VWAP) (cortos).
  Reglas de la casa: filtro de costes (spread / 1R), override de momentum (ruptura
  contra la 1a vela: stop = el mas lejano entre banda y VWAP), breakeven a +3R,
  hasta 5 trades/dia, cierre forzoso 15:55 NY.

COMO SE EJECUTA (igual que v2.2: sin argumentos)
  Configura las constantes de abajo y ejecuta:   py noise_desk_backtest.py
  Necesita 'NAS100 1m.csv' (velas de 1 minuto; NO sirve el de 1H) en BASE_PATH o en
  BASE_PATH\\NAS100. Si existe 'NAS100 1m v2.csv' se empalma solo (test ciego).

LO QUE HEREDA DE v2.2
  . Mismo cargador de datos (Dukascopy/JForex4 EET -> UTC).
  . SPREAD modelado en bid/ask (el 1m es precio MEDIO; compra al ask = mid + S/2,
    venta al bid = mid - S/2; SL/TP son ordenes en precio y se activan con el bid o el
    ask). R = distancia REAL fill -> SL. Escenarios: referencia 0.0 | optimista 1.0 |
    pesimista 2.5 y sensibilidad de 0 a 5 pts con spread de equilibrio.
  . Empate SL/TP en la misma vela de 1m -> SL. Sin slippage por defecto
    (SL_SLIPPAGE_POINTS = 0; hay una tabla que mide cuanto pesa).
  . "Reality check" por bootstrap (max-t) sobre la FAMILIA de variantes: responde
    "cual es la probabilidad de que la MEJOR variante se vea asi solo por haber
    elegido entre 12?".
  . Test CIEGO: los trades posteriores a IN_SAMPLE_END_DATE se reportan aparte; las
    tablas principales NO los usan.
  . Chequeo de zona horaria (velas en 17:xx NY) y vista en USD con lote en floor.

LO NUEVO (propio de Noise Desk)
  . 12 variantes comparables: ORB solo, noise solo (con y sin stop duro), desk del
    video, sin breakeven, sin override, targets 3R/5R/sin target, otros VM.
  . RETRASO entre la senal y el fill (0-15 min): el articulo usa datos retrasados
    ~10 min y una notificacion al movil.
  . Tabla de SALIDAS y MFE: que % de trades llega de verdad a 3R / 5R / 10R.
  . Autotest del motor al arrancar (stop antes que target, gaps, breakeven, retraso,
    salida por ruido, spread): si alguien edita el motor y rompe algo, avisa.

VALIDACION: el autotest debe decir 12/12 OK, y el chequeo de zona horaria debe dar
'OK' (0% de velas en 17:xx NY) y salto de volatilidad a las 09:30 NY.
=========================================================================
"""
import os
import math
import warnings
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import pytz
from scipy import stats

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# CONFIGURACION
# ------------------------------------------------------------------------------
BASE_PATH = os.environ.get("NOISEDESK_BASE_PATH",
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
INSTRUMENT = "NAS100"
OUTPUT_DIR = os.environ.get("NOISEDESK_OUTPUT_DIR", BASE_PATH)

# ---- Sesion y reloj (todo en hora de Nueva York) ----------------------------
NY_OPEN_MIN = 9 * 60 + 30         # 09:30 NY en minutos desde medianoche
SESSION_MIN = 390                 # 09:30-15:59 -> 390 velas de 1m
N5 = 78                           # velas de 5m por sesion
CHECK_J = list(range(30, 361, 30))   # indice de 1m al que CIERRA la vela de 5m de cada
                                     # check: 30 -> 10:00 ... 360 -> 15:30 (12 checks)
TZ_NY = pytz.timezone("America/New_York")
TZ_UTC = pytz.utc
# Cierre forzoso en hora NY (la estrategia es de la sesion cash). En v2.2 era 15:55 de
# Ecuador (= 16:55 NY en verano): aqui NO se usa, porque Noise Desk se define 15:55 NY.
FORCED_CLOSE_MIN = 15 * 60 + 55   # se sale en el open de la vela de 1m de las 15:55 NY

# ---- Parametros base de la estrategia ---------------------------------------
VM = 1.0                          # multiplicador de la banda (el articulo prueba 1.0 y 1.5)
LOOKBACK = 14                     # sesiones para sigma
TARGET_R = 10.0                   # None = sin target
BE_R = 3.0                        # 0 = sin breakeven
OVERRIDE = True                   # ruptura contra la 1a vela tambien se opera
MAX_TRADES = 5                    # por dia, de a uno
FEE_CAP = 0.10                    # saltar si spread / 1R > esto (trades normales y ORB)
FEE_CAP_OVERRIDE = 0.20           # idem para override y noise
FLAT_PTS = 0.0                    # |close-open| <= esto en la 1a vela = vela plana
DELAY_MIN = 0                     # minutos entre la senal y el fill (variantes base)

# ---- Spread / slippage (mismo modelo y mismos escenarios que v2.2) ----------
# Spread = costo TOTAL de ida y vuelta en puntos de NAS100.
SPREAD_POINTS = {"referencia": 0.0, "optimista": 1.0, "pesimista": 2.5}
SPREAD_SENSITIVITY = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
# Slippage SOLO en stops (el TP es limit). 0 = sin slippage. Mira la tabla EJECUCION.
SL_SLIPPAGE_POINTS = 0.0
# Retrasos a comparar (minutos entre senal y fill), con el spread 'optimista'.
DELAY_SENSITIVITY = [0, 1, 2, 5, 10, 15]

# ---- Sizing (solo para la vista en USD) ------------------------------------
RISK_LEVELS_USD = [25.0, 12.5]    # riesgo MAXIMO por trade; lote en FLOOR
USD_PER_POINT_PER_LOT = 1.0       # AJUSTAR: $ por 1 punto con 1.00 lote
LOT_STEP = 0.01
MIN_LOT = 0.01
COMMISSION_USD_PER_LOT = 0.0      # NAS100: sin comision

# ---- Periodos ---------------------------------------------------------------
# Mismo inicio que v2.2 (muestras comparables entre estrategias). None = todo.
ANALYSIS_START_DATE = "2020-02-07"
# Hasta aqui = muestra con la que se comparan variantes. Despues = test ciego.
IN_SAMPLE_END_DATE = "2026-03-20"

# ---- Calendario y calidad de datos -----------------------------------------
EXCLUDE_NYSE_HOLIDAYS = True      # el CFD cotiza en festivos de EE.UU., el cash no
EXCLUDE_EARLY_CLOSES = True       # dia post-Thanksgiving, 24-dic, 3-jul (cash cierra 13:00)
MIN_COVERAGE = 0.95               # fraccion minima de las 390 velas de 1m de la sesion
MAX_OPEN_LAG_MIN = 2              # la 1a vela debe estar a <= 2 min de las 09:30
GAP_WARN_SHARE = 0.005
VWAP_MODE = "auto"                # auto | volume | equal  (volume = tick volume del CFD)

# ---- Bootstrap --------------------------------------------------------------
BOOT_REPS = 10000
BOOT_SEED = 2026
RESOLVED = ["win", "loss", "be", "salida_ruido", "cierre_forzoso"]


# ---- Variantes que se comparan (la FAMILIA del reality check) ---------------
# (id, nombre, overrides sobre los parametros base). La base de las comparaciones
# pareadas es VARIANT_BASE = el desk tal como sale en el video.
VARIANTS = [
    ("A", "ORB solo (paper 1) 10R",        dict(mode="orb", target_r=10.0, be_r=0.0)),
    ("B", "ORB solo sin target (EOD)",     dict(mode="orb", target_r=None, be_r=0.0)),
    ("C", "Noise solo, stop banda/VWAP",   dict(mode="noise", target_r=None, be_r=0.0)),
    ("D", "Noise solo SIN stop duro",      dict(mode="noise", target_r=None, be_r=0.0, hard_stop=False)),
    ("E", "DESK video (ov+BE3R+10R)",      dict(mode="desk")),
    ("F", "DESK sin breakeven",            dict(mode="desk", be_r=0.0)),
    ("G", "DESK sin override",             dict(mode="desk", override=False)),
    ("H", "DESK target 3R",                dict(mode="desk", target_r=3.0)),
    ("I", "DESK target 5R",                dict(mode="desk", target_r=5.0)),
    ("J", "DESK sin target",               dict(mode="desk", target_r=None)),
    ("K", "DESK VM 1.5",                   dict(mode="desk", vm=1.5)),
    ("L", "DESK VM 0.75",                  dict(mode="desk", vm=0.75)),
]
VARIANT_BASE = "E"


@dataclass(frozen=True)
class Cfg:
    mode: str = "desk"                  # desk | orb | noise
    vm: float = VM
    lookback: int = LOOKBACK
    target_r: Optional[float] = TARGET_R
    be_r: float = BE_R
    override: bool = OVERRIDE
    max_trades: int = MAX_TRADES
    fee_cap: float = FEE_CAP
    fee_cap_override: float = FEE_CAP_OVERRIDE
    delay: int = DELAY_MIN
    hard_stop: bool = True              # False = paper 2 puro (sin stop duro)
    flat_pts: float = FLAT_PTS


def make_cfg(**overrides) -> Cfg:
    return Cfg(**overrides)



# ------------------------------------------------------------------------------
# MODULO 1 - CARGA DE DATOS
# ------------------------------------------------------------------------------
def _parse_naive_dt(s: pd.Series) -> pd.Series:
    """Rapido con el formato Dukascopy; cae a 'mixed' si el formato es otro."""
    try:
        return pd.to_datetime(s, format="%Y.%m.%d %H:%M:%S")
    except (ValueError, TypeError):
        return pd.to_datetime(s, format="mixed")


def _eet_to_utc(s: pd.Series) -> pd.Series:
    return (s.dt.tz_localize("Europe/Athens", ambiguous="NaT",
                             nonexistent="shift_forward").dt.tz_convert("UTC"))


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.astype(str).str.strip()
    time_col = [c for c in df.columns if "Time" in c or "time" in c][0]
    rename = {time_col: "datetime", "Open": "open", "High": "high",
              "Low": "low", "Close": "close"}
    vol_cols = [c for c in df.columns if "olume" in c or "vol" in c.lower()]
    if vol_cols:
        rename[vol_cols[0]] = "volume"
    return df.rename(columns=rename)


def load_data(filepath: str, label: str = "") -> pd.DataFrame:
    tag = label or filepath.replace("\\", "/").split("/")[-1]
    print(f"  Cargando {tag}...")
    with open(filepath, "rb") as f:
        raw = f.read(4)
    is_mt5 = raw[:2] in (b"\xff\xfe", b"\xfe\xff")

    if is_mt5:
        df = pd.read_csv(filepath, encoding="utf-16", header=None,
                         names=["datetime", "open", "high", "low", "close", "volume", "x"])
        df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
        df["datetime"] = df["datetime"] - pd.Timedelta(hours=3)
        df["datetime"] = df["datetime"].dt.tz_localize("UTC")
        source = "MT5 UTC+3->UTC (OFFSET FIJO: ojo con el horario de invierno)"
    else:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            first_line = f.readline().strip()
        if ";" in first_line and "Time" in first_line:
            df = _standardize(pd.read_csv(filepath, sep=";", decimal=","))
            df["datetime"] = _eet_to_utc(_parse_naive_dt(df["datetime"]))
            df = df.dropna(subset=["datetime"])
            source = "Dukascopy EET->UTC"
        elif "," in first_line and "Time" in first_line:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            header_cols = [c.strip() for c in lines[0].strip().split(",")]
            n_cols = len(header_cols)
            first_data_tokens = lines[1].strip().split(",") if len(lines) > 1 else []
            if len(first_data_tokens) == 2 * n_cols - 1:
                # JForex4: coma de campo Y coma decimal -> reconstruir de a pares
                rows = []
                for line in lines[1:]:
                    line = line.strip()
                    if not line:
                        continue
                    tokens = line.split(",")
                    if len(tokens) != 2 * n_cols - 1:
                        continue
                    values = [f"{tokens[1 + 2 * i]}.{tokens[2 + 2 * i]}"
                              for i in range(n_cols - 1)]
                    rows.append([tokens[0]] + values)
                df = _standardize(pd.DataFrame(rows, columns=header_cols))
                for col in ["open", "high", "low", "close", "volume"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                source = "JForex4 EET (coma ambigua reconstruida) -> UTC"
            else:
                df = _standardize(pd.read_csv(filepath))
                source = "CSV generico EET (coma) -> UTC"
            df["datetime"] = _eet_to_utc(_parse_naive_dt(df["datetime"]))
            df = df.dropna(subset=["datetime"])
        else:
            df = pd.read_csv(filepath)
            df.columns = df.columns.str.lower().str.strip()
            time_col = next((c for c in df.columns if "time" in c or "date" in c),
                            df.columns[0])
            sample = str(df[time_col].iloc[0]).strip()
            if sample.lstrip("-").replace(".", "", 1).isdigit():
                df["datetime"] = pd.to_datetime(df[time_col].astype(float), unit="s", utc=True)
                df = df[df["datetime"].dt.year >= 1900]
            else:
                df["datetime"] = pd.to_datetime(df[time_col], utc=True)
            source = "TradingView UTC"

    df = df.set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    if not df.empty:
        min_dt, max_dt = df.index.min(), df.index.max()
        if min_dt.year < 2000 or max_dt.year > 2028:
            raise ValueError(
                f"Fechas fuera de rango en {filepath}: {min_dt} -> {max_dt}. "
                f"El formato del archivo no coincide con ninguno de los que reconoce "
                f"load_data(). Revisa las primeras lineas del archivo.")

    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            raise ValueError(f"Columna '{col}' no encontrada en {filepath}")
    if "volume" not in df.columns:
        print("    WARNING: sin columna 'volume' - usando proxy uniforme")
        df["volume"] = 1.0
    df = df[["open", "high", "low", "close", "volume"]].dropna().astype(float)
    print(f"    OK {len(df):,} velas | {df.index[0].date()} -> {df.index[-1].date()} [{source}]")
    return df


def _find_file(base_path: str, instrument: str, tf: str, v2: bool) -> Optional[str]:
    names = ([f"{instrument} {tf} v2.csv", f"{instrument}_{tf}_v2.csv"] if v2
             else [f"{instrument} {tf}.csv", f"{instrument}_{tf}.csv"])
    for d in (os.path.join(base_path, instrument), base_path):
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    return None


def load_data_combined(base_path: str, instrument: str, tf: str) -> pd.DataFrame:
    """Carga '{instrument} {tf}.csv' (o '{instrument}_{tf}.csv') y, si existe, lo
    empalma con la version 'v2'. En solapes se queda con la vela del v2."""
    base_file = _find_file(base_path, instrument, tf, v2=False)
    if base_file is None:
        raise FileNotFoundError(
            f"No encontre '{instrument} {tf}.csv' ni '{instrument}_{tf}.csv' en "
            f"{os.path.join(base_path, instrument)} ni en {base_path}")
    df = load_data(base_file, f"{instrument} {tf}")
    v2_file = _find_file(base_path, instrument, tf, v2=True)
    if v2_file is None:
        print(f"    (sin archivo v2 para {tf} - solo el historico original)")
        return df
    df2 = load_data(v2_file, f"{instrument} {tf} v2")
    combined = pd.concat([df, df2])
    n_dup = int(combined.index.duplicated(keep="last").sum())
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    print(f"    Empalmado {tf}: {len(df):,} + {len(df2):,} -> {len(combined):,} velas "
          f"({n_dup} solapadas, se uso v2)")
    return combined



# ------------------------------------------------------------------------------
# MODULO 2 - UTILIDADES DE TIEMPO (todo en nanosegundos UTC enteros)
# ------------------------------------------------------------------------------
def _local_to_utc_ns(tz, date, h: int, m: int) -> int:
    naive = datetime(date.year, date.month, date.day, h, m)
    return pd.Timestamp(tz.localize(naive, is_dst=None)).value


def index_ns(idx: pd.DatetimeIndex) -> np.ndarray:
    """Indice -> int64 en NANOSEGUNDOS UTC, sea cual sea la unidad interna de
    pandas (pandas >= 2/3 puede traer us o s en vez de ns)."""
    if hasattr(idx, "as_unit"):
        idx = idx.as_unit("ns")
    return idx.asi8


class Market:
    """Arrays numpy del 1m para slicing rapido por indice."""
    def __init__(self, m1: pd.DataFrame):
        self.ts = index_ns(m1.index)
        self.o = m1["open"].to_numpy()
        self.h = m1["high"].to_numpy()
        self.l = m1["low"].to_numpy()
        self.c = m1["close"].to_numpy()
        self.v = m1["volume"].to_numpy()


def check_session_gap(m1: pd.DataFrame) -> bool:
    """El CFD NAS100 tiene pausa diaria 17:00-18:00 NY: no deberia haber velas en
    la hora 17:xx NY. Si las hay, el horario de tus datos esta corrido (error
    silencioso tipico: offset de broker / DST) y TODO el backtest queda mal."""
    ny = m1.index.tz_convert(TZ_NY)
    wk = ny[ny.weekday < 5]
    share = float((wk.hour == 17).mean()) if len(wk) else 0.0
    status = "OK" if share <= GAP_WARN_SHARE else "REVISAR"
    print(f"  Chequeo de zona horaria (1): {share:.3%} de las velas caen en 17:xx NY "
          f"(esperado ~0%) -> {status}")
    if share > GAP_WARN_SHARE:
        print("  *** ADVERTENCIA: el horario de los datos 1m parece incorrecto. No confies "
              "en ningun resultado hasta corregirlo. ***")
    return share <= GAP_WARN_SHARE


def check_open_jump(m1: pd.DataFrame) -> bool:
    """Segundo chequeo, propio de Noise Desk: el SALTO de volatilidad (minuto con mayor aumento
    del rango medio respecto al minuto anterior) dentro de la ventana 09:00-09:59 NY debe caer
    a las 09:30 (apertura del cash), en invierno, en verano y en cada mes. Se mira solo esa
    ventana porque las publicaciones de datos de las 08:30 NY pueden dar un salto mayor que el
    de las 09:30 sin que haya ningun problema de horario. Si el salto cae en otro minuto, la
    hora esta corrida (o su DST no coincide con el de NY). El chequeo (1) (pausa 17:xx NY)
    es el test mas estricto del horario; este lo complementa."""
    ny = m1.index.tz_convert(TZ_NY)
    d = pd.DataFrame({"mod": np.asarray(ny.hour * 60 + ny.minute),
                      "rng": ((m1["high"] - m1["low"]) / m1["close"]).to_numpy(),
                      "m": np.asarray(ny.month), "wd": np.asarray(ny.weekday)})
    d = d[(d["wd"] < 5) & (d["mod"] >= 480) & (d["mod"] < 660)]

    def onset(sub: pd.DataFrame):
        full = sub.groupby("mod")["rng"].mean().reindex(range(480, 660))
        if full.isna().all():
            return None
        ratio = full / full.shift(1)
        win = ratio.loc[540:599]
        return int(win.idxmax()), float(win.max()), float(ratio.loc[510])

    ok = True
    for name, months in (("invierno (dic-feb)", [12, 1, 2]), ("verano (jun-ago)", [6, 7, 8])):
        r = onset(d[d["m"].isin(months)])
        if r is None:
            continue
        good = r[0] == NY_OPEN_MIN
        ok &= good
        print(f"  Chequeo de zona horaria (2): {name:19s} salto en 09:00-10:00 a las {r[0] // 60:02d}:{r[0] % 60:02d} NY "
              f"(x{r[1]:.1f}) | salto 08:30 (datos macro) x{r[2]:.1f} -> {'OK' if good else 'REVISAR (esperado 09:30)'}")
    bad = []
    for mo in range(1, 13):
        r = onset(d[d["m"] == mo])
        if r is not None and r[0] != NY_OPEN_MIN:
            bad.append(mo)
    print(f"  Chequeo de zona horaria (2): meses cuyo salto 09:00-10:00 NO cae en 09:30: "
          f"{bad if bad else 'ninguno'}")
    if not ok or bad:
        print("  *** ADVERTENCIA: el salto no cae a las 09:30 NY en todos los meses. Si el chequeo (1) dio OK, "
              "puede ser ruido; si ambos fallan, las bandas, la 1a vela y los checks quedan desplazados. ***")
    return ok and not bad


# ------------------------------------------------------------------------------
# MODULO 3 - CALENDARIO NYSE Y SESIONES
# ------------------------------------------------------------------------------
def nyse_holidays(y0: int, y1: int) -> set:
    from datetime import date
    from pandas.tseries.holiday import (AbstractHolidayCalendar, Holiday, GoodFriday,
                                        USLaborDay, USMartinLutherKingJr, USMemorialDay,
                                        USPresidentsDay, USThanksgivingDay,
                                        nearest_workday, sunday_to_monday)

    class _Cal(AbstractHolidayCalendar):
        rules = [
            Holiday("NewYear", month=1, day=1, observance=sunday_to_monday),
            USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
            Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01",
                    observance=nearest_workday),
            Holiday("July4", month=7, day=4, observance=nearest_workday),
            USLaborDay, USThanksgivingDay,
            Holiday("Christmas", month=12, day=25, observance=nearest_workday),
        ]

    h = {pd.Timestamp(x).date() for x in _Cal().holidays(
        pd.Timestamp(year=y0, month=1, day=1) - pd.Timedelta(days=5),
        pd.Timestamp(year=y1, month=12, day=31) + pd.Timedelta(days=5))}
    h.add(date(2025, 1, 9))     # dia de luto nacional: NYSE cerrada
    return h


def early_closes(y0: int, y1: int) -> set:
    from datetime import date, timedelta
    out = set()
    for y in range(y0, y1 + 1):
        nov1 = date(y, 11, 1)
        first_thu = 1 + (3 - nov1.weekday()) % 7
        out.add(date(y, 11, first_thu + 21) + timedelta(days=1))   # post-Thanksgiving
        for mo, dy in ((12, 24), (7, 3)):
            t = date(y, mo, dy)
            if t.weekday() < 5:
                out.add(t)
    return out


def get_trading_dates(m1: pd.DataFrame) -> list:
    ny_dates = pd.unique(m1.index.tz_convert(TZ_NY).date)
    start = pd.Timestamp(ANALYSIS_START_DATE).date() if ANALYSIS_START_DATE else None
    return sorted(d for d in ny_dates if d.weekday() < 5 and (start is None or d >= start))


@dataclass
class Session:
    date: object
    p_start_ns: int        # 09:30 NY de ese dia, en ns UTC
    o: list                # 390 velas de 1m (precio MEDIO)
    h: list
    l: list
    c5: list               # cierre de cada vela de 5m (78)
    vwap5: list            # VWAP acumulado al cierre de cada vela de 5m
    absmv: np.ndarray      # |c5 / open_dia - 1|
    day_open: float
    prev_close: float
    or_hi: float           # maximo / minimo de la 1a vela de 5m
    or_lo: float
    f_open: float
    f_close: float


def make_session(date, p_start_ns, o, hi, lo, c, v, prev_close, use_vol) -> Session:
    """o, hi, lo, c, v: arrays de 390 velas de 1m ya sin huecos."""
    h5 = hi.reshape(N5, 5).max(axis=1)
    l5 = lo.reshape(N5, 5).min(axis=1)
    c5 = c[4::5]
    v5 = v.reshape(N5, 5).sum(axis=1)
    tp = (h5 + l5 + c5) / 3.0
    w = v5 if use_vol else np.ones(N5)
    with np.errstate(invalid="ignore", divide="ignore"):
        vw = np.cumsum(tp * w) / np.cumsum(w)
    vw = np.where(np.isfinite(vw), vw, np.cumsum(tp) / np.arange(1, N5 + 1))
    day_open = float(o[0])
    return Session(date, int(p_start_ns), o.tolist(), hi.tolist(), lo.tolist(), c5.tolist(),
                   vw.tolist(), np.abs(c5 / day_open - 1.0), day_open, prev_close,
                   float(hi[:5].max()), float(lo[:5].min()), float(o[0]), float(c[4]))


def build_sessions(m: Market, dates: list, cnt: dict):
    """Una Session por dia de cash valido. Los huecos de 1m se rellenan con el cierre
    anterior. prev_close = ultimo cierre de la sesion valida anterior."""
    ns_min = 60 * 10 ** 9
    if VWAP_MODE == "auto":
        use_vol = float((m.v > 0).mean()) > 0.5
    else:
        use_vol = VWAP_MODE == "volume"
    hol = nyse_holidays(dates[0].year, dates[-1].year) if EXCLUDE_NYSE_HOLIDAYS else set()
    early = early_closes(dates[0].year, dates[-1].year) if EXCLUDE_EARLY_CLOSES else set()
    min_bars = math.ceil(MIN_COVERAGE * SESSION_MIN)
    last_needed = FORCED_CLOSE_MIN - NY_OPEN_MIN
    sessions, prev_close = [], float("nan")
    for d in dates:
        cnt["dias"] += 1
        if d in hol:
            cnt["festivo"] += 1
            continue
        if d in early:
            cnt["cierre_anticipado"] += 1
            continue
        p0 = _local_to_utc_ns(TZ_NY, d, 9, 30)
        i0 = int(np.searchsorted(m.ts, p0, side="left"))
        i1 = int(np.searchsorted(m.ts, p0 + SESSION_MIN * ns_min, side="left"))
        if (i1 - i0 < min_bars or m.ts[i0] - p0 > MAX_OPEN_LAG_MIN * ns_min
                or m.ts[i1 - 1] < p0 + last_needed * ns_min):
            cnt["cobertura"] += 1
            continue
        off = ((m.ts[i0:i1] - p0) // ns_min).astype(np.int64)
        c = np.full(SESSION_MIN, np.nan); c[off] = m.c[i0:i1]
        c = pd.Series(c).ffill().bfill().to_numpy()
        o = np.full(SESSION_MIN, np.nan); o[off] = m.o[i0:i1]; o = np.where(np.isnan(o), c, o)
        hi = np.full(SESSION_MIN, np.nan); hi[off] = m.h[i0:i1]; hi = np.where(np.isnan(hi), c, hi)
        lo = np.full(SESSION_MIN, np.nan); lo[off] = m.l[i0:i1]; lo = np.where(np.isnan(lo), c, lo)
        v = np.zeros(SESSION_MIN); v[off] = m.v[i0:i1]
        sessions.append(make_session(d, p0, o, hi, lo, c, v, prev_close, use_vol))
        prev_close = float(c[-1])
    cnt["validas"] = len(sessions)
    cnt["vwap_volumen"] = use_vol
    return sessions


def noise_sigma(sessions: list, lookback: int) -> np.ndarray:
    """sigma[s, k] = media de |c5/open - 1| de las `lookback` sesiones ANTERIORES a s."""
    M = np.vstack([s.absmv for s in sessions])
    return pd.DataFrame(M).rolling(lookback, min_periods=lookback).mean().shift(1).to_numpy()


def bias_of(s: Session, flat_pts: float) -> int:
    d = s.f_close - s.f_open
    return 1 if d > flat_pts else (-1 if d < -flat_pts else 0)


# ------------------------------------------------------------------------------
# MODULO 4 - EJECUCION CON SPREAD (bid/ask) Y MOTOR DE LA ESTRATEGIA
# ------------------------------------------------------------------------------
def simulate(s: Session, cfg: Cfg, d: int, j_sig: int, stop0: float, kind: str,
             upper, lower, S: float, slip: Optional[float] = None) -> Optional[dict]:
    """Simula UN trade sobre las velas de 1m (precio MEDIO). Mitad del spread por lado,
    igual que v2.2:
         COMPRA: entra al ask (open + S/2); SL/TP se activan con el BID
                 (mid <= SL + S/2 ; mid >= TP + S/2); sale al bid en el cierre.
         VENTA : entra al bid (open - S/2); SL/TP se activan con el ASK
                 (mid >= SL - S/2 ; mid <= TP - S/2); sale al ask en el cierre.
       R = distancia REAL fill -> SL;  TP = fill +/- target x R.
       Empate SL/TP en la misma vela -> SL. Gap a traves del SL -> se llena en la
       apertura. j_sig = indice de 1m en que se conoce la senal (cierre de la vela de
       5m); el fill ocurre en el open de la vela j_sig + retraso."""
    slip = SL_SLIPPAGE_POINTS if slip is None else slip
    half = S / 2.0
    j_eod = FORCED_CLOSE_MIN - NY_OPEN_MIN
    j0 = j_sig + cfg.delay
    if j0 >= j_eod:
        return None
    o, hi, lo = s.o, s.h, s.l
    buy = d == 1
    fill = o[j0] + half if buy else o[j0] - half
    R = (fill - stop0) if buy else (stop0 - fill)
    if R <= 0:                                   # con retraso el precio ya paso el stop
        return None
    tp = None
    if cfg.target_r:
        tp = fill + cfg.target_r * R if buy else fill - cfg.target_r * R
    sl, armed, pend, mfe, sl_pen = stop0, False, None, 0.0, float("nan")
    j = j0
    while True:
        if j >= j_eod:                           # cierre forzoso 15:55 NY
            exit_px = o[j] - half if buy else o[j] + half
            outcome = "cierre_forzoso"
            break
        # salida por ruido (paper 2): solo en los checks, nunca en la vela de entrada
        if upper is not None and pend is None and j > j0 and j % 30 == 0 and 30 <= j <= 360:
            k = j // 5 - 1
            if buy:
                hit = s.c5[k] < max(upper[k], s.vwap5[k])
            else:
                hit = s.c5[k] > min(lower[k], s.vwap5[k])
            if hit:
                pend = j + cfg.delay
        if pend is not None and j >= pend:
            exit_px = o[j] - half if buy else o[j] + half
            outcome = "salida_ruido"
            break
        if cfg.hard_stop:                        # el SL va ANTES que el TP en la misma vela
            if buy and lo[j] <= sl + half:
                exit_px = min(o[j] - half, sl - slip)
                outcome = "be" if armed else "loss"
                sl_pen = max((sl + half) - lo[j], 0.0)
                break
            if (not buy) and hi[j] >= sl - half:
                exit_px = max(o[j] + half, sl + slip)
                outcome = "be" if armed else "loss"
                sl_pen = max(hi[j] - (sl - half), 0.0)
                break
        fav = (hi[j] - half - fill) if buy else (fill - (lo[j] + half))
        if fav / R > mfe:
            mfe = fav / R
        if tp is not None:
            if buy and hi[j] >= tp + half:
                exit_px, outcome = max(tp, o[j] - half), "win"
                break
            if (not buy) and lo[j] <= tp - half:
                exit_px, outcome = min(tp, o[j] + half), "win"
                break
        if cfg.be_r > 0 and cfg.hard_stop and not armed and fav >= cfg.be_r * R:
            armed, sl = True, fill               # breakeven: efectivo desde la vela siguiente
        j += 1
    pnl_r = (exit_px - fill) / R if buy else (fill - exit_px) / R
    ns_min = 60 * 10 ** 9
    return {"date": s.date, "direction": "buy" if buy else "sell", "kind": kind,
            "entry_ns": s.p_start_ns + j0 * ns_min, "exit_ns": s.p_start_ns + j * ns_min,
            "entry_mid": float(o[j0]), "entry_fill": float(fill), "sl": float(stop0),
            "tp": float(tp) if tp is not None else float("nan"), "risk": float(R),
            "outcome": outcome, "pnl_r": float(pnl_r), "mfe_r": float(mfe),
            "sl_pen": sl_pen, "j_exit": j}


def run_variant(sessions: list, sigma: np.ndarray, cfg: Cfg, S: float) -> list:
    """Recorre todos los dias para UNA variante y UN spread."""
    rows = []
    for si, s in enumerate(sessions):
        if cfg.mode == "orb":
            d = bias_of(s, cfg.flat_pts)
            if d == 0:
                continue
            stop0 = s.or_lo if d == 1 else s.or_hi
            risk_sig = abs(s.c5[0] - stop0)
            if risk_sig <= 0 or S / risk_sig > cfg.fee_cap:
                continue
            t = simulate(s, cfg, d, 5, stop0, "orb", None, None, S)
            if t:
                rows.append(t)
            continue

        sg = sigma[si]
        if np.isnan(sg[0]):
            continue                              # calentamiento: primeras `lookback` sesiones
        ref_hi = s.day_open if np.isnan(s.prev_close) else max(s.day_open, s.prev_close)
        ref_lo = s.day_open if np.isnan(s.prev_close) else min(s.day_open, s.prev_close)
        upper = (ref_hi * (1.0 + cfg.vm * sg)).tolist()
        lower = (ref_lo * (1.0 - cfg.vm * sg)).tolist()
        b = bias_of(s, cfg.flat_pts)
        n, free = 0, -1
        for jc in CHECK_J:
            if n >= cfg.max_trades:
                break
            if jc <= free:                        # todavia hay trade abierto en este check
                continue
            k = jc // 5 - 1
            px = s.c5[k]
            up, dn = px > upper[k], px < lower[k]
            if not (up or dn):
                continue
            d = 1 if up else -1
            if cfg.mode == "noise":
                kind = "noise"
            elif b == d:
                kind = "agree"
            elif cfg.override:
                kind = "override"
            else:
                continue
            if kind == "agree":
                stop0, cap = (s.or_lo if d == 1 else s.or_hi), cfg.fee_cap
            else:
                stop0 = min(upper[k], s.vwap5[k]) if d == 1 else max(lower[k], s.vwap5[k])
                cap = cfg.fee_cap_override
            risk_sig = abs(px - stop0)
            if risk_sig <= 0 or S / risk_sig > cap:
                continue
            t = simulate(s, cfg, d, jc, stop0, kind, upper, lower, S)
            if t is None:
                continue
            rows.append(t)
            n += 1
            free = t["j_exit"]
    return rows


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["entry_ts"] = pd.to_datetime(df["entry_ns"], unit="ns", utc=True)
    df["exit_ts"] = pd.to_datetime(df["exit_ns"], unit="ns", utc=True)
    df["duration_hours"] = (df["exit_ns"] - df["entry_ns"]) / 3.6e12
    df["year"] = [d.year for d in df["date"]]
    return df.drop(columns=["entry_ns", "exit_ns", "j_exit"])


def run_backtest(sessions: list) -> pd.DataFrame:
    spreads = sorted(set(SPREAD_SENSITIVITY) | set(SPREAD_POINTS.values()))
    print(f"\n  Simulando {len(sessions)} sesiones x {len(VARIANTS)} variantes x "
          f"{len(spreads)} spreads...")
    sig_cache, recs = {}, []
    for vi, (vid, vname, ov) in enumerate(VARIANTS, 1):
        cfg = make_cfg(**ov)
        if cfg.lookback not in sig_cache:
            sig_cache[cfg.lookback] = noise_sigma(sessions, cfg.lookback)
        n0 = len(recs)
        for S in spreads:
            rows = run_variant(sessions, sig_cache[cfg.lookback], cfg, S)
            for r in rows:
                r["variant"], r["spread"] = vid, S
            recs.extend(rows)
        print(f"    [{vi}/{len(VARIANTS)}] {vid} {vname}: {len(recs) - n0:,} trades "
              f"(todos los spreads)")
    return _finalize(pd.DataFrame(recs))


def run_delay(sessions: list) -> pd.DataFrame:
    S = SPREAD_POINTS.get("optimista", 1.0)
    base_ov = dict(next(ov for vid, _, ov in VARIANTS if vid == VARIANT_BASE))
    print(f"\n  Sensibilidad al retraso (variante {VARIANT_BASE}, spread {S:g} pts): {DELAY_SENSITIVITY} min")
    rows, sigma = [], noise_sigma(sessions, make_cfg(**base_ov).lookback)
    for dly in DELAY_SENSITIVITY:
        cfg = make_cfg(**{**base_ov, "delay": dly})
        for r in run_variant(sessions, sigma, cfg, S):
            r["delay"] = dly
            rows.append(r)
    return _finalize(pd.DataFrame(rows))


# ------------------------------------------------------------------------------
# AUTOTEST DEL MOTOR (casos fabricados a mano; si alguien edita simulate() y rompe
# una regla, esto lo detecta antes de generar numeros enganosos)
# ------------------------------------------------------------------------------
def self_test() -> None:
    def mk(patch=None, base: float = 100.0) -> Session:
        o = np.full(SESSION_MIN, base)
        hi, lo, c = o.copy(), o.copy(), o.copy()
        if patch:
            patch(o, hi, lo, c)
        return make_session(datetime(2024, 1, 2).date(), 0, o, hi, lo, c,
                            np.ones(SESSION_MIN), base, True)

    def flat_from(i, price):
        def f(o, hi, lo, c):
            o[i:] = hi[i:] = lo[i:] = c[i:] = price
        return f

    def both(*fs):
        def f(o, hi, lo, c):
            for g in fs:
                g(o, hi, lo, c)
        return f

    def setv(arr_name, idx, val):
        def f(o, hi, lo, c):
            {"o": o, "h": hi, "l": lo, "c": c}[arr_name][idx] = val
        return f

    base = make_cfg(target_r=3.0, be_r=0.0)
    be = make_cfg(target_r=10.0, be_r=3.0)
    nt = make_cfg(target_r=None, be_r=0.0)
    ok = lambda a, b, tol=1e-6: abs(a - b) < tol
    res = []

    r = simulate(mk(setv("h", 50, 131)), base, 1, 30, 90.0, "agree", None, None, 0.0, 0.0)
    res.append(("1 target 3R largo", r["outcome"] == "win" and ok(r["pnl_r"], 3.0)))
    r = simulate(mk(both(setv("h", 50, 131), setv("l", 50, 89))), base, 1, 30, 90.0, "agree", None, None, 0.0, 0.0)
    res.append(("2 SL y TP en la misma vela -> SL", r["outcome"] == "loss" and ok(r["pnl_r"], -1.0)))
    r = simulate(mk(both(setv("o", 50, 85), setv("h", 50, 85), setv("l", 50, 84.9), setv("c", 50, 85))),
                 base, 1, 30, 90.0, "agree", None, None, 0.0, 0.0)
    res.append(("3 gap a traves del SL (llena en 85)", r["outcome"] == "loss" and ok(r["pnl_r"], -1.5)))
    r = simulate(mk(both(setv("h", 40, 130.5), flat_from(41, 105.0), setv("l", 60, 99.0))),
                 be, 1, 30, 90.0, "agree", None, None, 0.0, 0.0)
    res.append(("4 breakeven a +3R luego vuelve", r["outcome"] == "be" and ok(r["pnl_r"], 0.0)))
    r = simulate(mk(both(setv("h", 40, 120.0), flat_from(41, 105.0), setv("l", 60, 89.0))),
                 be, 1, 30, 90.0, "agree", None, None, 0.0, 0.0)
    res.append(("5 solo +2R: BE NO se arma, sale por SL", r["outcome"] == "loss" and ok(r["pnl_r"], -1.0)))
    r = simulate(mk(setv("l", 50, 69)), base, -1, 30, 110.0, "agree", None, None, 0.0, 0.0)
    res.append(("6 target 3R corto", r["outcome"] == "win" and ok(r["pnl_r"], 3.0)))
    r = simulate(mk(flat_from(35, 105.0)), make_cfg(target_r=3.0, be_r=0.0, delay=5), 1, 30, 90.0,
                 "agree", None, None, 0.0, 0.0)
    res.append(("7 retraso: fill 105, R 15 recalculado",
                r is not None and ok(r["entry_fill"], 105.0) and ok(r["risk"], 15.0)
                and r["outcome"] == "cierre_forzoso"))
    r = simulate(mk(flat_from(35, 85.0)), make_cfg(target_r=3.0, be_r=0.0, delay=5), 1, 30, 90.0,
                 "agree", None, None, 0.0, 0.0)
    res.append(("8 retraso: fill mas alla del SL -> sin trade", r is None))
    r = simulate(mk(flat_from(55, 95.0)), nt, 1, 30, 80.0, "agree", [98.0] * N5, [80.0] * N5, 0.0, 0.0)
    res.append(("9 salida por ruido en el check de las 11:00",
                r["outcome"] == "salida_ruido" and r["j_exit"] == 60 and ok(r["pnl_r"], -0.25)))
    r = simulate(mk(), nt, 1, 30, 80.0, "agree", None, None, 0.0, 0.0)
    res.append(("10 cierre forzoso 15:55 NY", r["outcome"] == "cierre_forzoso"
                and r["j_exit"] == FORCED_CLOSE_MIN - NY_OPEN_MIN))
    r = simulate(mk(setv("h", 50, 135.1)), base, 1, 30, 90.0, "agree", None, None, 2.0, 0.0)
    res.append(("11 spread 2: compra al ask, R=11, TP al bid",
                ok(r["entry_fill"], 101.0) and ok(r["risk"], 11.0) and r["outcome"] == "win"
                and ok(r["pnl_r"], 3.0)))
    r = simulate(mk(setv("h", 50, 109.0)), base, -1, 30, 110.0, "agree", None, None, 2.0, 0.0)
    res.append(("12 spread 2: venta al bid, SL activado por el ask",
                ok(r["entry_fill"], 99.0) and ok(r["risk"], 11.0) and r["outcome"] == "loss"
                and ok(r["pnl_r"], -1.0)))
    n_ok = sum(1 for _, v in res if v)
    print(f"\n  Autotest del motor: {n_ok}/{len(res)} OK")
    for name, v in res:
        if not v:
            print(f"    FALLA: {name}")
    if n_ok != len(res):
        raise RuntimeError("El autotest del motor fallo: no se generan resultados.")


# ------------------------------------------------------------------------------
# MODULO 5 - SIZING (FLOOR) Y ESTADISTICA (misma maquinaria que v2.2)
# ------------------------------------------------------------------------------
def apply_sizing(tr: pd.DataFrame, risk_usd: float) -> pd.DataFrame:
    """Lote = floor(riesgo / (R en puntos x $/punto)). Si < MIN_LOT, el trade se
    omite (no se puede respetar el riesgo maximo). 'risk' ya incluye el spread."""
    out = tr.copy()
    risk_pts = out["risk"].to_numpy()
    raw = risk_usd / (risk_pts * USD_PER_POINT_PER_LOT)
    lots = np.round(np.floor(raw / LOT_STEP + 1e-9) * LOT_STEP, 6)
    skipped = lots < MIN_LOT - 1e-12
    lots = np.where(skipped, np.nan, lots)
    actual = lots * risk_pts * USD_PER_POINT_PER_LOT
    comm = lots * COMMISSION_USD_PER_LOT
    out["lot_size"], out["actual_risk_usd"], out["skipped"] = lots, actual, skipped
    out["pnl_usd_net"] = out["pnl_r"].to_numpy() * actual - comm
    return out


def max_drawdown(x: np.ndarray) -> float:
    eq = np.concatenate([[0.0], np.cumsum(x)])
    return float((np.maximum.accumulate(eq) - eq).max())


def stats_block(pnl: np.ndarray) -> Optional[dict]:
    n = len(pnl)
    if n < 5:
        return None
    ev = float(pnl.mean())
    se = float(pnl.std(ddof=1) / math.sqrt(n))
    ci = stats.t.interval(0.95, df=n - 1, loc=ev, scale=se) if se > 0 else (ev, ev)
    gl = float(-pnl[pnl < 0].sum())
    return {"n": n, "wr": float((pnl > 0).mean()), "ev": ev, "ci": ci,
            "pf": float(pnl[pnl > 0].sum()) / gl if gl > 0 else float("inf"),
            "tot_r": float(pnl.sum()), "maxdd_r": max_drawdown(pnl)}


def daily_series(g: pd.DataFrame, dates: list) -> pd.Series:
    return g.groupby("date")["pnl_r"].sum().reindex(dates).fillna(0.0)


def reality_check(D: np.ndarray, reps: int = BOOT_REPS, chunk: int = 500):
    """White-style reality check: bootstrap de dias con cada columna centrada en 0.
    Devuelve (t observados, p de que el MAXIMO t sea tan alto por azar)."""
    rng = np.random.default_rng(BOOT_SEED)
    n = D.shape[0]
    obs = D.mean(0) / (D.std(0, ddof=1) / math.sqrt(n))
    Dc = D - D.mean(0)
    D2 = Dc ** 2
    mx = []
    for _ in range(max(reps // chunk, 1)):
        cnt = rng.multinomial(n, np.full(n, 1.0 / n), size=chunk).astype(np.float64)
        mu = cnt @ Dc / n
        v = (cnt @ D2 / n - mu ** 2) * n / (n - 1)
        mx.append((mu / np.sqrt(np.maximum(v, 1e-18) / n)).max(1))
    mx = np.concatenate(mx)
    return obs, float((mx >= obs.max()).mean())


def sec(title: str) -> None:
    print(f"\n {'-' * 104}\n {title}\n {'-' * 104}")


VNAME = {vid: name for vid, name, _ in VARIANTS}


# ------------------------------------------------------------------------------
# MODULO 6 - REPORTES
# ------------------------------------------------------------------------------
def report_data_quality(cnt: dict, sessions: list) -> None:
    sec("CALIDAD DE DATOS Y DIAS DE LA ESTRATEGIA")
    d = max(cnt["dias"], 1)
    print(f"   Dias candidatos: {cnt['dias']} | festivos NYSE: {cnt['festivo']} | cierres anticipados: "
          f"{cnt['cierre_anticipado']} | sin cobertura 1m suficiente: {cnt['cobertura']} "
          f"({cnt['cobertura'] / d:.1%}) | sesiones validas: {cnt['validas']}")
    print(f"   Calentamiento de sigma: las primeras {LOOKBACK} sesiones no operan. VWAP ponderado por: "
          f"{'volumen (tick volume del CFD)' if cnt['vwap_volumen'] else 'igual peso (TWAP)'}")
    rng = np.array([s.or_hi - s.or_lo for s in sessions])
    bias = np.array([bias_of(s, FLAT_PTS) for s in sessions])
    print(f"   1a vela de 5m: rango medio {rng.mean():.1f} pts (mediana {np.median(rng):.1f}) | "
          f"verde {np.mean(bias == 1):.1%} | roja {np.mean(bias == -1):.1%} | plana {np.mean(bias == 0):.1%}")
    sg = noise_sigma(sessions, LOOKBACK)
    n = up = dn = both_ = 0
    for si, s in enumerate(sessions):
        if np.isnan(sg[si][0]):
            continue
        ref_hi = s.day_open if np.isnan(s.prev_close) else max(s.day_open, s.prev_close)
        ref_lo = s.day_open if np.isnan(s.prev_close) else min(s.day_open, s.prev_close)
        ks = [jc // 5 - 1 for jc in CHECK_J]
        px = np.array([s.c5[k] for k in ks])
        u = bool((px > ref_hi * (1 + VM * sg[si][ks])).any())
        l = bool((px < ref_lo * (1 - VM * sg[si][ks])).any())
        n += 1; up += u and not l; dn += l and not u; both_ += u and l
    print(f"   Dias con ALGUN cierre fuera de la banda en un check (VM {VM:g}): "
          f"{(up + dn + both_) / n:.1%} (solo arriba {up / n:.1%} | solo abajo {dn / n:.1%} | "
          f"ambos lados {both_ / n:.1%})")


def report_main(closed: pd.DataFrame, dates_is: list) -> list:
    rows_out = []
    for name, S in SPREAD_POINTS.items():
        sec(f"SPREAD {name.upper()} = {S:g} pts (costo ida y vuelta) | {len(dates_is)} dias | "
            f"familia = {len(VARIANTS)} variantes")
        D, rows = {}, []
        for vid, vname, _ in VARIANTS:
            g = closed[(closed["spread"] == S) & (closed["variant"] == vid)]
            sb = stats_block(g["pnl_r"].to_numpy())
            if sb is None:
                continue
            yrs = g.groupby("year")["pnl_r"].mean()
            ds = daily_series(g, dates_is)
            sd = float(ds.std(ddof=1))
            sb.update({"vid": vid, "name": vname,
                       "t_day": float(ds.mean() / (sd / math.sqrt(len(ds)))) if sd > 0 else float("nan"),
                       "yrs_pos": int((yrs > 0).sum()), "yrs": len(yrs),
                       "risk_med": float(g["risk"].median())})
            D[vid] = ds
            rows.append(sb)
        print(f"   {'Var':>3} {'Variante':<28} {'N':>5} {'WR':>6} {'EV(R)':>7} {'IC95%':>17} {'PF':>5} "
              f"{'TotR':>7} {'MaxDD':>6} {'t(dia)':>6} {'Anos>0':>7} {'R med':>6} "
              f"{'dTotR vs ' + VARIANT_BASE:>11} {'p':>6}")
        for sb in rows:
            vid = sb["vid"]
            if vid == VARIANT_BASE or VARIANT_BASE not in D:
                dtxt, ptxt = f"{'(base)':>11}", f"{'':>6}"
            else:
                diff = (D[vid] - D[VARIANT_BASE]).to_numpy()
                p = 1.0 if diff.std() == 0 else float(stats.ttest_1samp(diff, 0.0).pvalue)
                dtxt, ptxt = f"{diff.sum():+11.1f}", f"{p:6.3f}"
            ci = f"[{sb['ci'][0]:+.3f},{sb['ci'][1]:+.3f}]"
            print(f"   {vid:>3} {sb['name']:<28} {sb['n']:5d} {sb['wr']:6.1%} {sb['ev']:+7.3f} {ci:>17} "
                  f"{sb['pf']:5.2f} {sb['tot_r']:+7.1f} {sb['maxdd_r']:6.1f} {sb['t_day']:+6.2f} "
                  f"{sb['yrs_pos']:>3d}/{sb['yrs']:<3d} {sb['risk_med']:6.1f} {dtxt} {ptxt}")
            rows_out.append({"spread_name": name, "spread": S,
                             **{k: v for k, v in sb.items() if k != "ci"},
                             "ci_lo": sb["ci"][0], "ci_hi": sb["ci"][1]})
        if len(D) >= 2:
            keys = list(D.keys())
            Dm = np.column_stack([D[k].to_numpy() for k in keys])
            obs, p_rc = reality_check(Dm)
            k = int(obs.argmax())
            p_raw = float(1 - stats.t.cdf(obs[k], len(Dm) - 1))
            print(f"\n   Reality check (familia = {len(keys)} variantes): mejor = {keys[k]} "
                  f"({VNAME[keys[k]]}), t(dia) = {obs[k]:+.2f}, p sin corregir = {p_raw:.4f}, "
                  f"p corregido por elegir entre {len(keys)} = {p_rc:.4f}")
        print(f"   EV(R) = por trade a riesgo fijo (el spread ya esta dentro del R). t(dia) = t de la serie de "
              f"R por dia (los trades del mismo dia estan correlacionados: este es el mas honesto).")
        print(f"   dTotR/p: diferencia de R total contra {VARIANT_BASE} en los MISMOS dias (pareada).")
    return rows_out


def report_exits(closed: pd.DataFrame) -> None:
    S = SPREAD_POINTS.get("optimista", 1.0)
    sec(f"SALIDAS Y MFE (spread {S:g} pts): como terminan los trades y cuanto llegan a correr")
    print("   MFE = maximo R favorable alcanzado ANTES de salir (con el target puesto, la salida corta el MFE:")
    print("   para saber hasta donde correria un trade sin target, mira las variantes B, C, J).")
    print(f"   {'Var':>3} {'Variante':<28} {'N':>5} {'Tgt%':>6} {'SL%':>6} {'BE%':>6} {'Ruido%':>7} {'Forz%':>6} "
          f"{'MFE>=1R':>8} {'>=3R':>6} {'>=5R':>6} {'>=10R':>6} {'spr/1R':>7}")
    for vid, vname, _ in VARIANTS:
        g = closed[(closed["spread"] == S) & (closed["variant"] == vid)]
        if g.empty:
            continue
        oc = g["outcome"].value_counts(normalize=True)
        mf = g["mfe_r"]
        print(f"   {vid:>3} {vname:<28} {len(g):5d} {oc.get('win', 0):6.1%} {oc.get('loss', 0):6.1%} "
              f"{oc.get('be', 0):6.1%} {oc.get('salida_ruido', 0):7.1%} {oc.get('cierre_forzoso', 0):6.1%} "
              f"{(mf >= 1).mean():8.1%} {(mf >= 3).mean():6.1%} {(mf >= 5).mean():6.1%} "
              f"{(mf >= 10).mean():6.1%} {(S / g['risk']).mean():7.1%}")
    g = closed[(closed["spread"] == S) & (closed["variant"] == VARIANT_BASE)]
    if not g.empty:
        print(f"\n   Variante {VARIANT_BASE} por tipo de entrada:")
        print(f"   {'Tipo':<10} {'N':>5} {'WR':>6} {'EV(R)':>7} {'R med (pts)':>12}")
        for kd, gg in g.groupby("kind"):
            print(f"   {kd:<10} {len(gg):5d} {(gg['pnl_r'] > 0).mean():6.1%} {gg['pnl_r'].mean():+7.3f} "
                  f"{gg['risk'].median():12.1f}")


def report_sides(closed: pd.DataFrame) -> None:
    S = SPREAD_POINTS.get("optimista", 1.0)
    sec(f"EV(R) POR DIRECCION (spread {S:g} pts): ayuda a detectar si el resultado es solo el mercado alcista")
    print(f"   {'Var':>3} {'Variante':<28} {'N largos':>9} {'EV largos':>10} {'N cortos':>9} {'EV cortos':>10}")
    for vid, vname, _ in VARIANTS:
        g = closed[(closed["spread"] == S) & (closed["variant"] == vid)]
        b_, s_ = g[g["direction"] == "buy"], g[g["direction"] == "sell"]
        evb = f"{b_['pnl_r'].mean():+10.3f}" if len(b_) else f"{'-':>10}"
        evs = f"{s_['pnl_r'].mean():+10.3f}" if len(s_) else f"{'-':>10}"
        print(f"   {vid:>3} {vname:<28} {len(b_):9d} {evb} {len(s_):9d} {evs}")
    print("   Si los cortos son claramente peores que los largos en todas las variantes, parte del edge puede ser deriva alcista.")


def report_execution(closed: pd.DataFrame) -> None:
    S = SPREAD_POINTS.get("optimista", 1.0)
    sec(f"EJECUCION - cuanto 'regala' el backtest al llenar cada SL exactamente en su precio (spread {S:g} pts)")
    print("   Con velas de 1m no sabes en que precio se lleno el stop: el extremo de la vela da una COTA SUPERIOR")
    print("   de cuanto pudo deslizar. El TP (limit) se llena a su precio o mejor, asi que el sesgo es solo del SL.")
    print(f"   {'Var':>3} {'Variante':<28} {'% SL':>6} {'Penetr. media':>14} {'en R':>7} {'EV actual':>10} "
          f"{'EV si SL en extremo (cota inf.)':>33}")
    for vid, vname, ov in VARIANTS:
        if ov.get("hard_stop", True) is False:
            continue
        g = closed[(closed["spread"] == S) & (closed["variant"] == vid)]
        ls = g[g["outcome"] == "loss"]
        if g.empty or ls.empty:
            continue
        bias = float((ls["sl_pen"] / ls["risk"]).sum() / len(g))
        print(f"   {vid:>3} {vname:<28} {len(ls) / len(g):6.1%} {ls['sl_pen'].mean():11.2f} pts "
              f"{(ls['sl_pen'] / ls['risk']).mean():7.3f} {g['pnl_r'].mean():+10.3f} "
              f"{g['pnl_r'].mean() - bias:+33.3f}")
    print("   El efecto real del slippage esta ENTRE 'EV actual' y la cota. Cuanto mas stops (SL%), mas pesa.")


def report_yearly(closed: pd.DataFrame) -> pd.DataFrame:
    sec("EV(R) POR ANO (cada variante; N por celda de decenas a pocos cientos: mucho ruido por celda)")
    frames = []
    for name, S in SPREAD_POINTS.items():
        g = closed[closed["spread"] == S]
        piv = g.pivot_table(index="variant", columns="year", values="pnl_r", aggfunc="mean")
        years = list(piv.columns)
        print(f"   Spread {name} ({S:g} pts)")
        print(f"   {'Var':>3} {'Variante':<28} " + " ".join(f"{y:>7d}" for y in years))
        for vid, row in piv.iterrows():
            print(f"   {vid:>3} {VNAME[vid]:<28} " + " ".join(f"{v:+7.3f}" if pd.notna(v) else f"{'-':>7}"
                                                              for v in row.values))
        frames.append(piv.reset_index().assign(spread_name=name, spread=S))
    print("   (el ultimo ano puede estar incompleto)")
    return pd.concat(frames, ignore_index=True)


def report_sensitivity(closed: pd.DataFrame) -> pd.DataFrame:
    sec("SENSIBILIDAD AL SPREAD: EV(R) por variante (filas) y spread en pts (columnas) + spread de equilibrio")
    sps = sorted(set(SPREAD_SENSITIVITY) | set(SPREAD_POINTS.values()))
    print(f"   {'Var':>3} {'Variante':<28} " + " ".join(f"{s:>7g}" for s in sps) + "   Equilibrio (EV=0)")
    recs = []
    for vid, vname, _ in VARIANTS:
        evs = [closed[(closed["variant"] == vid) & (closed["spread"] == s)]["pnl_r"].mean() for s in sps]
        be = None
        if not (evs[0] > 0):
            be_txt = "ya <= 0 sin spread"
        else:
            be_txt = f"> {sps[-1]:g} pts"
            for i in range(1, len(sps)):
                if evs[i] <= 0:
                    x0, x1, y0, y1 = sps[i - 1], sps[i], evs[i - 1], evs[i]
                    be = x0 + (x1 - x0) * y0 / (y0 - y1)
                    be_txt = f"~{be:.1f} pts"
                    break
        print(f"   {vid:>3} {vname:<28} " + " ".join(f"{v:+7.3f}" for v in evs) + f"   {be_txt}")
        recs += [{"variant": vid, "spread": s, "ev": v, "breakeven_spread": be} for s, v in zip(sps, evs)]
    print("   Nota: el filtro de costes (spread/1R) tambien cambia QUE trades se toman al subir el spread.")
    return pd.DataFrame(recs)


def report_delay(ddf: pd.DataFrame, end) -> pd.DataFrame:
    S = SPREAD_POINTS.get("optimista", 1.0)
    sec(f"RETRASO ENTRE SENAL Y FILL (variante {VARIANT_BASE}, spread {S:g} pts): el articulo usa datos "
        f"retrasados ~10 min + notificacion + tu click")
    if ddf.empty:
        print("   Sin trades.")
        return pd.DataFrame()
    g_all = ddf[(ddf["date"] <= end) & ddf["outcome"].isin(RESOLVED)]
    print(f"   {'Retraso':>8} {'N':>5} {'WR':>6} {'EV(R)':>7} {'IC95%':>17} {'TotR':>7} {'R med pts':>10}")
    rows = []
    for dly in DELAY_SENSITIVITY:
        g = g_all[g_all["delay"] == dly]
        sb = stats_block(g["pnl_r"].to_numpy())
        if sb is None:
            print(f"   {dly:>5d} m {len(g):5d}  (menos de 5 trades)")
            continue
        ci = f"[{sb['ci'][0]:+.3f},{sb['ci'][1]:+.3f}]"
        print(f"   {dly:>5d} m {sb['n']:5d} {sb['wr']:6.1%} {sb['ev']:+7.3f} {ci:>17} {sb['tot_r']:+7.1f} "
              f"{g['risk'].median():10.1f}")
        rows.append({"delay_min": dly, "n": sb["n"], "wr": sb["wr"], "ev": sb["ev"],
                     "ci_lo": sb["ci"][0], "ci_hi": sb["ci"][1], "tot_r": sb["tot_r"]})
    print("   Con retraso, el R se recalcula con el precio real de fill; si el precio ya paso el stop, no hay trade.")
    print("   Ojo: cada retraso cambia QUE trades se toman. Si el EV 'mejora' con mas retraso pero los IC95% se")
    print("   solapan, es ruido de muestra, no que llegar tarde ayude. Lo que importa es si EV(0 min) ya es > 0.")
    return pd.DataFrame(rows)


def report_sizing(closed: pd.DataFrame) -> None:
    sec(f"VISTA EN USD - variante {VARIANT_BASE}, riesgo maximo por trade "
        f"({' vs '.join('$' + format(r, 'g') for r in RISK_LEVELS_USD)}), lote en floor, "
        f"${USD_PER_POINT_PER_LOT:g}/pto/lote, comision ${COMMISSION_USD_PER_LOT:g}/lote")
    for name, S in SPREAD_POINTS.items():
        if S <= 0:
            continue
        g = closed[(closed["spread"] == S) & (closed["variant"] == VARIANT_BASE)].sort_values("entry_ts")
        if g.empty:
            continue
        print(f"   Spread {name} ({S:g} pts)")
        print(f"   {'Riesgo':>7} {'N':>5} {'Omit':>5} {'Rgo real':>8} {'Lote':>6} {'Neto$':>9} "
              f"{'$/trade':>8} {'MaxDD$':>8} {'PeorDia$':>9}")
        for r_usd in RISK_LEVELS_USD:
            sz = apply_sizing(g, r_usd)
            ok = sz[~sz["skipped"]]
            if ok.empty:
                continue
            net = ok["pnl_usd_net"].to_numpy()
            worst = float(ok.groupby("date")["pnl_usd_net"].sum().min())
            print(f"   ${r_usd:<6g} {len(ok):5d} {int(sz['skipped'].sum()):5d} "
                  f"{ok['actual_risk_usd'].mean():8.2f} {ok['lot_size'].mean():6.2f} "
                  f"{net.sum():+9.0f} {net.mean():+8.2f} {max_drawdown(net):8.0f} {worst:+9.0f}")
    print("   Con hasta 5 trades/dia el riesgo diario puede ser varios R: compara 'PeorDia$' con tu limite diario.")


def report_forward(df: pd.DataFrame, end_date) -> pd.DataFrame:
    sec(f"TEST CIEGO: trades posteriores a {end_date} (NO se usaron para comparar variantes)")
    fw = df[(df["date"] > end_date) & df["outcome"].isin(RESOLVED)]
    if fw.empty:
        print(f"   Sin datos posteriores. Descarga el 1m desde {end_date} y guardalo como "
              f"'{INSTRUMENT} 1m v2.csv' (mismo formato) junto al original: se empalma solo.")
        return pd.DataFrame()
    first, last = fw["date"].min(), fw["date"].max()
    print(f"   Periodo: {first} -> {last}. Con pocos trades el IC es ancho: sirve para detectar un "
          f"colapso, no para confirmar.")
    print("   Es un test ciego SOLO para la variante que hayas decidido ANTES de mirar esta tabla.")
    rows = []
    for name, S in SPREAD_POINTS.items():
        print(f"\n   Spread {name} ({S:g} pts)")
        print(f"   {'Var':>3} {'Variante':<28} {'N':>5} {'WR':>6} {'EV(R)':>7} {'IC95%':>17} {'TotR':>7}")
        for vid, vname, _ in VARIANTS:
            g = fw[(fw["spread"] == S) & (fw["variant"] == vid)]
            sb = stats_block(g["pnl_r"].to_numpy())
            if sb is None:
                print(f"   {vid:>3} {vname:<28} {len(g):5d}  (menos de 5 trades)")
                continue
            ci = f"[{sb['ci'][0]:+.3f},{sb['ci'][1]:+.3f}]"
            print(f"   {vid:>3} {vname:<28} {sb['n']:5d} {sb['wr']:6.1%} {sb['ev']:+7.3f} {ci:>17} "
                  f"{sb['tot_r']:+7.1f}")
            rows.append({"spread_name": name, "spread": S, "variant": vid, "n": sb["n"], "wr": sb["wr"],
                         "ev": sb["ev"], "ci_lo": sb["ci"][0], "ci_hi": sb["ci"][1], "tot_r": sb["tot_r"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# VALIDACIONES
# ------------------------------------------------------------------------------
def check_timeframe(m1: pd.DataFrame) -> bool:
    """Noise Desk necesita velas de 1 minuto (1a vela de 5m, checks cada 30 min)."""
    med = float(np.median(np.diff(index_ns(m1.index)[:200000])) / 6e10)
    if med > 1.5:
        print(f"\n  ERROR: las velas de '{INSTRUMENT} 1m' tienen una separacion mediana de {med:.0f} minutos: "
              f"NO son de 1 minuto.\n  Noise Desk necesita velas de 1m (un archivo de 1H no sirve). "
              f"Exporta el 1m desde JForex4 y guardalo como '{INSTRUMENT} 1m.csv'.")
        return False
    return True


def validate_config() -> None:
    errs = []
    ids = [v[0] for v in VARIANTS]
    if len(set(ids)) != len(ids):
        errs.append("VARIANTS: ids repetidos")
    if VARIANT_BASE not in ids:
        errs.append("VARIANT_BASE debe ser un id de VARIANTS")
    for vid, _, ov in VARIANTS:
        try:
            c = make_cfg(**ov)
            if c.mode not in ("desk", "orb", "noise"):
                errs.append(f"variante {vid}: mode invalido")
            if c.target_r is not None and c.target_r <= 0:
                errs.append(f"variante {vid}: target_r debe ser > 0 o None")
            if c.vm <= 0 or c.lookback < 5 or c.max_trades < 1 or c.be_r < 0 or c.delay < 0:
                errs.append(f"variante {vid}: parametros fuera de rango")
            if not c.hard_stop and c.mode != "noise":
                errs.append(f"variante {vid}: hard_stop=False solo tiene sentido con mode='noise'")
        except TypeError as e:
            errs.append(f"variante {vid}: {e}")
    if not SPREAD_POINTS or any(s < 0 for s in SPREAD_POINTS.values()):
        errs.append("SPREAD_POINTS: valores >= 0")
    if any(s < 0 for s in SPREAD_SENSITIVITY) or any(d < 0 for d in DELAY_SENSITIVITY):
        errs.append("SPREAD_SENSITIVITY / DELAY_SENSITIVITY: valores >= 0")
    if not NY_OPEN_MIN + 30 < FORCED_CLOSE_MIN < NY_OPEN_MIN + SESSION_MIN:
        errs.append("FORCED_CLOSE_MIN fuera de la sesion")
    if USD_PER_POINT_PER_LOT <= 0 or LOT_STEP <= 0 or MIN_LOT <= 0:
        errs.append("USD_PER_POINT_PER_LOT, LOT_STEP y MIN_LOT deben ser > 0")
    elif abs(MIN_LOT / LOT_STEP - round(MIN_LOT / LOT_STEP)) > 1e-9:
        errs.append("MIN_LOT debe ser multiplo de LOT_STEP")
    if not RISK_LEVELS_USD or any(r <= 0 for r in RISK_LEVELS_USD):
        errs.append("RISK_LEVELS_USD valores > 0")
    if COMMISSION_USD_PER_LOT < 0 or SL_SLIPPAGE_POINTS < 0:
        errs.append("COMMISSION_USD_PER_LOT y SL_SLIPPAGE_POINTS no pueden ser negativos")
    if not 0 < MIN_COVERAGE <= 1:
        errs.append("MIN_COVERAGE entre 0 y 1")
    if errs:
        raise ValueError("Configuracion invalida:\n  - " + "\n  - ".join(errs))


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
def main() -> None:
    validate_config()
    print("\n" + "=" * 104)
    print(f" NOISE DESK BACKTEST v1 - {INSTRUMENT} - ORB x Noise Area | VM {VM:g} | lookback {LOOKBACK} | "
          f"target {TARGET_R}R | BE {BE_R:g}R | max {MAX_TRADES} trades/dia")
    print(f" spreads {SPREAD_POINTS} | comision ${COMMISSION_USD_PER_LOT:g}/lote | cierre forzoso "
          f"{FORCED_CLOSE_MIN // 60:02d}:{FORCED_CLOSE_MIN % 60:02d} NY | {len(VARIANTS)} variantes")
    print(f" Muestra: {ANALYSIS_START_DATE or 'inicio'} -> {IN_SAMPLE_END_DATE} (comparacion) | posterior = test ciego")
    print("=" * 104)
    self_test()

    print("\n  Datos:")
    try:
        m1 = load_data_combined(BASE_PATH, INSTRUMENT, "1m")
    except FileNotFoundError as e:
        print(f"\n  ERROR: {e}\n  Noise Desk necesita las velas de 1 MINUTO ('{INSTRUMENT} 1m.csv'). "
              f"El archivo de 1H no sirve.\n  Ajusta BASE_PATH (variable de entorno NOISEDESK_BASE_PATH).")
        return
    if not check_timeframe(m1):
        return
    ok1 = check_session_gap(m1)
    ok2 = check_open_jump(m1)
    if not (ok1 and ok2):
        print("\n  Se detecto un problema de horario. Corrige los datos antes de interpretar nada.")
    m = Market(m1)
    dates = get_trading_dates(m1)
    cnt = {k: 0 for k in ("dias", "festivo", "cierre_anticipado", "cobertura", "validas")}
    sessions = build_sessions(m, dates, cnt)
    if len(sessions) < LOOKBACK + 60:
        print(f"  Solo {len(sessions)} sesiones validas: insuficiente para un backtest.")
        return
    end = pd.Timestamp(IN_SAMPLE_END_DATE).date()
    dates_is = [s.date for s in sessions if s.date <= end]

    df = run_backtest(sessions)
    if df.empty:
        print("  Sin trades.")
        return
    closed = df[(df["date"] <= end) & df["outcome"].isin(RESOLVED)]

    report_data_quality(cnt, sessions)
    summary = pd.DataFrame(report_main(closed, dates_is))
    report_exits(closed)
    report_sides(closed)
    report_execution(closed)
    yearly = report_yearly(closed)
    sens = report_sensitivity(closed)
    ddf = run_delay(sessions)
    delay = report_delay(ddf, end)
    report_sizing(closed)
    fwd = report_forward(df, end)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    outs = {"trades": df[df["spread"].isin(SPREAD_POINTS.values())], "summary": summary,
            "yearly": yearly, "sensitivity": sens, "delay": delay}
    if not fwd.empty:
        outs["forward"] = fwd
    print()
    for name, d in outs.items():
        path = os.path.join(OUTPUT_DIR, f"NOISEDESK_NAS100_v1_{name}.csv")
        d.to_csv(path, index=False)
        print(f"  Guardado: {path}")
    print("\n  Backtest completado.")


if __name__ == "__main__":
    main()
