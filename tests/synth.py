# -*- coding: utf-8 -*-
"""Velas de 1m SINTETICAS (random walk) para los tests.

Importante: no contienen ningun edge ni imitan al NAS100 real. Solo sirven para ejercitar
la mecanica (carga, sesiones, motor, estadistica, reportes). Ningun test debe afirmar
rentabilidad sobre estos datos: solo invariantes y reglas de negocio.
"""
import numpy as np
import pandas as pd
import pytz

NY = pytz.timezone("America/New_York")
BARS_PER_DAY = 480            # 08:00-15:59 NY (pre-mercado + sesion cash)


def synth_m1(start="2024-01-02", end="2024-06-28", seed=7) -> pd.DataFrame:
    """OHLCV de 1m en UTC para cada dia habil (festivos incluidos: el CFD cotiza)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    minute_offsets = np.timedelta64(8, "h") + np.arange(BARS_PER_DAY) * np.timedelta64(1, "m")
    naive = (days.values[:, None] + minute_offsets[None, :]).ravel()
    idx = pd.DatetimeIndex(naive).tz_localize(NY).tz_convert("UTC")

    n = len(idx)
    mod = np.tile(480 + np.arange(BARS_PER_DAY), len(days))          # minuto del dia NY
    sigma = np.where(mod < 570, 4e-5, np.where(mod < 600, 5e-4, 2e-4))
    r = rng.normal(size=n) * sigma
    r[::BARS_PER_DAY] += rng.normal(size=len(days)) * 0.003          # gap overnight
    close = 18000.0 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[18000.0], close[:-1]])
    wick = np.abs(rng.normal(size=(n, 2))) * sigma[:, None] * 0.5
    high = np.maximum(open_, close) * (1 + wick[:, 0])
    low = np.minimum(open_, close) * (1 - wick[:, 1])
    vol = rng.integers(50, 500, size=n).astype(float)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": vol}, index=idx)
    return df.round({"open": 2, "high": 2, "low": 2, "close": 2})


def ny_clock(m1: pd.DataFrame):
    """(fecha NY, minuto del dia NY) de cada vela, como arrays numpy."""
    ny = m1.index.tz_convert(NY)
    return np.asarray(ny.date), np.asarray(ny.hour * 60 + ny.minute)


def to_dukascopy_csv(m1: pd.DataFrame, path) -> None:
    """Escribe el formato Dukascopy/JForex4: ';' de campo, ',' decimal, hora EET."""
    out = m1.copy()
    eet = out.index.tz_convert("Europe/Athens").tz_localize(None)
    out.index = eet.strftime("%Y.%m.%d %H:%M:%S")
    out.columns = ["Open", "High", "Low", "Close", "Volume"]
    out.to_csv(path, sep=";", decimal=",", index_label="Time (EET)")
