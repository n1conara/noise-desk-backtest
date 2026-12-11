# -*- coding: utf-8 -*-
"""Sesiones: make_session, VWAP, sigma de ruido, filtros de calendario y cobertura."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

import noise_desk_backtest as nd
from conftest import build
from helpers import mk_session
from synth import NY, ny_clock, synth_m1


# ---------------------------------------------------------------- make_session / VWAP
def _blocks(prices, vols):
    """390 velas: bloque k de 5 velas planas en prices[k] con volumen vols[k] por vela."""
    n = nd.SESSION_MIN
    px = np.full(n, prices[-1], dtype=float)
    v = np.full(n, vols[-1], dtype=float)
    for k, (p, w) in enumerate(zip(prices, vols)):
        px[5 * k:5 * k + 5], v[5 * k:5 * k + 5] = p, w
    return px, v


def test_make_session_geometria_de_la_1a_vela_y_cierres_de_5m():
    o = np.linspace(100, 139, nd.SESSION_MIN)
    hi, lo, c = o + 1.0, o - 1.0, o + 0.5
    s = nd.make_session(date(2024, 1, 2), 0, o, hi, lo, c, np.ones(nd.SESSION_MIN), 99.0, True)
    assert len(s.c5) == nd.N5 and len(s.vwap5) == nd.N5
    assert s.c5[0] == pytest.approx(c[4]) and s.c5[10] == pytest.approx(c[54])
    assert s.or_hi == pytest.approx(hi[:5].max()) and s.or_lo == pytest.approx(lo[:5].min())
    assert (s.f_open, s.f_close, s.day_open, s.prev_close) == (o[0], c[4], o[0], 99.0)
    assert s.absmv[3] == pytest.approx(abs(c[19] / o[0] - 1))


def test_vwap_ponderado_por_volumen_y_twap():
    px, v = _blocks([100.0, 102.0], [1.0, 3.0])
    args = (date(2024, 1, 2), 0, px, px, px, px, v, 100.0)
    vol = nd.make_session(*args, True)
    twap = nd.make_session(*args, False)
    assert vol.vwap5[0] == pytest.approx(100.0)
    assert vol.vwap5[1] == pytest.approx((100 * 5 + 102 * 15) / 20)      # 101.5
    assert twap.vwap5[1] == pytest.approx(101.0)


def test_vwap_cae_a_twap_si_el_volumen_acumulado_es_cero():
    px, _ = _blocks([100.0, 102.0], [1.0, 1.0])
    s = nd.make_session(date(2024, 1, 2), 0, px, px, px, px, np.zeros(nd.SESSION_MIN), 100.0, True)
    assert all(np.isfinite(s.vwap5)) and s.vwap5[1] == pytest.approx(101.0)


@pytest.mark.parametrize("close, flat, expected", [(102.0, 0.0, 1), (98.0, 0.0, -1),
                                                   (100.0, 0.0, 0), (100.5, 1.0, 0), (101.5, 1.0, 1)])
def test_bias_of(close, flat, expected):
    from helpers import both, setv
    s = mk_session(both(setv("c", 4, close)))
    assert nd.bias_of(s, flat) == expected


# ---------------------------------------------------------------------- noise_sigma
class _S:                                   # sesion minima: noise_sigma solo lee .absmv
    def __init__(self, v):
        self.absmv = np.full(nd.N5, float(v))


def test_sigma_es_la_media_de_las_14_sesiones_previas_sin_incluir_la_actual():
    vals = np.arange(1, 31, dtype=float)
    sg = nd.noise_sigma([_S(v) for v in vals], 14)
    assert np.isnan(sg[:14]).all()
    for s in (14, 20, 29):
        assert sg[s][0] == pytest.approx(vals[s - 14:s].mean())


def test_sigma_no_cambia_si_se_modifica_el_futuro():
    vals = list(np.random.default_rng(1).uniform(0.001, 0.01, 40))
    a = nd.noise_sigma([_S(v) for v in vals], 14)
    vals[30:] = [9.9] * 10
    b = nd.noise_sigma([_S(v) for v in vals], 14)
    np.testing.assert_allclose(a[:31], b[:31])


# --------------------------------------------------------------------- build_sessions
def test_contadores_y_exclusion_de_festivos_en_ene_jun_2024(built, m1):
    sessions, cnt = built
    weekdays = len(pd.bdate_range("2024-01-02", "2024-06-28"))
    holidays = {date(2024, 1, 15), date(2024, 2, 19), date(2024, 3, 29),
                date(2024, 5, 27), date(2024, 6, 19)}
    assert cnt["dias"] == weekdays and cnt["festivo"] == 5
    assert cnt["cierre_anticipado"] == 0 and cnt["cobertura"] == 0
    assert cnt["validas"] == len(sessions) == weekdays - 5
    assert holidays.isdisjoint({s.date for s in sessions})


def test_cierres_anticipados_se_excluyen():
    sessions, cnt = build(synth_m1("2024-11-25", "2024-12-27"))
    dates = {s.date for s in sessions}
    assert cnt["festivo"] == 2 and cnt["cierre_anticipado"] == 2         # Thanksgiving/Navidad, 29-nov/24-dic
    assert {date(2024, 11, 28), date(2024, 11, 29), date(2024, 12, 24), date(2024, 12, 25)}.isdisjoint(dates)


def _ny_ts(day, hh, mm):
    return pd.Timestamp(NY.localize(pd.Timestamp(day.year, day.month, day.day, hh, mm).to_pydatetime()))


def test_open_y_prev_close_coinciden_con_las_velas_de_1m(sessions, m1):
    assert np.isnan(sessions[0].prev_close)
    for s in sessions[:40]:
        assert s.day_open == m1.loc[_ny_ts(s.date, 9, 30), "open"]
    # prev_close de la sesion i+1 = ultimo cierre (15:59 NY) de la sesion i
    for prev, s in zip(sessions[:40], sessions[1:41]):
        assert s.prev_close == m1.loc[_ny_ts(prev.date, 15, 59), "close"]


def _drop(m1, day, start_min, stop_min, frac=1.0, seed=0):
    dates, mod = ny_clock(m1)
    mask = (dates == day) & (mod >= start_min) & (mod < stop_min)
    if frac < 1.0:
        mask &= np.random.default_rng(seed).random(len(m1)) < frac
    return m1[~mask]


def test_sesion_con_cobertura_menor_a_95_pct_se_excluye(m1):
    d = date(2024, 3, 12)
    sessions, cnt = build(_drop(m1, d, 570, 960, frac=0.12))
    assert cnt["cobertura"] == 1 and d not in {s.date for s in sessions}


def test_huecos_menores_se_rellenan_con_el_cierre_anterior(m1):
    d = date(2024, 3, 12)
    sessions, cnt = build(_drop(m1, d, 700, 704))                  # 4 velas ausentes (~1 %)
    s = next(x for x in sessions if x.date == d)
    assert cnt["cobertura"] == 0 and len(s.o) == nd.SESSION_MIN
    last_close = m1.loc[_ny_ts(d, 11, 39), "close"]                # cierre de la vela 699 (presente)
    i = 700 - 570
    for k in range(4):
        assert s.o[i + k] == s.h[i + k] == s.l[i + k] == last_close
    assert not np.isnan(s.o).any()


@pytest.mark.parametrize("missing, kept", [(2, True), (3, False)])
def test_la_1a_vela_debe_estar_a_2_min_o_menos_de_las_09_30(m1, missing, kept):
    d = date(2024, 3, 12)
    sessions, cnt = build(_drop(m1, d, 570, 570 + missing))
    assert (d in {s.date for s in sessions}) is kept and cnt["cobertura"] == (0 if kept else 1)


def test_sesion_sin_velas_hasta_el_cierre_forzoso_se_excluye(m1):
    d = date(2024, 3, 12)
    sessions, cnt = build(_drop(m1, d, 15 * 60 + 50, 960))        # sin 15:50-15:59
    assert cnt["cobertura"] == 1 and d not in {s.date for s in sessions}


def test_vwap_auto_usa_volumen_o_cae_a_twap(m1, monkeypatch):
    assert build(m1)[1].get("vwap_volumen") is True
    sin_vol = m1.assign(volume=0.0)
    sessions, cnt = build(sin_vol)
    assert cnt["vwap_volumen"] is False
    monkeypatch.setattr(nd, "VWAP_MODE", "equal")
    assert build(m1)[1]["vwap_volumen"] is False


def test_las_sesiones_no_dependen_de_los_dias_posteriores(m1):
    full, _ = build(m1)
    cut = full[60].date
    part, _ = build(m1[ny_clock(m1)[0] <= cut])
    assert len(part) == 61
    for a, b in zip(part, full):
        assert a.date == b.date
        np.testing.assert_equal(a.prev_close, b.prev_close)          # igualdad que tolera NaN
        assert a.c5 == b.c5 and a.vwap5 == b.vwap5
