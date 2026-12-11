# -*- coding: utf-8 -*-
"""Estadistica: drawdown, stats_block, serie diaria, reality check y sizing."""
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import noise_desk_backtest as nd


def test_max_drawdown_en_r():
    assert nd.max_drawdown(np.array([1.0, -2.0, -1.0, 3.0, -4.0])) == pytest.approx(4.0)
    assert nd.max_drawdown(np.array([1.0, 2.0, 3.0])) == 0.0


def test_stats_block_contra_calculo_manual():
    x = np.array([2.0, -1.0, -1.0, 3.0, -1.0, 0.5])
    sb = nd.stats_block(x)
    se = x.std(ddof=1) / math.sqrt(len(x))
    lo, hi = stats.t.interval(0.95, df=len(x) - 1, loc=x.mean(), scale=se)
    assert sb["n"] == 6 and sb["wr"] == pytest.approx(3 / 6)
    assert sb["ev"] == pytest.approx(x.mean()) and sb["tot_r"] == pytest.approx(x.sum())
    assert sb["pf"] == pytest.approx(5.5 / 3.0)
    assert sb["ci"] == pytest.approx((lo, hi))
    assert sb["maxdd_r"] == pytest.approx(nd.max_drawdown(x))


def test_stats_block_con_menos_de_5_trades_no_reporta():
    assert nd.stats_block(np.array([1.0, -1.0, 2.0, 3.0])) is None


def test_stats_block_sin_perdidas_da_pf_infinito():
    assert nd.stats_block(np.array([1.0] * 6 + [0.5]))["pf"] == math.inf


def test_serie_diaria_suma_por_dia_y_rellena_con_cero():
    g = pd.DataFrame({"date": [date(2024, 1, 2), date(2024, 1, 2), date(2024, 1, 4)],
                      "pnl_r": [1.0, -0.5, 2.0]})
    dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
    assert nd.daily_series(g, dates).tolist() == [0.5, 0.0, 2.0]


# ------------------------------------------------------------------------ reality check
def test_reality_check_con_ruido_puro_casi_nunca_rechaza():
    # Familia de 12 variantes SIN edge: la tasa de falsos positivos (p<0.05) debe ser baja.
    hits = 0
    for seed in range(60):
        D = np.random.default_rng(seed).normal(size=(300, 12))
        _, p = nd.reality_check(D, reps=1000)
        hits += p < 0.05
    assert hits / 60 <= 0.15            # esperado ~5 %; 15 % deja margen de ~3.5 sigmas


def test_reality_check_detecta_un_edge_real_escondido_entre_ruido():
    D = np.random.default_rng(0).normal(size=(400, 12))
    D[:, 3] += 0.30                       # t esperado ~6
    obs, p = nd.reality_check(D, reps=1000)
    assert int(obs.argmax()) == 3 and p < 0.01


def test_reality_check_p_siempre_entre_0_y_1_y_t_coincide_con_el_manual():
    D = np.random.default_rng(1).normal(size=(120, 4))
    obs, p = nd.reality_check(D, reps=500)
    assert 0.0 <= p <= 1.0
    np.testing.assert_allclose(obs, D.mean(0) / (D.std(0, ddof=1) / math.sqrt(len(D))))


def test_reality_check_es_reproducible():
    D = np.random.default_rng(2).normal(size=(100, 5))
    assert nd.reality_check(D, reps=500)[1] == nd.reality_check(D, reps=500)[1]


# ---------------------------------------------------------------------------- sizing
def _trades(risks):
    return pd.DataFrame({"risk": risks, "pnl_r": [1.0] * len(risks)})


def test_sizing_lote_en_floor_y_riesgo_real_no_supera_el_maximo():
    risks = np.random.default_rng(3).uniform(2.0, 400.0, 500)
    out = nd.apply_sizing(_trades(risks), 25.0)
    ok = out[~out["skipped"]]
    assert (ok["actual_risk_usd"] <= 25.0 + 1e-9).all()
    # y es el mayor lote posible: un paso mas de lote ya superaria el riesgo maximo
    over = (ok["lot_size"] + nd.LOT_STEP) * ok["risk"] * nd.USD_PER_POINT_PER_LOT
    assert (over > 25.0).all()


def test_sizing_omite_trades_cuyo_riesgo_no_cabe_en_el_lote_minimo():
    out = nd.apply_sizing(_trades([10.0, 5000.0]), 25.0)       # 5000 pts * 0.01 lote = $50 > $25
    assert out["skipped"].tolist() == [False, True]
    assert out["lot_size"].iloc[0] == pytest.approx(2.5)
    assert np.isnan(out["pnl_usd_net"].iloc[1])
