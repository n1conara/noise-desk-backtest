# -*- coding: utf-8 -*-
"""Motor de simulacion: simulate() sobre sesiones fabricadas a mano.

Los 12 primeros casos son el self_test() del script convertido a pytest; el resto son
reglas que el autotest no cubria (cortos, spread con breakeven, gaps a favor, slippage...).
Convencion: signal en j_sig=30 (10:00 NY), fill en el open de esa vela, S = spread en pts.
"""
import math

import pytest

import noise_desk_backtest as nd
from helpers import both, flat_from, mk_session, setv

BASE = nd.make_cfg(target_r=3.0, be_r=0.0)           # target 3R, sin breakeven
BE = nd.make_cfg(target_r=10.0, be_r=3.0)            # target 10R + breakeven a +3R
NT = nd.make_cfg(target_r=None, be_r=0.0)            # sin target ni breakeven
N5 = nd.N5
J_EOD = nd.FORCED_CLOSE_MIN - nd.NY_OPEN_MIN         # 385 = 15:55 NY


def sim(session, cfg, d=1, j=30, stop=90.0, upper=None, lower=None, S=0.0, slip=0.0):
    return nd.simulate(session, cfg, d, j, stop, "agree", upper, lower, S, slip)


def approx(a, b, tol=1e-9):
    return math.isclose(a, b, abs_tol=tol)


# --------------------------------------------------------------------------------------
# Port del self_test() del script
# --------------------------------------------------------------------------------------
def test_01_target_3r_largo():
    r = sim(mk_session(setv("h", 50, 131)), BASE)
    assert r["outcome"] == "win" and approx(r["pnl_r"], 3.0)


def test_02_sl_y_tp_en_la_misma_vela_gana_el_sl():
    r = sim(mk_session(both(setv("h", 50, 131), setv("l", 50, 89))), BASE)
    assert r["outcome"] == "loss" and approx(r["pnl_r"], -1.0)


def test_03_gap_a_traves_del_sl_se_llena_en_la_apertura():
    p = both(setv("o", 50, 85), setv("h", 50, 85), setv("l", 50, 84.9), setv("c", 50, 85))
    r = sim(mk_session(p), BASE)
    assert r["outcome"] == "loss" and approx(r["pnl_r"], -1.5)


def test_04_breakeven_a_3r_y_luego_vuelve():
    p = both(setv("h", 40, 130.5), flat_from(41, 105.0), setv("l", 60, 99.0))
    r = sim(mk_session(p), BE)
    assert r["outcome"] == "be" and approx(r["pnl_r"], 0.0)


def test_05_con_solo_2r_el_breakeven_no_se_arma():
    p = both(setv("h", 40, 120.0), flat_from(41, 105.0), setv("l", 60, 89.0))
    r = sim(mk_session(p), BE)
    assert r["outcome"] == "loss" and approx(r["pnl_r"], -1.0)


def test_06_target_3r_corto():
    r = sim(mk_session(setv("l", 50, 69)), BASE, d=-1, stop=110.0)
    assert r["outcome"] == "win" and approx(r["pnl_r"], 3.0)


def test_07_retraso_recalcula_fill_y_riesgo():
    r = sim(mk_session(flat_from(35, 105.0)), nd.make_cfg(target_r=3.0, be_r=0.0, delay=5))
    assert r is not None and approx(r["entry_fill"], 105.0) and approx(r["risk"], 15.0)
    assert r["outcome"] == "cierre_forzoso"


def test_08_retraso_con_fill_mas_alla_del_sl_no_genera_trade():
    r = sim(mk_session(flat_from(35, 85.0)), nd.make_cfg(target_r=3.0, be_r=0.0, delay=5))
    assert r is None


def test_09_salida_por_ruido_en_el_check_de_las_11():
    r = sim(mk_session(flat_from(55, 95.0)), NT, stop=80.0, upper=[98.0] * N5, lower=[80.0] * N5)
    assert r["outcome"] == "salida_ruido" and r["j_exit"] == 60 and approx(r["pnl_r"], -0.25)


def test_10_cierre_forzoso_15_55_ny():
    r = sim(mk_session(), NT, stop=80.0)
    assert r["outcome"] == "cierre_forzoso" and r["j_exit"] == J_EOD


def test_11_spread_compra_al_ask_riesgo_y_tp_al_bid():
    r = sim(mk_session(setv("h", 50, 135.1)), BASE, S=2.0)
    assert approx(r["entry_fill"], 101.0) and approx(r["risk"], 11.0)
    assert r["outcome"] == "win" and approx(r["pnl_r"], 3.0)


def test_12_spread_venta_al_bid_sl_activado_por_el_ask():
    r = sim(mk_session(setv("h", 50, 109.0)), BASE, d=-1, stop=110.0, S=2.0)
    assert approx(r["entry_fill"], 99.0) and approx(r["risk"], 11.0)
    assert r["outcome"] == "loss" and approx(r["pnl_r"], -1.0)


def test_self_test_del_script_sigue_pasando(capsys):
    nd.self_test()
    assert "12/12 OK" in capsys.readouterr().out


# --------------------------------------------------------------------------------------
# Reglas que el autotest no cubria
# --------------------------------------------------------------------------------------
def test_gap_a_traves_del_sl_en_corto():
    r = sim(mk_session(flat_from(50, 115.0)), BASE, d=-1, stop=110.0)
    assert r["outcome"] == "loss" and approx(r["pnl_r"], -1.5)


def test_gap_a_favor_llena_el_tp_en_la_apertura_no_en_el_target():
    r = sim(mk_session(flat_from(50, 140.0)), BASE)           # TP = 130, abre en 140
    assert r["outcome"] == "win" and approx(r["pnl_r"], 4.0)


def test_breakeven_con_spread_sale_en_cero():
    # S=2: fill 101, R=11; arma con hi >= 135 (fav = hi - 1 - 101 >= 3R)
    p = both(setv("h", 40, 136.0), flat_from(41, 105.0), setv("l", 60, 100.0))
    r = sim(mk_session(p), BE, S=2.0)
    assert approx(r["entry_fill"], 101.0) and approx(r["risk"], 11.0)
    assert r["outcome"] == "be" and approx(r["pnl_r"], 0.0)


def test_breakeven_no_vale_en_la_misma_vela_que_lo_arma():
    # La vela 40 toca +3.5R y baja a 95 (< fill 100): el BE solo rige desde la vela siguiente.
    p = both(setv("h", 40, 135.0), setv("l", 40, 95.0), flat_from(41, 105.0))
    r = sim(mk_session(p), BE)
    assert r["outcome"] == "cierre_forzoso" and approx(r["pnl_r"], 0.5)
    assert approx(r["mfe_r"], 3.5)


def test_salida_por_ruido_en_corto_es_simetrica():
    r = sim(mk_session(flat_from(55, 105.0)), NT, d=-1, stop=120.0,
            upper=[200.0] * N5, lower=[95.0] * N5)
    assert r["outcome"] == "salida_ruido" and r["j_exit"] == 60 and approx(r["pnl_r"], -0.25)


def test_el_retraso_tambien_retrasa_la_salida_por_ruido():
    cfg = nd.make_cfg(target_r=None, be_r=0.0, delay=5)
    r = sim(mk_session(flat_from(55, 95.0)), cfg, stop=80.0, upper=[98.0] * N5, lower=[80.0] * N5)
    assert r["outcome"] == "salida_ruido" and r["j_exit"] == 65 and approx(r["pnl_r"], -0.25)


def test_no_hay_salida_por_ruido_en_la_vela_de_entrada():
    # Entra en j=60 con el cierre ya "dentro" de la banda: el primer check valido es el de j=90.
    r = sim(mk_session(), NT, j=60, stop=80.0, upper=[150.0] * N5, lower=[80.0] * N5)
    assert r["outcome"] == "salida_ruido" and r["j_exit"] == 90


def test_sin_stop_duro_la_perdida_puede_superar_1r():
    cfg = nd.make_cfg(mode="noise", target_r=None, be_r=0.0, hard_stop=False)
    r = sim(mk_session(flat_from(40, 50.0)), cfg)
    assert r["outcome"] == "cierre_forzoso" and approx(r["pnl_r"], -5.0)


@pytest.mark.parametrize("S", [0.0, 0.5, 1.0, 2.5])
@pytest.mark.parametrize("d, stop", [(1, 90.0), (-1, 110.0)])
def test_en_mercado_plano_el_costo_ida_y_vuelta_es_el_spread(S, d, stop):
    r = sim(mk_session(), NT, d=d, stop=stop, S=S)
    assert r["outcome"] == "cierre_forzoso"
    assert approx(r["pnl_r"] * r["risk"], -S)


def test_slippage_solo_afecta_a_los_stops():
    loss = sim(mk_session(setv("l", 50, 89.0)), BASE, slip=2.0)
    assert loss["outcome"] == "loss" and approx(loss["pnl_r"], -1.2)
    win = sim(mk_session(setv("h", 50, 131.0)), BASE, slip=2.0)
    assert win["outcome"] == "win" and approx(win["pnl_r"], 3.0)


def test_mfe_y_penetracion_del_stop():
    r = sim(mk_session(setv("h", 50, 120.0)), NT)
    assert approx(r["mfe_r"], 2.0)
    r = sim(mk_session(setv("l", 50, 89.0)), BASE)
    assert approx(r["sl_pen"], 1.0)


@pytest.mark.parametrize("j_sig, delay", [(J_EOD, 0), (360, 30), (360, 40)])
def test_senal_que_llega_despues_del_cierre_forzoso_no_opera(j_sig, delay):
    cfg = nd.make_cfg(target_r=None, be_r=0.0, delay=delay)
    assert sim(mk_session(), cfg, j=j_sig) is None


# --- agregados tras las pruebas de mutacion (bugs introducidos a proposito que sobrevivian) ---
def test_el_target_de_una_compra_exige_que_el_BID_lo_toque():
    # S=2: fill 101, TP = 134. El mid llega a 134.5 (bid 133.5): NO hay fill del target.
    no_toca = sim(mk_session(setv("h", 50, 134.5)), BASE, S=2.0)
    assert no_toca["outcome"] == "cierre_forzoso"
    toca = sim(mk_session(setv("h", 50, 135.0)), BASE, S=2.0)          # bid = 134 = TP
    assert toca["outcome"] == "win"


def test_el_target_de_una_venta_exige_que_el_ASK_lo_toque():
    # S=2: fill 99, TP = 66. El mid baja a 65.5 (ask 66.5): no hay fill; a 65.0 (ask 66.0) si.
    no_toca = sim(mk_session(setv("l", 50, 65.5)), BASE, d=-1, stop=110.0, S=2.0)
    assert no_toca["outcome"] == "cierre_forzoso"
    toca = sim(mk_session(setv("l", 50, 65.0)), BASE, d=-1, stop=110.0, S=2.0)
    assert toca["outcome"] == "win"


def test_salida_por_ruido_largo_usa_el_MAYOR_de_banda_y_vwap():
    # banda 105 > vwap ~100: un cierre en 102 ya esta "dentro" del umbral max(105, vwap).
    r = sim(mk_session(flat_from(55, 102.0)), NT, stop=80.0, upper=[105.0] * N5, lower=[80.0] * N5)
    assert r["outcome"] == "salida_ruido" and r["j_exit"] == 60


def test_salida_por_ruido_corto_usa_el_MENOR_de_banda_y_vwap():
    # banda 95 < vwap ~100: un cierre en 98 ya supera el umbral min(95, vwap).
    r = sim(mk_session(flat_from(55, 98.0)), NT, d=-1, stop=120.0, upper=[200.0] * N5, lower=[95.0] * N5)
    assert r["outcome"] == "salida_ruido" and r["j_exit"] == 60 and approx(r["pnl_r"], 0.1)
