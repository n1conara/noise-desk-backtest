# -*- coding: utf-8 -*-
"""Logica de la estrategia: run_variant() sobre dias fabricados.

Truco: 15 sesiones planas en 100 dan sigma = 0, asi que las bandas del dia de prueba son
exactamente max/min(open, cierre_ayer) = 100 y cualquier cierre de 5m != 100 es una ruptura.
"""
import pytest

import noise_desk_backtest as nd
from helpers import both, flat_from, mk_session, setv

NS_MIN = 60 * 10 ** 9


def run(day, S=0.0, **cfg_kw):
    cfg = nd.make_cfg(**cfg_kw)
    sessions = [mk_session() for _ in range(15)] + [day]
    sigma = nd.noise_sigma(sessions, cfg.lookback)
    return nd.run_variant(sessions, sigma, cfg, S)


# 1a vela verde (100 -> 102) y luego plano en 102
GREEN = both(setv("c", 4, 102.0), setv("h", 4, 102.0), flat_from(5, 102.0))
# 1a vela roja (100 -> 98) y luego salto a 102
RED_THEN_UP = both(setv("c", 4, 98.0), setv("l", 4, 98.0), flat_from(5, 102.0))
# 1a vela roja y luego caida a 98 (ruptura bajista a favor de la vela)
RED_THEN_DOWN = both(setv("c", 4, 98.0), setv("l", 4, 98.0), flat_from(5, 98.0))
GREEN_THEN_DOWN = both(setv("c", 4, 102.0), setv("h", 4, 102.0), flat_from(5, 98.0))


def test_ruptura_a_favor_de_la_1a_vela_es_agree_con_stop_en_su_extremo():
    rows = run(mk_session(GREEN), mode="desk")
    assert len(rows) == 1
    t = rows[0]
    assert (t["kind"], t["direction"]) == ("agree", "buy")
    assert t["sl"] == pytest.approx(100.0)               # minimo de la 1a vela
    assert t["risk"] == pytest.approx(2.0)
    assert t["outcome"] == "cierre_forzoso"


def test_ruptura_contra_la_1a_vela_es_override_con_stop_en_banda_o_vwap():
    rows = run(mk_session(RED_THEN_UP), mode="desk")
    assert len(rows) == 1
    t = rows[0]
    assert (t["kind"], t["direction"]) == ("override", "buy")
    assert t["sl"] == pytest.approx(100.0)               # min(banda=100, vwap~101.4)


def test_sin_override_la_ruptura_contra_la_1a_vela_no_se_opera():
    assert run(mk_session(RED_THEN_UP), mode="desk", override=False) == []


def test_modo_noise_ignora_la_1a_vela():
    rows = run(mk_session(RED_THEN_UP), mode="noise", target_r=None, be_r=0.0)
    assert [t["kind"] for t in rows] == ["noise"]


def test_cortos_son_simetricos():
    agree = run(mk_session(RED_THEN_DOWN), mode="desk")
    assert [(t["kind"], t["direction"]) for t in agree] == [("agree", "sell")]
    assert agree[0]["sl"] == pytest.approx(100.0)        # maximo de la 1a vela
    override = run(mk_session(GREEN_THEN_DOWN), mode="desk")
    assert [(t["kind"], t["direction"]) for t in override] == [("override", "sell")]


def test_filtro_de_costos_agree_vs_override():
    # spread/1R = 0.3/2 = 0.15: supera el tope de agree (0.10) pero no el de override (0.20)
    assert run(mk_session(GREEN), S=0.3, mode="desk") == []
    assert [t["kind"] for t in run(mk_session(RED_THEN_UP), S=0.3, mode="desk")] == ["override"]
    # y con spread/1R = 0.25 tampoco pasa el override
    assert run(mk_session(RED_THEN_UP), S=0.5, mode="desk") == []


def test_orb_entra_en_la_vela_de_las_09_35_con_stop_en_el_otro_extremo():
    rows = run(mk_session(GREEN), mode="orb", target_r=10.0, be_r=0.0)
    assert len(rows) == 1
    t = rows[0]
    assert t["kind"] == "orb" and t["entry_ns"] == 5 * NS_MIN
    assert t["sl"] == pytest.approx(100.0) and t["risk"] == pytest.approx(2.0)


def test_orb_no_opera_con_1a_vela_plana():
    assert run(mk_session(), mode="orb", target_r=10.0, be_r=0.0) == []
    assert run(mk_session(), mode="desk") == []


def test_orb_filtra_por_costo_con_el_tope_de_1r():
    assert run(mk_session(GREEN), S=0.3, mode="orb", target_r=10.0, be_r=0.0) == []


# Pasa 25-55 en 102, cae a 100.5 hasta el minuto 85 y vuelve a 102.
RE_ENTRY = both(flat_from(25, 102.0), flat_from(55, 100.5), flat_from(85, 102.0))


def test_noise_sale_por_ruido_y_reentra_en_un_check_posterior():
    rows = run(mk_session(RE_ENTRY), mode="noise", target_r=None, be_r=0.0)
    assert [t["outcome"] for t in rows] == ["salida_ruido", "cierre_forzoso"]
    assert rows[0]["pnl_r"] == pytest.approx(-0.75)
    assert [t["entry_ns"] // NS_MIN for t in rows] == [30, 90]


def test_no_hay_reentrada_en_el_mismo_check_de_la_salida():
    # Sale por ruido en el check de j=60; aunque ahi ya hubiera otra ruptura, el siguiente
    # trade solo puede entrar en un check posterior (j=90).
    rows = run(mk_session(RE_ENTRY), mode="noise", target_r=None, be_r=0.0)
    assert rows[0]["entry_ns"] // NS_MIN == 30 and rows[1]["entry_ns"] // NS_MIN == 90


def test_max_trades_limita_las_operaciones_del_dia():
    rows = run(mk_session(RE_ENTRY), mode="noise", target_r=None, be_r=0.0, max_trades=1)
    assert len(rows) == 1


def test_no_se_opera_en_el_calentamiento_de_sigma():
    day = mk_session(GREEN)
    sessions = [mk_session() for _ in range(5)] + [day]      # < lookback sesiones previas
    cfg = nd.make_cfg(mode="desk")
    sigma = nd.noise_sigma(sessions, cfg.lookback)
    assert nd.run_variant(sessions, sigma, cfg, 0.0) == []


def test_1a_vela_plana_clasifica_toda_ruptura_como_override():
    # Comportamiento a tener presente: con bias 0 ninguna ruptura "coincide" con la 1a vela,
    # asi que con override=False el dia no se opera y con override=True todo es override.
    day = flat_from(5, 102.0)
    assert [t["kind"] for t in run(mk_session(day), mode="desk")] == ["override"]
    assert run(mk_session(day), mode="desk", override=False) == []


def test_las_bandas_usan_el_max_y_el_min_de_open_y_cierre_de_ayer():
    # Gap alcista: cierre de ayer 105, open hoy 100 -> banda superior 105, inferior 100 (sigma = 0).
    gap_up = lambda day: run(mk_session(day, prev_close=105.0), mode="noise", target_r=None, be_r=0.0)
    assert gap_up(flat_from(5, 103.0)) == []                   # 103 esta DENTRO del area de ruido
    assert [t["direction"] for t in gap_up(flat_from(5, 106.0))] == ["buy"]
    assert [t["direction"] for t in gap_up(flat_from(5, 99.0))] == ["sell"]
    # Gap bajista: cierre de ayer 95, open hoy 100 -> superior 100, inferior 95.
    gap_dn = lambda day: run(mk_session(day, prev_close=95.0), mode="noise", target_r=None, be_r=0.0)
    assert gap_dn(flat_from(5, 97.0)) == []
    assert [t["direction"] for t in gap_dn(flat_from(5, 101.0))] == ["buy"]
    assert [t["direction"] for t in gap_dn(flat_from(5, 94.0))] == ["sell"]
