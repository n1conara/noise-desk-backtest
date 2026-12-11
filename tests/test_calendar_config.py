# -*- coding: utf-8 -*-
"""Calendario NYSE, validacion de configuracion y chequeos de zona horaria."""
from datetime import date, timedelta

import pytest

import noise_desk_backtest as nd
from synth import synth_m1


def d(y, m, dd):
    return date(y, m, dd)


# Cierres completos de la NYSE (fuente: calendario publicado por NYSE; verificar contra su sitio
# si se amplia el rango). 1-ene-2022 cae en sabado: la NYSE NO cierra el viernes anterior.
NYSE_HOLIDAYS = {
    2020: [(1, 1), (1, 20), (2, 17), (4, 10), (5, 25), (7, 3), (9, 7), (11, 26), (12, 25)],
    2021: [(1, 1), (1, 18), (2, 15), (4, 2), (5, 31), (7, 5), (9, 6), (11, 25), (12, 24)],
    2022: [(1, 17), (2, 21), (4, 15), (5, 30), (6, 20), (7, 4), (9, 5), (11, 24), (12, 26)],
    2023: [(1, 2), (1, 16), (2, 20), (4, 7), (5, 29), (6, 19), (7, 4), (9, 4), (11, 23), (12, 25)],
    2024: [(1, 1), (1, 15), (2, 19), (3, 29), (5, 27), (6, 19), (7, 4), (9, 2), (11, 28), (12, 25)],
    2025: [(1, 1), (1, 9), (1, 20), (2, 17), (4, 18), (5, 26), (6, 19), (7, 4), (9, 1), (11, 27), (12, 25)],
    2026: [(1, 1), (1, 19), (2, 16), (4, 3), (5, 25), (6, 19), (7, 3), (9, 7), (11, 26), (12, 25)],
}


@pytest.mark.parametrize("year", sorted(NYSE_HOLIDAYS))
def test_festivos_nyse_por_ano(year):
    got = {x for x in nd.nyse_holidays(2020, 2026) if x.year == year and x.weekday() < 5}
    assert got == {d(year, m, dd) for m, dd in NYSE_HOLIDAYS[year]}


def test_juneteenth_solo_desde_2022():
    h = nd.nyse_holidays(2020, 2026)
    assert d(2021, 6, 18) not in h and d(2020, 6, 19) not in h and d(2022, 6, 20) in h


@pytest.mark.parametrize("y, expected", [
    (2024, {d(2024, 11, 29), d(2024, 12, 24), d(2024, 7, 3)}),
    (2025, {d(2025, 11, 28), d(2025, 12, 24), d(2025, 7, 3)}),
    (2026, {d(2026, 11, 27), d(2026, 12, 24)}),
])
def test_cierres_anticipados_conocidos(y, expected):
    assert expected <= nd.early_closes(y, y)


def test_cierres_anticipados_solo_dias_habiles():
    assert all(x.weekday() < 5 for x in nd.early_closes(2020, 2026))


# -------------------------------------------------------------------- validate_config
def test_configuracion_por_defecto_es_valida():
    nd.validate_config()


@pytest.mark.parametrize("attr, value", [
    ("SPREAD_POINTS", {"x": -1.0}), ("SPREAD_SENSITIVITY", [-0.5]), ("DELAY_SENSITIVITY", [-1]),
    ("FORCED_CLOSE_MIN", 9 * 60), ("MIN_COVERAGE", 1.5), ("RISK_LEVELS_USD", []),
    ("COMMISSION_USD_PER_LOT", -1.0), ("SL_SLIPPAGE_POINTS", -1.0), ("MIN_LOT", 0.015),
    ("VARIANT_BASE", "Z"),
])
def test_configuracion_invalida_se_rechaza(monkeypatch, attr, value):
    monkeypatch.setattr(nd, attr, value)
    with pytest.raises(ValueError, match="Configuracion invalida"):
        nd.validate_config()


def test_variantes_con_ids_repetidos_o_parametros_absurdos_se_rechazan(monkeypatch):
    base = list(nd.VARIANTS)
    for bad in (base + [("A", "dup", dict(mode="desk"))],
                base + [("Z", "x", dict(mode="desk", target_r=-1.0))],
                base + [("Z", "x", dict(mode="desk", hard_stop=False))],
                base + [("Z", "x", dict(mode="desk", delay=-3))],
                base + [("Z", "x", dict(mode="inexistente"))]):
        monkeypatch.setattr(nd, "VARIANTS", bad)
        with pytest.raises(ValueError):
            nd.validate_config()


def test_las_12_variantes_del_readme_existen_con_la_base_E():
    assert [v[0] for v in nd.VARIANTS] == list("ABCDEFGHIJKL") and nd.VARIANT_BASE == "E"


# ------------------------------------------------------ chequeos de zona horaria (guardias)
def test_chequeos_de_horario_pasan_con_datos_bien_alineados(m1, capsys):
    assert nd.check_session_gap(m1) is True
    assert nd.check_open_jump(m1) is True


def test_chequeo_de_pausa_detecta_datos_corridos_dos_horas(m1):
    shifted = m1.copy()
    shifted.index = shifted.index + timedelta(hours=2)        # 15:59 NY pasa a 17:59
    assert nd.check_session_gap(shifted) is False


def test_chequeo_del_salto_de_apertura_detecta_datos_corridos_una_hora(m1):
    shifted = m1.copy()
    shifted.index = shifted.index + timedelta(hours=1)        # el salto cae a las 10:30 NY
    assert nd.check_open_jump(shifted) is False
