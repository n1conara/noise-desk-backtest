# -*- coding: utf-8 -*-
"""Cargador de datos: formatos reconocidos, conversion de horario EET -> UTC y empalme v2."""
import numpy as np
import pandas as pd
import pytest

import noise_desk_backtest as nd
from synth import synth_m1, to_dukascopy_csv

DUKA_HEADER = "Time (EET);Open;High;Low;Close;Volume\n"


def write(path, text, encoding="utf-8"):
    path.write_text(text, encoding=encoding)
    return str(path)


def utc(ts):
    return pd.Timestamp(ts, tz="UTC")


# ------------------------------------------------------------------ horario EET -> UTC
@pytest.mark.parametrize("eet, expected_utc, why", [
    ("2024.01.02 16:30:00", "2024-01-02 14:30", "invierno: EET = UTC+2"),
    ("2024.07.02 16:30:00", "2024-07-02 13:30", "verano: EEST = UTC+3"),
    ("2024.03.12 15:30:00", "2024-03-12 13:30", "semana en que EEUU ya cambio de hora y Europa no"),
    ("2024.04.02 16:30:00", "2024-04-02 13:30", "ambos en horario de verano"),
])
def test_conversion_eet_a_utc(tmp_path, eet, expected_utc, why):
    f = write(tmp_path / "d.csv", DUKA_HEADER + f"{eet};17000,5;17001,0;16999,5;17000,5;10,0\n")
    assert nd.load_data(f).index[0] == utc(expected_utc), why


@pytest.mark.parametrize("eet", ["2024.01.02 16:30:00", "2024.07.02 16:30:00",
                                 "2024.03.12 15:30:00",    # EEUU ya en verano, Europa aun no
                                 "2024.10.30 15:30:00"])   # Europa ya en invierno, EEUU aun no
def test_la_apertura_cae_a_las_0930_ny_tambien_en_las_semanas_de_desfase_de_dst(tmp_path, eet):
    f = write(tmp_path / "d.csv", DUKA_HEADER + f"{eet};1,0;1,0;1,0;1,0;1,0\n")
    assert nd.load_data(f).index.tz_convert("America/New_York")[0].strftime("%H:%M") == "09:30"


def test_hora_ambigua_del_fin_de_dst_se_descarta(tmp_path):
    # 2024-10-27 03:00-03:59 EET ocurre dos veces; el cargador la marca NaT y la elimina.
    f = write(tmp_path / "d.csv", DUKA_HEADER
              + "2024.10.27 03:30:00;1,0;1,0;1,0;1,0;1,0\n2024.10.27 05:30:00;1,0;1,0;1,0;1,0;1,0\n")
    assert list(nd.load_data(f).index) == [utc("2024-10-27 03:30")]


# --------------------------------------------------------------------- formatos de archivo
def test_formato_dukascopy_punto_y_coma_con_decimal_coma(tmp_path):
    f = write(tmp_path / "d.csv", DUKA_HEADER + "2024.01.02 16:30:00;17000,5;17001,0;16999,5;17000,25;123,4\n")
    df = nd.load_data(f)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.iloc[0].tolist() == [17000.5, 17001.0, 16999.5, 17000.25, 123.4]


def test_formato_jforex4_con_coma_de_campo_y_decimal(tmp_path):
    f = write(tmp_path / "d.csv",
              "Time (EET),Open,High,Low,Close,Volume\n"
              "2024.01.02 16:30:00,17000,5,17001,0,16999,5,17000,25,123,4\n"
              "2024.01.02 16:31:00,17000,25,17002,0,17000,0,17001,5,50,0\n")
    df = nd.load_data(f)
    assert df.iloc[0].tolist() == [17000.5, 17001.0, 16999.5, 17000.25, 123.4]
    assert df.iloc[1]["close"] == 17001.5


def test_jforex4_filas_con_numero_de_campos_inesperado_se_descartan_en_silencio(tmp_path):
    # Documenta un riesgo: una fila donde algun valor no trae decimales (p. ej. "17000" en vez
    # de "17000,0") tiene menos tokens y se pierde SIN aviso. En los datos reales de Nico el
    # conteo de velas coincide (2,132,263), pero el cargador no lo comprueba.
    f = write(tmp_path / "d.csv",
              "Time (EET),Open,High,Low,Close,Volume\n"
              "2024.01.02 16:30:00,17000,5,17001,0,16999,5,17000,25,123,4\n"
              "2024.01.02 16:31:00,17000,17001,0,16999,5,17000,25,50,0\n")
    assert len(nd.load_data(f)) == 1


def test_formato_tradingview_epoch_e_iso(tmp_path):
    epoch = write(tmp_path / "e.csv", "time,open,high,low,close,Volume\n1704205800,17000.5,17001,16999.5,17000.5,123\n")
    iso = write(tmp_path / "i.csv", "time,open,high,low,close,Volume\n2024-01-02T14:30:00Z,17000.5,17001,16999.5,17000.5,123\n")
    assert nd.load_data(epoch).index[0] == utc("2024-01-02 14:30")
    assert nd.load_data(iso).index[0] == utc("2024-01-02 14:30")


def test_sin_columna_de_volumen_se_usa_proxy_uniforme(tmp_path):
    f = write(tmp_path / "d.csv", "time,open,high,low,close\n1704205800,1,2,0.5,1.5\n")
    assert nd.load_data(f)["volume"].tolist() == [1.0]


def test_fechas_fuera_de_rango_levantan_error(tmp_path):
    f = write(tmp_path / "d.csv", DUKA_HEADER + "1999.01.04 10:00:00;1,0;1,0;1,0;1,0;1,0\n")
    with pytest.raises(ValueError, match="fuera de rango"):
        nd.load_data(f)


def test_ordena_y_deduplica_quedandose_con_la_ultima(tmp_path):
    f = write(tmp_path / "d.csv", DUKA_HEADER
              + "2024.01.02 16:31:00;2,0;2,0;2,0;2,0;1,0\n"
              + "2024.01.02 16:30:00;1,0;1,0;1,0;1,0;1,0\n"
              + "2024.01.02 16:31:00;3,0;3,0;3,0;3,0;1,0\n")
    df = nd.load_data(f)
    assert df.index.is_monotonic_increasing and len(df) == 2 and df["close"].tolist() == [1.0, 3.0]


def test_ida_y_vuelta_con_el_csv_sintetico(tmp_path, m1):
    f = str(tmp_path / "sint.csv")
    to_dukascopy_csv(m1, f)
    back = nd.load_data(f)
    assert len(back) == len(m1)
    assert (back.index == m1.index).all()
    np.testing.assert_allclose(back["close"].to_numpy(), m1["close"].to_numpy())


# ---------------------------------------------------------------------- empalme con v2
def test_empalme_v2_usa_la_vela_del_v2_en_los_solapes(tmp_path):
    (tmp_path / "NAS100").mkdir()
    write(tmp_path / "NAS100" / "NAS100 1m.csv", DUKA_HEADER
          + "2024.01.02 16:30:00;1,0;1,0;1,0;1,0;1,0\n2024.01.02 16:31:00;2,0;2,0;2,0;2,0;1,0\n")
    write(tmp_path / "NAS100_1m_v2.csv", DUKA_HEADER
          + "2024.01.02 16:31:00;9,0;9,0;9,0;9,0;1,0\n2024.01.02 16:32:00;3,0;3,0;3,0;3,0;1,0\n")
    df = nd.load_data_combined(str(tmp_path), "NAS100", "1m")
    assert df["close"].tolist() == [1.0, 9.0, 3.0] and df.index.is_monotonic_increasing


def test_sin_v2_devuelve_solo_el_historico(tmp_path):
    write(tmp_path / "NAS100 1m.csv", DUKA_HEADER + "2024.01.02 16:30:00;1,0;1,0;1,0;1,0;1,0\n")
    assert len(nd.load_data_combined(str(tmp_path), "NAS100", "1m")) == 1


def test_archivo_inexistente_levanta_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        nd.load_data_combined(str(tmp_path), "NAS100", "1m")


# ------------------------------------------------------------ utilidades de tiempo/validacion
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_index_ns_normaliza_la_unidad_interna(unit):
    idx = pd.DatetimeIndex(["2024-01-02 14:30:00"], tz="UTC").as_unit(unit)
    assert nd.index_ns(idx)[0] == 1704205800 * 10 ** 9


@pytest.mark.parametrize("day, expected", [("2024-01-02", "2024-01-02 14:30"), ("2024-07-02", "2024-07-02 13:30"),
                                           ("2024-03-12", "2024-03-12 13:30"), ("2024-03-04", "2024-03-04 14:30")])
def test_apertura_09_30_ny_en_utc(day, expected):
    ts = nd._local_to_utc_ns(nd.TZ_NY, pd.Timestamp(day).date(), 9, 30)
    assert ts == utc(expected).value


def test_check_timeframe_acepta_1m_y_rechaza_1h(m1, capsys):
    assert nd.check_timeframe(m1) is True
    hourly = m1.iloc[::60]
    assert nd.check_timeframe(hourly) is False
    assert "NO son de 1 minuto" in capsys.readouterr().out
