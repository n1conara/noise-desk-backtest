# -*- coding: utf-8 -*-
"""Integracion sobre velas sinteticas: invariantes del backtest, causalidad y main() completo.

Sin edge: aqui NO se afirma rentabilidad, solo que el pipeline respeta sus reglas y que el
test ciego no se mezcla con la muestra de comparacion.
"""
import os

import numpy as np
import pandas as pd
import pytest

import noise_desk_backtest as nd
from conftest import build
from synth import ny_clock, to_dukascopy_csv

NS = 10 ** 9


# ------------------------------------------------------------------ invariantes de trades
def test_hay_trades_en_todas_las_variantes_y_spreads(backtest_df):
    assert set(backtest_df["variant"]) == set("ABCDEFGHIJKL")
    assert set(backtest_df["spread"]) == {0.0, 1.0, 2.5}


def test_todo_outcome_esta_en_RESOLVED(backtest_df):
    # Si el motor emitiera una etiqueta nueva, main() descartaria esos trades sin avisar.
    assert set(backtest_df["outcome"]) <= set(nd.RESOLVED)


def test_invariantes_por_trade(backtest_df):
    df = backtest_df
    assert (df["risk"] > 0).all() and (df["mfe_r"] >= 0).all()
    assert (df["exit_ts"] >= df["entry_ts"]).all()
    buy = df["direction"] == "buy"
    # perdidas: nunca mejores que -1R (un gap puede dejarlas peores)
    loss = df["outcome"] == "loss"
    assert (df.loc[loss, "pnl_r"] <= -1.0 + 1e-9).all()
    # wins: nunca por debajo de lo que paga el target
    win = df[df["outcome"] == "win"]
    tgt = np.where(win["direction"] == "buy", win["tp"] - win["entry_fill"], win["entry_fill"] - win["tp"])
    assert (win["pnl_r"].to_numpy() >= tgt / win["risk"].to_numpy() - 1e-9).all()
    # breakeven: nunca gana (puede perder un poco si hay gap en contra)
    assert (df.loc[df["outcome"] == "be", "pnl_r"] <= 1e-9).all()
    assert set(df["kind"]) <= {"agree", "override", "noise", "orb"}
    assert buy.any() and (~buy).any()


def test_horarios_de_entrada_y_salida_en_ny(backtest_df):
    df = backtest_df
    ny_in = df["entry_ts"].dt.tz_convert(nd.TZ_NY)
    ny_out = df["exit_ts"].dt.tz_convert(nd.TZ_NY)
    mod_in, mod_out = ny_in.dt.hour * 60 + ny_in.dt.minute, ny_out.dt.hour * 60 + ny_out.dt.minute
    orb = df["kind"] == "orb"
    assert (mod_in[orb] == 9 * 60 + 35).all()                       # ORB: tras la 1a vela de 5m
    assert (mod_in[~orb] >= 10 * 60).all() and (mod_in[~orb] <= 15 * 60 + 30).all()
    assert (mod_out <= 15 * 60 + 55).all()                          # nada sobrevive al cierre forzoso


def test_tipos_de_entrada_por_variante(backtest_df):
    kinds = backtest_df.groupby("variant")["kind"].agg(set)
    assert kinds["A"] == {"orb"} and kinds["B"] == {"orb"}
    assert kinds["C"] == {"noise"} and kinds["D"] == {"noise"}
    assert kinds["G"] <= {"agree"}                                  # sin override
    assert "override" in kinds["E"] or "agree" in kinds["E"]


def test_limite_diario_y_un_solo_trade_abierto_a_la_vez(backtest_df):
    for (variant, spread, day), g in backtest_df.groupby(["variant", "spread", "date"]):
        cfg = nd.make_cfg(**dict(next(ov for vid, _, ov in nd.VARIANTS if vid == variant)))
        assert len(g) <= (1 if cfg.mode == "orb" else cfg.max_trades)
        g = g.sort_values("entry_ts")
        assert (g["entry_ts"].iloc[1:].to_numpy() > g["exit_ts"].iloc[:-1].to_numpy()).all()


def test_mas_spread_nunca_mejora_un_mismo_trade_orb(backtest_df):
    # Sobre el MISMO trade (variante B, mismo dia), mas spread solo puede restar en R.
    g = backtest_df[(backtest_df["variant"] == "B")]
    a, b = g[g["spread"] == 0.0].set_index("date")["pnl_r"], g[g["spread"] == 1.0].set_index("date")["pnl_r"]
    common = a.index.intersection(b.index)
    assert len(common) > 20 and (b.loc[common] <= a.loc[common] + 1e-9).all()


# ------------------------------------------------------------------------- causalidad
def _all_rows(sessions):
    rows = []
    for vid, _, ov in nd.VARIANTS:
        cfg = nd.make_cfg(**ov)
        sigma = nd.noise_sigma(sessions, cfg.lookback)
        for S in (0.0, 1.0):
            for r in nd.run_variant(sessions, sigma, cfg, S):
                rows.append((vid, S, r["date"], r["direction"], r["kind"], r["entry_ns"], r["exit_ns"],
                             r["entry_fill"], r["sl"], r["pnl_r"], r["outcome"]))
    return rows


def test_truncar_los_datos_futuros_no_cambia_los_trades_pasados(m1, sessions):
    cut = sessions[80].date
    part, _ = build(m1[ny_clock(m1)[0] <= cut])
    full_rows = [r for r in _all_rows(sessions) if r[2] <= cut]
    assert len(full_rows) > 100
    assert _all_rows(part) == full_rows


def test_alterar_los_precios_futuros_no_cambia_los_trades_pasados(m1, sessions):
    cut = sessions[80].date
    future = ny_clock(m1)[0] > cut
    altered = m1.copy()
    altered.loc[future, ["open", "high", "low", "close"]] *= 1.37
    altered.loc[future, "volume"] = 0.0
    alt_sessions, _ = build(altered)
    old = [r for r in _all_rows(sessions) if r[2] <= cut]
    assert [r for r in _all_rows(alt_sessions) if r[2] <= cut] == old


# --------------------------------------------------------------------- main() completo
@pytest.fixture(scope="module")
def run_main(tmp_path_factory, m1):
    """Corre main() con CSV Dukascopy sintetico y un corte in-sample a mitad de la muestra."""
    root = tmp_path_factory.mktemp("noise_desk")
    data = root / "data"
    data.mkdir()
    to_dukascopy_csv(m1, str(data / "NAS100 1m.csv"))
    out = root / "out"
    end = "2024-05-15"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(nd, "BASE_PATH", str(data))
        mp.setattr(nd, "OUTPUT_DIR", str(out))
        mp.setattr(nd, "IN_SAMPLE_END_DATE", end)
        mp.setattr(nd, "SPREAD_SENSITIVITY", [0.0, 1.0, 2.0])
        mp.setattr(nd, "DELAY_SENSITIVITY", [0, 5])
        nd.main()
    return out, pd.Timestamp(end).date()


def read(out, name):
    return pd.read_csv(out / f"NOISEDESK_NAS100_v1_{name}.csv")


def test_main_escribe_todos_los_csv(run_main):
    out, _ = run_main
    for name in ("trades", "summary", "yearly", "sensitivity", "delay", "forward"):
        assert (out / f"NOISEDESK_NAS100_v1_{name}.csv").exists(), name


def test_contrato_de_columnas_de_los_csv(run_main):
    # Contrato que consume el panel web: si cambia un nombre, este test avisa.
    out, _ = run_main
    assert {"spread_name", "spread", "vid", "name", "n", "wr", "ev", "ci_lo", "ci_hi", "pf",
            "tot_r", "maxdd_r", "t_day", "yrs_pos", "yrs", "risk_med"} <= set(read(out, "summary"))
    assert {"variant", "spread", "ev", "breakeven_spread"} == set(read(out, "sensitivity"))
    assert {"delay_min", "n", "wr", "ev", "ci_lo", "ci_hi", "tot_r"} == set(read(out, "delay"))
    assert {"spread_name", "spread", "variant", "n", "wr", "ev", "ci_lo", "ci_hi", "tot_r"} == set(read(out, "forward"))
    y = read(out, "yearly")
    assert {"variant", "spread_name", "spread"} <= set(y) and any(c.isdigit() for c in y.columns)
    assert {"date", "direction", "kind", "entry_fill", "sl", "tp", "risk", "outcome", "pnl_r", "mfe_r",
            "entry_ts", "exit_ts", "variant", "spread", "year"} <= set(read(out, "trades"))


def test_summary_solo_usa_trades_in_sample(run_main):
    out, end = run_main
    tr = read(out, "trades")
    tr["date"] = pd.to_datetime(tr["date"]).dt.date
    summ = read(out, "summary")
    for _, row in summ.iterrows():
        g = tr[(tr["variant"] == row["vid"]) & (tr["spread"] == row["spread"])
               & (tr["date"] <= end) & tr["outcome"].isin(nd.RESOLVED)]
        assert len(g) == row["n"]
        assert g["pnl_r"].mean() == pytest.approx(row["ev"])


def test_forward_solo_usa_trades_posteriores_al_corte(run_main):
    out, end = run_main
    tr = read(out, "trades")
    tr["date"] = pd.to_datetime(tr["date"]).dt.date
    fwd = read(out, "forward")
    assert len(fwd) > 0
    for _, row in fwd.iterrows():
        g = tr[(tr["variant"] == row["variant"]) & (tr["spread"] == row["spread"])
               & (tr["date"] > end) & tr["outcome"].isin(nd.RESOLVED)]
        assert len(g) == row["n"]


def test_el_retraso_cero_coincide_con_la_variante_base(run_main):
    out, end = run_main
    d0 = read(out, "delay").set_index("delay_min").loc[0]
    summ = read(out, "summary")
    base = summ[(summ["vid"] == nd.VARIANT_BASE) & (summ["spread"] == nd.SPREAD_POINTS["optimista"])].iloc[0]
    assert d0["n"] == base["n"] and d0["ev"] == pytest.approx(base["ev"])
