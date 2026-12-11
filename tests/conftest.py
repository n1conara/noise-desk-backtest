# -*- coding: utf-8 -*-
import pytest

import noise_desk_backtest as nd
from synth import synth_m1

CNT_KEYS = ("dias", "festivo", "cierre_anticipado", "cobertura", "validas")


def build(m1):
    cnt = {k: 0 for k in CNT_KEYS}
    sessions = nd.build_sessions(nd.Market(m1), nd.get_trading_dates(m1), cnt)
    return sessions, cnt


@pytest.fixture(scope="session")
def m1():
    return synth_m1()


@pytest.fixture(scope="session")
def built(m1):
    return build(m1)


@pytest.fixture(scope="session")
def sessions(built):
    return built[0]


@pytest.fixture(scope="session")
def backtest_df(sessions):
    """Backtest completo sobre datos sinteticos con una rejilla de spreads reducida."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(nd, "SPREAD_SENSITIVITY", [0.0, 1.0])
        return nd.run_backtest(sessions)
