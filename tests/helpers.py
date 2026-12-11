# -*- coding: utf-8 -*-
"""Constructores de sesiones fabricadas a mano (mismo estilo que el self_test del script)."""
from datetime import date

import numpy as np

import noise_desk_backtest as nd


def mk_session(patch=None, base=100.0, prev_close=None, use_vol=True, vol=None):
    """Sesion plana en `base` (390 velas de 1m); `patch(o, hi, lo, c)` la modifica."""
    o = np.full(nd.SESSION_MIN, base, dtype=float)
    hi, lo, c = o.copy(), o.copy(), o.copy()
    if patch:
        patch(o, hi, lo, c)
    v = np.ones(nd.SESSION_MIN) if vol is None else vol
    return nd.make_session(date(2024, 1, 2), 0, o, hi, lo, c, v,
                           base if prev_close is None else prev_close, use_vol)


def flat_from(i, price):
    def f(o, hi, lo, c):
        o[i:] = hi[i:] = lo[i:] = c[i:] = price
    return f


def setv(name, idx, val):
    def f(o, hi, lo, c):
        {"o": o, "h": hi, "l": lo, "c": c}[name][idx] = val
    return f


def both(*fs):
    def f(o, hi, lo, c):
        for g in fs:
            g(o, hi, lo, c)
    return f
