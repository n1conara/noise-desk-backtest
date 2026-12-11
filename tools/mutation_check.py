# -*- coding: utf-8 -*-
"""Prueba de mutacion manual: introduce UN bug a la vez en una copia del script y comprueba
que la suite de pytest falla. Un mutante que SOBREVIVE indica un hueco en los tests.

Uso (desde la raiz del repo):   python tools/mutation_check.py
No modifica noise_desk_backtest.py: trabaja sobre copias temporales.
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = "noise_desk_backtest.py"

MUTANTS = [
    ("TP de compra sin medio spread", "if buy and hi[j] >= tp + half:", "if buy and hi[j] >= tp:"),
    ("salida por ruido en corto usa max", "hit = s.c5[k] > min(lower[k], s.vwap5[k])",
     "hit = s.c5[k] > max(lower[k], s.vwap5[k])"),
    ("el retraso no aplica a la salida por ruido", "pend = j + cfg.delay", "pend = j"),
    ("salida por ruido en la vela de entrada", "pend is None and j > j0 and j % 30",
     "pend is None and j >= j0 and j % 30"),
    ("sigma incluye la sesion actual (lookahead)", ".mean().shift(1)", ".mean()"),
    ("zona horaria EET equivocada", "Europe/Athens", "Europe/Berlin"),
    ("calendario sin Viernes Santo", "USPresidentsDay, GoodFriday, USMemorialDay", "USPresidentsDay, USMemorialDay"),
    ("cobertura minima 50 %", "MIN_COVERAGE = 0.95 ", "MIN_COVERAGE = 0.50 "),
    ("error estandar con ddof=0", "se = float(pnl.std(ddof=1) / math.sqrt(n))", "se = float(pnl.std(ddof=0) / math.sqrt(n))"),
    ("el TP gana al SL en la misma vela",
     "        if cfg.hard_stop:                        # el SL va ANTES que el TP en la misma vela",
     "        if cfg.hard_stop and not (tp is not None and ((buy and hi[j] >= tp + half) or ((not buy) and lo[j] <= tp - half))):"),
    ("prev_close = open del dia", "prev_close = float(c[-1])", "prev_close = float(o[0])"),
    ("banda superior usa min en vez de max",
     "ref_hi = s.day_open if np.isnan(s.prev_close) else max(s.day_open, s.prev_close)",
     "ref_hi = s.day_open if np.isnan(s.prev_close) else min(s.day_open, s.prev_close)"),
    ("breakeven arma con 2R", "fav >= cfg.be_r * R", "fav >= 2 * R"),
    ("la salida no paga medio spread", 'exit_px = o[j] - half if buy else o[j] + half\n            outcome = "cierre_forzoso"',
     'exit_px = o[j]\n            outcome = "cierre_forzoso"'),
]


def run_suite(workdir: pathlib.Path):
    r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
                       cwd=workdir, capture_output=True, text=True)
    failed = next((ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")), "")
    return r.returncode, failed


def main() -> int:
    src = (ROOT / SCRIPT).read_text(encoding="utf-8")
    survivors = 0
    for name, old, new in MUTANTS:
        if old not in src:
            print(f"[NO APLICA ] {name}  (el texto original ya no existe: actualiza el mutante)")
            continue
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            shutil.copytree(ROOT / "tests", td / "tests", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(ROOT / "pytest.ini", td / "pytest.ini")
            (td / SCRIPT).write_text(src.replace(old, new, 1), encoding="utf-8")
            code, failed = run_suite(td)
        if code == 0:
            survivors += 1
            print(f"[SOBREVIVE ] {name}   <-- hueco en los tests")
        else:
            print(f"[detectado ] {name}   ({failed.split(' - ')[0].replace('FAILED ', '')})")
    print(f"\n{len(MUTANTS) - survivors}/{len(MUTANTS)} mutantes detectados")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
