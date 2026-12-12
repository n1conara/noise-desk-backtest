# -*- coding: utf-8 -*-
"""Regenera dashboard/public/demo/*.csv ejecutando el pipeline sobre velas SINTETICAS (sin edge).
Uso, desde la raiz del repo:   python tools/make_demo_data.py
"""
import contextlib, io, pathlib, shutil, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import noise_desk_backtest as nd
from synth import synth_m1, to_dukascopy_csv

with tempfile.TemporaryDirectory() as td:
    data, out = pathlib.Path(td, "data"), pathlib.Path(td, "out")
    data.mkdir()
    to_dukascopy_csv(synth_m1(), str(data / "NAS100 1m.csv"))
    nd.BASE_PATH, nd.OUTPUT_DIR, nd.IN_SAMPLE_END_DATE = str(data), str(out), "2024-05-15"
    with contextlib.redirect_stdout(io.StringIO()):
        nd.main()
    dest = ROOT / "dashboard" / "public" / "demo"
    dest.mkdir(parents=True, exist_ok=True)
    for k in ("summary", "yearly", "sensitivity", "delay", "forward"):
        shutil.copy(out / f"NOISEDESK_NAS100_v1_{k}.csv", dest / f"{k}.csv")
print("Datos de ejemplo regenerados en", dest)
