#!/usr/bin/env python3
"""
run_separate_magnification.py -- the 3-D ray-tracing figures of the paper again, with the packets drawn with a larger
magnification ALONG the direction of motion than across it (VIS_LONG_SEPARATE in the two programs), saved in
../results/run_separate_magnification/ with exactly the same file names as in the paper.

  gr_6000km_overview_timeseries.pdf            pulse 1, GR R_S = 6000 km
  optical_1cm_overview_timeseries.pdf          pulse 1, optical r_s = 1 cm
  optical_10cm_overview_timeseries.pdf         pulse 1, optical r_s = 10 cm
  pulse2_optical_1cm_overview_timeseries.pdf   pulse 2, optical r_s = 1 cm (length ~ width: a single magnification)

pulse 1: sigma_L = 30 um (100 fs) x sigma_W = 2 mm;  pulse 2: sigma_L = 300 um (1 ps) x sigma_W = 0.632 mm.
Usage:  python run_separate_magnification.py   (~2 min)
"""
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_paper_pulses import (PULSES, LAM0_NM, SIZE_AXIS, COLOUR_STRETCH, lam_sigma_nm, hms, GR, OPT)  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "run_separate_magnification")


def pulse_args(key):
    _, _, L, Wd = next(p for p in PULSES if p[0] == key)
    return ["--packet-length", f"{L:.6g}", "--packet-width", f"{Wd:.6g}", "--lam0", f"{LAM0_NM:g}",
            "--lam-sigma", f"{lam_sigma_nm(L):.6g}", "--colour-stretch", COLOUR_STRETCH,
            "--size-axis", SIZE_AXIS, "--combine", "--vis-long-separate"]


JOBS = [  # (label, script, args, {file written: final name})
    ("pulse 1: GR 6000 km", GR, ["--bh-size", "3e12"] + pulse_args("1"),
     {"gr_overview_timeseries.pdf": "gr_6000km_overview_timeseries.pdf"}),
    ("pulse 1: optical 1 cm", OPT, ["--bh-size", "5e3"] + pulse_args("1"),
     {"optical_overview_timeseries.pdf": "optical_1cm_overview_timeseries.pdf"}),
    ("pulse 1: optical 10 cm", OPT, ["--bh-size", "5e4"] + pulse_args("1"),
     {"optical_overview_timeseries.pdf": "optical_10cm_overview_timeseries.pdf"}),
    ("pulse 2: optical 1 cm", OPT, ["--bh-size", "5e3"] + pulse_args("2"),
     {"optical_overview_timeseries.pdf": "pulse2_optical_1cm_overview_timeseries.pdf"}),
]


def main():
    dry = "--dry-run" in sys.argv
    runs = os.path.join(OUT, "_runs")
    if not dry:
        os.makedirs(runs, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")
    t_all, failed = time.time(), []
    for k, (label, script, args, files) in enumerate(JOBS, 1):
        run_dir = os.path.join(runs, f"{k:02d}")
        cmd = [sys.executable, os.path.join(HERE, script)] + args + ["--outdir", run_dir]
        print("=" * 100 + f"\n[{k}/{len(JOBS)}] {label}\n  $ " + " ".join(cmd) + "\n" + "=" * 100, flush=True)
        if dry:
            continue
        shutil.rmtree(run_dir, ignore_errors=True)
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=HERE, env=env).returncode
        for src, dst in files.items():
            s = os.path.join(run_dir, src)
            if rc == 0 and os.path.isfile(s):
                shutil.copy2(s, os.path.join(OUT, dst))
                print(f"  -> {os.path.join(OUT, dst)}")
            else:
                failed.append(dst)
                print(f"  !! {dst} not produced (exit code {rc})")
        print(f"  done in {hms(time.time() - t0)} (total {hms(time.time() - t_all)})\n", flush=True)
    if dry:
        return
    if not failed:
        shutil.rmtree(runs, ignore_errors=True)
    print(f"Finished in {hms(time.time() - t_all)}; files in {OUT}" + (f"\nFAILED: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
