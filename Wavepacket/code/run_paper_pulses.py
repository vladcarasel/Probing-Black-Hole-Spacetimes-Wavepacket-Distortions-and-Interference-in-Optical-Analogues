#!/usr/bin/env python3
"""
run_paper_pulses.py -- the paper figures again, for two realistic laser pulses, in ONE folder (one sub-folder per
pulse).  Same programs, same figures and the same naming convention as run_paper_figures.py; only the pulse and
the black-hole sizes change (everything else is whatever is set at the top of each program).

PULSES (rms sizes; spectrum transform-limited, i.e. the narrowest spectrum such a short pulse can have:
        sigma_lambda = lambda0^2 / (4 pi sigma_L), lambda0 = 550 nm)
  pulse 1   sigma_L = 30 um  (100 fs)   x  sigma_W = sigma_H = 2 mm        sigma_lambda = 0.80 nm
  pulse 2   sigma_L = 300 um (1 ps)     x  sigma_W = sigma_H = 0.632 mm    sigma_lambda = 0.080 nm
            (10x longer, same volume sigma_L sigma_W^2, i.e. same energy at the same peak intensity)

BLACK HOLES (R_S = 2M).  Optical holes large enough for a mm-wide pulse (width / R_S = 0.2 and 0.02, as the
1.5 um pulse had with the 5 and 50 um holes), still lab-sized; the physical holes keep the old mapping
R_S(physical) / R_S(optical) = 3 km / 5 um = 6e8:
  optical   R_S = 1 cm   (M = 5e3 um)    <->  physical R_S = 6000 km   (M = 3e12 um)
  optical   R_S = 10 cm  (M = 5e4 um)    <->  physical R_S = 60000 km  (M = 3e13 um)

FILES (in <out>/pulse1_30um_x_2mm/ and <out>/pulse2_300um_x_0.63mm/):
  gr_6000km_overview.pdf  gr_6000km_overview_timeseries.pdf  gr_6000km_timeseries.pdf     (+ the same for 60000km)
  optical_1cm_overview.pdf  optical_1cm_overview_timeseries.pdf  optical_1cm_timeseries.pdf
  optical_1cm_dephasing.pdf                                                                (+ the same for 10cm)
  comparison_6000km_1cm.pdf (packets)   comparison_6000km_1cm_graphs.pdf (black-hole size sweep)
  parameters.txt
The packet-size time series use a log axis (--size-axis log): sigma_L (tens of um) and sigma_W (tens of mm) differ
by three decades.  The spectra are so narrow that their true colours are all the same green, so the colours are
stretched over violet..red (--colour-stretch on: lambda0 +- 2 sigma -> violet..red); every colour bar shows the
stretched colours next to the true ones, with the ticks in real nm.  In GR the colour is then the emitted wavelength
(the local shift is printed on the snapshots).  The coherent-wave figures (coherent_wavepacket_3d.py) are NOT made: a mm-wide pulse resolved at
550 nm needs ~1e12 voxels.

Usage:
  python run_paper_pulses.py                    # everything (~5-10 min)
  python run_paper_pulses.py --pulses 1         # one pulse only
  python run_paper_pulses.py --only gr opt      # subset of: gr  opt  same
  python run_paper_pulses.py --dry-run          # only print the commands
  python run_paper_pulses.py --keep-runs        # also keep each program's full output folder
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GR = "gr_wavepacket_3d.py"
OPT = "optical_wavepacket_3d.py"
SAME = "same_packet_two_black_holes.py"

# ---------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------
LAM0_NM = 550.0
C_UM_PER_FS = 0.299792458
FOURIER_MARGIN = 1.001        # spectrum 0.1 % wider than the Fourier limit (avoids a rounding "shorter than" warning)

PULSES = [  # (key, folder, rms length [um], rms width [um])
    ("1", "pulse1_30um_x_2mm", 30.0, 2000.0),
    ("2", "pulse2_300um_x_0.63mm", 300.0, math.sqrt(30.0 * 2000.0 ** 2 / 300.0)),   # same sigma_L sigma_W^2
]
GR_SIZES = [(3e12, "gr_6000km"), (3e13, "gr_60000km")]          # M [um]
OPT_SIZES = [(5e3, "optical_1cm"), (5e4, "optical_10cm")]
SAME_SIZES = [(3e12, 5e3, "comparison_6000km_1cm")]            # (real M, optical M, name)
# black-hole size sweep of the comparison (M [um]): optical R_S = 1, 2, 4, 10, 20 cm (the program simulates the
# optical device only up to R_S = 20 cm), then physical holes R_S = 10 m ... 6000 km
SWEEP = "5e3,1e4,2e4,5e4,1e5,5e6,5e8,5e10,3e12"
SIZE_AXIS = "log"
COLOUR_STRETCH = "on"


def lam_sigma_nm(length_um):
    return FOURIER_MARGIN * LAM0_NM ** 2 / (4.0 * math.pi * length_um * 1e3)


def build_jobs(pulses):
    """(pulse folder, group, label, script, args, outdir flag, {file written: final name})"""
    jobs = []
    for key, folder, L, Wd in pulses:
        pk = ["--packet-length", f"{L:.6g}", "--packet-width", f"{Wd:.6g}",
              "--lam0", f"{LAM0_NM:g}", "--lam-sigma", f"{lam_sigma_nm(L):.6g}"]
        pk = pk + ["--colour-stretch", COLOUR_STRETCH]
        for M, tag in GR_SIZES:
            jobs.append((folder, "gr", f"{tag} (separate)", GR,
                         ["--bh-size", f"{M:g}", "--no-combine", "--size-axis", SIZE_AXIS] + pk, "--outdir",
                         {"gr_overview.pdf": f"{tag}_overview.pdf", "gr_timeseries.pdf": f"{tag}_timeseries.pdf"}))
            jobs.append((folder, "gr", f"{tag} (combined)", GR,
                         ["--bh-size", f"{M:g}", "--combine", "--size-axis", SIZE_AXIS] + pk, "--outdir",
                         {"gr_overview_timeseries.pdf": f"{tag}_overview_timeseries.pdf"}))
        for M, tag in OPT_SIZES:
            jobs.append((folder, "opt", f"{tag} (separate)", OPT,
                         ["--bh-size", f"{M:g}", "--no-combine", "--size-axis", SIZE_AXIS] + pk, "--outdir",
                         {"optical_overview.pdf": f"{tag}_overview.pdf",
                          "optical_timeseries.pdf": f"{tag}_timeseries.pdf",
                          "optical_dephasing.pdf": f"{tag}_dephasing.pdf"}))
            jobs.append((folder, "opt", f"{tag} (combined)", OPT,
                         ["--bh-size", f"{M:g}", "--combine", "--size-axis", SIZE_AXIS] + pk, "--outdir",
                         {"optical_overview_timeseries.pdf": f"{tag}_overview_timeseries.pdf"}))
        for M_real, M_opt, name in SAME_SIZES:
            jobs.append((folder, "same", name, SAME,
                         ["--real-bh-size", f"{M_real:g}", "--opt-bh-size", f"{M_opt:g}", "--sweep", SWEEP] + pk,
                         "--outdir",
                         {"same_packet_two_black_holes.pdf": f"{name}.pdf",
                          "same_packet_size_sweep.pdf": f"{name}_graphs.pdf"}))
    return jobs


def write_parameters(path, key, L, Wd):
    s = lam_sigma_nm(L)
    with open(path, "w") as fh:
        fh.write(f"Pulse {key}\n")
        fh.write(f"  rms length  sigma_L = {L:g} um  (rms duration {L / C_UM_PER_FS:.4g} fs)\n")
        fh.write(f"  rms widths  sigma_W = sigma_H = {Wd:.4g} um\n")
        fh.write(f"  spectrum    lambda0 = {LAM0_NM:g} nm, rms {s:.4g} nm (transform-limited: lambda0^2 / (4 pi sigma_L), "
                 f"x{FOURIER_MARGIN:g})\n\n")
        fh.write("Black holes (R_S = 2M); physical / optical = 6e8 (as 3 km / 5 um before)\n")
        for (Mo, to), (Mg, tg) in zip(OPT_SIZES, GR_SIZES):
            fh.write(f"  {to:<14} M = {Mo:g} um (R_S = {2 * Mo / 1e4:g} cm)   <->   {tg:<11} M = {Mg:g} um "
                     f"(R_S = {2 * Mg / 1e9:g} km)\n")
        fh.write(f"\ncomparison size sweep, M [um]: {SWEEP}\n")
        fh.write("All other parameters: as set at the top of each program (b = 8 R_S, start 30 R_S, T_MAX, device "
                 "edge, Cauchy A/B, ...).\n")


def hms(s):
    s = int(round(s))
    return f"{s // 3600:d}h{s % 3600 // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60:d}m{s % 60:02d}s"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(HERE, "..", "results", "run_paper_pulses"), help="output folder")
    p.add_argument("--pulses", nargs="+", choices=[k for k, *_ in PULSES], default=None, help="default: all")
    p.add_argument("--only", nargs="+", choices=["gr", "opt", "same"], default=None, help="default: all")
    p.add_argument("--keep-runs", action="store_true", help="keep each program's full output in <out>/_runs")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = p.parse_args()

    out = os.path.abspath(a.out)
    runs = os.path.join(out, "_runs")
    pulses = [q for q in PULSES if a.pulses is None or q[0] in a.pulses]
    jobs = [j for j in build_jobs(pulses) if a.only is None or j[1] in a.only]
    missing = sorted({j[3] for j in jobs if not os.path.isfile(os.path.join(HERE, j[3]))})
    if missing:
        sys.exit("Not found next to this file: " + ", ".join(missing))

    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")          # no plot windows; figures are only written to files
    if not a.dry_run:
        os.makedirs(runs, exist_ok=True)
        for key, folder, L, Wd in pulses:
            os.makedirs(os.path.join(out, folder), exist_ok=True)
            write_parameters(os.path.join(out, folder, "parameters.txt"), key, L, Wd)
    print(f"Output folder: {out}\n{len(jobs)} runs\n")

    t_all = time.time()
    failed, copied = [], []
    for k, (folder, group, label, script, args, outflag, files) in enumerate(jobs, 1):
        run_dir = os.path.join(runs, f"{k:02d}_{folder}_{os.path.splitext(script)[0]}_{label.split()[0]}_"
                                     + ("combined" if "--combine" in args else "separate"))
        cmd = [sys.executable, os.path.join(HERE, script)] + args + [outflag, run_dir]
        print("=" * 110)
        print(f"[{k}/{len(jobs)}] {folder}: {script}: {label}")
        print("  $ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        print("=" * 110, flush=True)
        if a.dry_run:
            for src, dst in files.items():
                print(f"  {src:34s} -> {folder}/{dst}")
            continue
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=HERE, env=env).returncode
        ok = rc == 0
        for src, dst in files.items():
            s = os.path.join(run_dir, src)
            if ok and os.path.isfile(s):
                shutil.copy2(s, os.path.join(out, folder, dst))
                copied.append(f"{folder}/{dst}")
                print(f"  -> {folder}/{dst}")
            else:
                ok = False
                print(f"  !! {src} was not produced" + ("" if rc == 0 else f" (exit code {rc})"))
        print(f"  [{label}] {'done' if ok else 'FAILED'} in {hms(time.time() - t0)}  (total {hms(time.time() - t_all)})\n",
              flush=True)
        if not ok:
            failed.append((k, folder, script, label, run_dir))
        elif not a.keep_runs:
            shutil.rmtree(run_dir, ignore_errors=True)

    if a.dry_run:
        return
    if not a.keep_runs and not failed:
        shutil.rmtree(runs, ignore_errors=True)
    print("=" * 110)
    print(f"Finished in {hms(time.time() - t_all)}.  {len(copied)} PDF(s) in {out}:")
    for f in sorted(copied):
        print("  ", f)
    if failed:
        print("\nFAILED runs (their output folders were kept for inspection):")
        for k, folder, script, label, run_dir in failed:
            print(f"   [{k}] {folder}: {script}: {label}\n        {run_dir}")
        sys.exit(1)


if __name__ == "__main__":
    main()
