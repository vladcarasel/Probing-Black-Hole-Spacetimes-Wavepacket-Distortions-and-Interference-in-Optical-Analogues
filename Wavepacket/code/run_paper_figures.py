#!/usr/bin/env python3
"""
run_paper_figures.py -- regenerate all the paper figures in one go and collect them, renamed, in ONE folder.

Only the black-hole sizes (and, for the 3-D programs, the overview / overview+timeseries layout) are set on the
command line.  EVERY OTHER PARAMETER is whatever is currently set at the top of each program (b, start radius,
packet size, spectrum, PAPER_STYLE, EMIT_AT_START, EDGE_OVER_RS, T_MAX, ...), so edit the programs, not this file,
to change the physics.

  program                              black hole(s)                      -> files written in --out
  ---------------------------------------------------------------------------------------------------------------
  gr_wavepacket_3d.py           M = 1.5e9 um  (R_S = 3 km)          -> gr_3km_overview.pdf,
                                                                              gr_3km_overview_timeseries.pdf,
                                                                              gr_3km_timeseries.pdf
                                       M = 1.5e10 um (R_S = 30 km)         -> gr_30km_... (same three)
  optical_wavepacket_3d.py      M = 2.5 um   (R_S = 5 um)           -> optical_5mum_overview.pdf,
                                                                              optical_5mum_overview_timeseries.pdf,
                                                                              optical_5mum_timeseries.pdf,
                                                                              optical_5mum_dephasing.pdf
                                       M = 25 um                           -> optical_500mum_... (same four)
  same_packet_two_black_holes.py   real M = 1.5e9 um, optical M = 2.5 um
                                                                           -> comparison_3_5.pdf        (packets)
                                                                              comparison_3_5_graphs.pdf (size sweep)
  coherent_wavepacket_3d.py            GR M = 1.5e9 um,  optical M = 2.5 um -> wavepacket_gr_stations.pdf,
                                                                              wavepacket_opt_stations.pdf
                                       GR M = 1.5e10 um, optical M = 25 um -> wavepacket_gr_stations_BIG_BH.pdf,
                                                                              wavepacket_opt_stations_BIG_BH.pdf

Each 3-D program is run twice per size (--no-combine for overview + timeseries, --combine for overview_timeseries).

Usage (from any folder; the programs must sit next to this file):
  python run_paper_figures.py                     # everything
  python run_paper_figures.py --only gr opt       # subset of: gr  opt  same  coherent
  python run_paper_figures.py --out my_figures    # other output folder (default: ../results/run_paper_figures)
  python run_paper_figures.py --keep-runs         # also keep every program's full output folder (captions, png, ...)
  python run_paper_figures.py --dry-run           # only print the commands

Rough cost (11 runs): ~10 min in total; the big coherent run (optical M = 25 um) is the slowest (~4 min, ~4 GB of RAM).
If a run fails the others still go on; its full output folder is kept in <out>/_runs and the script exits with 1.
Re-running overwrites the PDFs in --out.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

GR = "gr_wavepacket_3d.py"
OPT = "optical_wavepacket_3d.py"
SAME = "same_packet_two_black_holes.py"
COHERENT = "coherent_wavepacket_3d.py"

# ---------------------------------------------------------------------------------------------------------------
# What to run.  Edit the sizes / names here if needed.   (M = GM/c^2 as a length in um;  R_S = 2 M)
# ---------------------------------------------------------------------------------------------------------------
GR_SIZES = [(1.5e9, "gr_3km"), (1.5e10, "gr_30km")]
OPT_SIZES = [(2.5, "optical_5mum"), (25.0, "optical_500mum")]
SAME_SIZES = [(1.5e9, 2.5, "comparison_3_5")]                            # (real M, optical M, name)
COHERENT_SIZES = [(1.5e9, 2.5, ""), (1.5e10, 25.0, "_BIG_BH")]              # (GR M, optical M, suffix)


def build_jobs():
    """(group, label, script, args, outdir-flag, {file written by the program: final name})"""
    jobs = []
    for M, tag in GR_SIZES:
        jobs.append(("gr", f"{tag} (separate)", GR, ["--bh-size", f"{M:g}", "--no-combine"], "--outdir",
                     {"gr_overview.pdf": f"{tag}_overview.pdf",
                      "gr_timeseries.pdf": f"{tag}_timeseries.pdf"}))
        jobs.append(("gr", f"{tag} (combined)", GR, ["--bh-size", f"{M:g}", "--combine"], "--outdir",
                     {"gr_overview_timeseries.pdf": f"{tag}_overview_timeseries.pdf"}))
    for M, tag in OPT_SIZES:
        jobs.append(("opt", f"{tag} (separate)", OPT, ["--bh-size", f"{M:g}", "--no-combine"], "--outdir",
                     {"optical_overview.pdf": f"{tag}_overview.pdf",
                      "optical_timeseries.pdf": f"{tag}_timeseries.pdf",
                      "optical_dephasing.pdf": f"{tag}_dephasing.pdf"}))
        jobs.append(("opt", f"{tag} (combined)", OPT, ["--bh-size", f"{M:g}", "--combine"], "--outdir",
                     {"optical_overview_timeseries.pdf": f"{tag}_overview_timeseries.pdf"}))
    for M_real, M_opt, name in SAME_SIZES:
        jobs.append(("same", name, SAME, ["--real-bh-size", f"{M_real:g}", "--opt-bh-size", f"{M_opt:g}"], "--outdir",
                     {"same_packet_two_black_holes.pdf": f"{name}.pdf",
                      "same_packet_size_sweep.pdf": f"{name}_graphs.pdf"}))
    for M_gr, M_opt, suf in COHERENT_SIZES:
        jobs.append(("coherent", f"stations{suf or ''} (GR {M_gr:g} um, optical {M_opt:g} um)", COHERENT,
                     ["--gr-bh-um", f"{M_gr:g}", "--opt-bh-um", f"{M_opt:g}"], "--out",
                     {"gr_stations.pdf": f"wavepacket_gr_stations{suf}.pdf",
                      "opt_stations.pdf": f"wavepacket_opt_stations{suf}.pdf"}))
    return jobs


def hms(s):
    s = int(round(s))
    return f"{s // 3600:d}h{s % 3600 // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60:d}m{s % 60:02d}s"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(HERE, "..", "results", "run_paper_figures"), help="folder for the renamed PDFs")
    p.add_argument("--only", nargs="+", choices=["gr", "opt", "same", "coherent"], default=None,
                   help="run only these groups (default: all)")
    p.add_argument("--keep-runs", action="store_true",
                   help="keep each program's full output folder in <out>/_runs (default: deleted when successful)")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = p.parse_args()

    out = os.path.abspath(a.out)
    runs = os.path.join(out, "_runs")
    jobs = [j for j in build_jobs() if a.only is None or j[0] in a.only]

    missing_scripts = sorted({j[2] for j in jobs if not os.path.isfile(os.path.join(HERE, j[2]))})
    if missing_scripts:
        sys.exit("Not found next to this file: " + ", ".join(missing_scripts))

    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")          # no plot windows / dock icons; figures are only saved to files

    if not a.dry_run:
        os.makedirs(runs, exist_ok=True)
    print(f"Output folder: {out}\n{len(jobs)} runs\n")

    t_all = time.time()
    failed, copied = [], []
    for k, (group, label, script, args, outflag, files) in enumerate(jobs, 1):
        run_dir = os.path.join(runs, f"{k:02d}_{os.path.splitext(script)[0]}_" + "_".join(x.lstrip('-') for x in args))
        cmd = [sys.executable, os.path.join(HERE, script)] + args + [outflag, run_dir]
        print("=" * 110)
        print(f"[{k}/{len(jobs)}] {script}: {label}")
        print("  $ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        print("=" * 110, flush=True)
        if a.dry_run:
            for src, dst in files.items():
                print(f"  {src:34s} -> {dst}")
            continue

        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)               # no stale figures from an earlier run
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=HERE, env=env).returncode
        dt = time.time() - t0

        ok = rc == 0
        for src, dst in files.items():
            s = os.path.join(run_dir, src)
            if ok and os.path.isfile(s):
                shutil.copy2(s, os.path.join(out, dst))
                copied.append(dst)
                print(f"  -> {dst}")
            else:
                ok = False
                print(f"  !! {src} was not produced" + ("" if rc == 0 else f" (exit code {rc})"))
        print(f"  [{label}] {'done' if ok else 'FAILED'} in {hms(dt)}  (total {hms(time.time() - t_all)})\n", flush=True)
        if not ok:
            failed.append((k, script, label, run_dir))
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
        for k, script, label, run_dir in failed:
            print(f"   [{k}] {script}: {label}\n        {run_dir}")
        sys.exit(1)


if __name__ == "__main__":
    main()
