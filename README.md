# Optical Black Hole

Simulations of light in gradient-index optical analogues of Schwarzschild and Kerr–Newman black holes: refractive-index
profiles, ray tracing, 3D wavepackets and full-wave (FDFD) interference.

This repository contains the code, the figures and three teaching notebooks for the paper

> E. Marchi, V. Carasel, G.-A. Oprea, T. Niculica and A. Couairon,
> *Probing Black Hole Spacetimes: Wavepacket Distortions and Interference in Optical Analogues*,
> preprint [hal-05876013](https://hal.science/hal-05876013) (2026).

## Contents

```
General/       shared physics: index profiles, annuli, geodesics, parameter sets
  Profiles/    refractive-index profile figures
RayTracing/    Snell-law (annular) and continuous ray tracing
  code/  results/
Wavepacket/    2D and 3D wavepackets, GR versus optical analogue      (paper: Sec. 2, App. B)
  code/  results/  results/paper_figures/
FDFD/          frequency-domain Maxwell solver, two-beam interference  (paper: Sec. 3, App. C, App. D)
  code/  results/  results/paper_figures/
notebooks/     virtual laboratory: three Jupyter notebooks for teaching
```

## Setup

Requires Python 3.9 or newer.

```bash
git clone https://github.com/vladcarasel/Probing-Black-Hole-Spacetimes-Wavepacket-Distortions-and-Interference-in-Optical-Analogues.git OpticalBlackHole
cd OpticalBlackHole
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install notebook             # only for the notebooks
```

On Windows, use `python` instead of `python3`, and run the `cd` and `python` parts of each command below as two
separate commands. Run every script from its own folder.

## Notebooks

The three notebooks in [`notebooks/`](notebooks) form a short virtual laboratory for advanced undergraduate courses in
electrodynamics or optics. Each runs in about a minute and ends with exercises.

| Notebook | Topic |
|---|---|
| [`01_index_profile_and_rays`](notebooks/01_index_profile_and_rays.ipynb) | Index profile; rays in the medium versus exact null geodesics; why the analogue is exact for one impact parameter only |
| [`02_wavepacket_distortions`](notebooks/02_wavepacket_distortions.ipynb) | A 3D wavepacket passing a real black hole and its optical analogue: transverse shearing and dispersive stretching |
| [`03_two_beam_interference_fdfd`](notebooks/03_two_beam_interference_fdfd.ipynb) | FDFD solution for two coherent beams crossing near the analogue; fringe spacing predicted from the geodesics (~2 GB of memory) |

They can also be opened on Google Colab, where the first cell downloads this repository.

## Reproducing the figures of the paper

The PDFs and PNGs used in the paper are in `Wavepacket/results/paper_figures/` and `FDFD/results/paper_figures/`.

### Section 2 and Appendix B: wavepackets

```bash
cd Wavepacket/code
python run_paper_pulses.py               # 3D passages for the two laser pulses          (~5-10 min)
python run_paper_extra.py                # additional figures of Sec. 2 and App. B        (~4 min)
python run_paper_figures.py --only coherent   # coherent-packet station figures (~5 min, ~4 GB RAM)
```

Each runner writes its PDFs, named as in the paper, to `Wavepacket/results/run_<name>/`. The physics parameters are set
at the top of each program, not in the runners. See [`Wavepacket/code/README.md`](Wavepacket/code/README.md) for the
individual programs.

### Section 3 and Appendices C–D: interference

First compute the FDFD fields, then draw the figures from them. The solvers need several GB of RAM: run them one at a
time, in any order.

```bash
cd FDFD/code
python two_beam_interference.py --resolution 25
python two_beam_tests.py
python two_beam_maps.py
python two_beam_convergence.py --solve
python two_beam_linearity.py --solve
python reEz_wavelength_sweep.py 0.6
python resolution_convergence_test.py --solve
python paper_figures.py                  # all figures; or e.g. "python paper_figures.py checker"
```

The fields are saved in `FDFD/results/fdfd_*/`; see [`FDFD/code/README.md`](FDFD/code/README.md) for which figure
needs which run.

## Other simulations

| Figures | Command | Approx. time |
|---|---|---|
| Refractive-index profiles | `cd General/Profiles && python make_profiles.py` | seconds |
| Discontinuity radius | `cd General && python discontinuity_radius.py` | seconds |
| Snell ray tracing vs. annulus number | `cd RayTracing/code && python error_annuli_snell.py` | seconds |
| Snell ray tracing error analysis | `cd RayTracing/code && python error_nb_snell.py` | seconds |
| Continuous ray tracing, varying `b` | `cd RayTracing/code && python ray_tracing_continuous_vary_b.py` | 1–2 hours |
| Continuous ray tracing, varying `n` | `cd RayTracing/code && python ray_tracing_continuous_vary_n.py` | 1–2 hours |
| Schwarzschild FDFD | `cd FDFD/code && python schwarzschild_fdfd.py` | ~2 min |
| Kerr–Newman FDFD | `cd FDFD/code && python kerr_newman_fdfd.py` | ~2 min |
| 2D wavepacket | `cd Wavepacket/code && python wave_packet_2D.py` | ~5 min |
| 3D wavepacket | `cd Wavepacket/code && python wave_packet_3D.py` | ~3 min |

Times are for a laptop running one script at a time. The continuous ray-tracing and 2D/3D wavepacket scripts generate
one case per run: choose it with the constants at the top of each file (for example `METRIC_TYPE`, `MODE`, the impact
parameter, the spin `a` and the charge `Q`).

## Citation

Please cite the paper above. Citation metadata for the code is in [`CITATION.cff`](CITATION.cff).

## Acknowledgements

Claude (Anthropic), an AI assistant, helped write and refactor parts of the code, the notebooks and the documentation,
and with formatting and organizing the repository. The authors reviewed these changes and are responsible for the code
and the results.

## License

[MIT](LICENSE)
