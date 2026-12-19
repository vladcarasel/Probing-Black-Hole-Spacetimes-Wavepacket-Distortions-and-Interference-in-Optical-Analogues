# Wavepacket Code

Wavepackets around black holes and their optical analogues. Run every script from this folder; outputs go to
`../results/<program name>/`.

## 2D and 3D wavepacket animations

- `wave_packet_2D.py`: a wavelength sweep of rays through the dispersive optical black hole, animated in 2D; also defines the `OpticalBlackHoleDispersive` medium used by the other programs.
- `wave_packet_3D.py`: the same in 3D.

## 3D wavepackets of the paper (Sec. 2 and Appendix B)

- `gr_wavepacket_3d.py`: 3D Gaussian wavepacket around a Schwarzschild black hole, each photon on its exact null geodesic.
- `optical_wavepacket_3d.py`: the same packet in the dispersive optical analogue (continuous ray tracing in physical time, group index).
- `compare_gr_optical.py`: like-for-like comparison of the two programs (packet size, analogue versus geodesic, material dispersion).
- `same_packet_two_black_holes.py`: the same physical packet through a real and an optical black hole, and the black-hole size sweep.
- `coherent_wavepacket_3d.py`: coherent ray-superposition reconstruction of the packet, GR versus optical analogue (`numba` and `scikit-image` optional).
- `wavepacket_fdfd.py`: a wavelength sweep through the optical black hole, each wavelength solved with the FDFD solver of `FDFD/code/fdfd.py` and drawn as one superposed image (not used in the paper).

## Running the paper figures

Each runner calls the programs above with the settings of the paper and collects the PDFs, named as in the paper, in
`../results/<runner name>/`. Add `--dry-run` to print the commands only.

| Runner | Figures | Time |
|---|---|---|
| `run_paper_pulses.py` | 3D passages for the two laser pulses (100 fs × 2 mm and 1 ps × 0.63 mm): overview time series, dephasing, GR/optical comparison and size sweep | 5–10 min |
| `run_paper_extra.py` | additional figures of Sec. 2 and Appendix B (larger black holes, second pulse) | ~4 min |
| `run_paper_figures.py` | coherent-packet station figures (`--only coherent`) and the first-pulse runs (3 km / 5 µm black holes) | ~10 min, ~4 GB RAM |
| `run_separate_magnification.py` | the overview figures with a larger magnification along the motion than across it | ~2 min |

The physics parameters (impact parameter, start radius, packet, spectrum, Cauchy coefficients, ...) are set at the top
of each program, not in the runners.
