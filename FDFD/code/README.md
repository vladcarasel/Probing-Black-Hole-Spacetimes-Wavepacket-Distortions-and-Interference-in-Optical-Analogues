# FDFD Code

Finite-difference frequency-domain (FDFD) solver for the optical black-hole media, and the two-beam interference study
of Sec. 3 and Appendices C–D of the paper. Run every script from this folder; outputs go to `../results/`.

The FDFD solver uses several GB of RAM: run one script at a time.

## Solver and single-beam figures

- `fdfd.py`: 2D FDFD solver (TM, E_z), PML boundaries, waveguide sources, annular permittivity, Schwarzschild/Kerr–Newman helpers.
- `plots_fdfd.py`: field, phase, annulus, geodesic and Poynting-vector plots; shared simulation constants.
- `schwarzschild_fdfd.py`, `kerr_newman_fdfd.py`: single-beam figures for the two metrics.
- `reEz_wavelength_sweep.py`: single-beam Re(E_z) maps across wavelengths (extremal Reissner–Nordström case).

## Paper figures

`paper_figures.py` redraws every figure of Sec. 3 and Appendices C–D from the fields saved by the solvers below,
without solving again:

```bash
python paper_figures.py            # all figures
python paper_figures.py checker    # one of: square phase impact checker conv path lin
```

Run these solvers first, one at a time and in any order (the saved fields are not in the repository):

| Saved fields (`../results/`) | Produced by | Used by `paper_figures.py` |
|---|---|---|
| `fdfd_two_beam_res25/two_beam_fields.npz` | `python two_beam_interference.py --resolution 25` | `square` |
| `fdfd_two_beam_tests/path_change_results.npz`, `impact_parameter.npy` | `python two_beam_tests.py` | `path` |
| `fdfd_two_beam_tests/path_change_fields.npz`, `fields_b*.npz` | `python two_beam_maps.py` | `phase`, `impact` |
| `fdfd_two_beam_convergence/two_beam_res_*.npz` | `python two_beam_convergence.py --solve` | `conv` |
| `fdfd_two_beam_linearity/fields_lambda_*.npz` | `python two_beam_linearity.py --solve` | `lin` |
| `fdfd_ReEz_lambda_square/Ez_lambda_0.6um.npz` | `python reEz_wavelength_sweep.py 0.6` | `checker` |
| `fdfd_resolution_test/run_*.npz` | `python resolution_convergence_test.py --solve` | `checker` |

## Two-beam interference (Sec. 3 and Appendix D)

- `two_beam_interference.py`: two mirror-symmetric beams; incoherent sum, coherent sum and interference term (`--resolution 25` gives the reference run).
- `fringe_measure.py`: measured fringe spacing (dominant period, Hann window, FFT) and geodesic prediction.
- `two_beam_convergence.py`: fringe spacing for Δx = λ/10 to λ/25.
- `two_beam_linearity.py`: fringe spacing against wavelength (λ = 0.6 to 1.6 µm).
- `two_beam_tests.py`: path-change (source displacement) and impact-parameter tests.
- `two_beam_maps.py`: saves the fields and maps of the path-change and impact-parameter tests.
- `two_beam_paper_figures.py`: first versions of the phase, path-change and impact-parameter figures, from the saved fields (superseded by `paper_figures.py`).

## Checkerboard below the black hole (Sec. 3.4 and Appendix D)

- `resolution_convergence_test.py`: light reaching the test square for Δx = λ/10 to λ/25.
- `profile_smoothness_test.py`: 21, 42 and 84 annuli versus the continuous index profile (`--solve`, then without it to analyze).
- `interfringe_blobs.py`: local Fourier analysis of the two crossing waves (used by `profile_smoothness_test.py`).
- `ray_fan_square.py`: fan of rays from the channel exit, traced through the continuous profile.

## PML checks (Appendix C)

- `pml_reflection_1d.py`: reflection of the PML of `fdfd.py` in 1D, against grid resolution and angle.
- `fdfd_textbook_pml.py`: solver variant with the standard stretched-coordinate PML.
- `pml_textbook_check.py`: reruns the reference cases with the standard PML and compares the results (`--solve`, then without it).
