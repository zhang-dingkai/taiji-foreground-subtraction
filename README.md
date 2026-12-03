# Joint Bayesian inference with learned Galactic foreground subtraction

**Dingkai Zhang, He Wang, and Minghui Du · 2026**

[![arXiv](https://img.shields.io/badge/arXiv-2612.03439-b31b1b.svg)](https://arxiv.org/abs/2612.03439)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-2368a2.svg)](https://arxiv.org/pdf/2612.03439v1)

[Read the preprint](https://arxiv.org/abs/2612.03439v1) · [Reproduce the figures](#reproduce-the-paper-figures) · [Run the CNF example](#conditional-normalizing-flow-example)

## Overview

In millihertz gravitational-wave data, overlapping Galactic binaries change the inferred detector noise and can coherently bias the parameters of a massive black-hole binary (MBHB). We estimate the aggregate complex foreground in simulated Taiji data with a convolutional model trained on synthetic binary populations. The model updates a shared foreground estimate during sampler adaptation. The final joint analysis conditions on the fixed estimate and infers MBHB parameters and instrumental-noise amplitudes while marginalizing over smooth spectral corrections.

For the representative merger, including the foreground brings the source posteriors close to the idealized foreground-free reference and recovers both noise amplitudes within $1.9\sigma$ of their design values. Interval corrections fitted on 32 injections were evaluated on 16 held-out injections sharing the reference Galactic foreground, with independent instrumental-noise realizations. Tests with perturbed populations show limits to transferring a fixed residual-power calibration.

<p align="center">
  <img src="docs/foreground-subtraction.png" width="760" alt="Taiji A-channel amplitude spectra before and after foreground subtraction, with four frequency windows">
</p>

**Figure 1** shows the input spectrum, foreground-subtracted spectrum, and foreground-free reference for one simulated Taiji $A$ channel, alongside the injected merger and design instrument noise. The reference retains the merger and noise realization. [Open the notebook](notebooks/01_foreground_spectra.ipynb).

## Reproduce the paper figures

The notebooks regenerate figures from the archived spectral arrays, confirmation pulls, and summary statistics. They run on a CPU without the original training data, checkpoints, or inference chains. The figure numbering and reference PDFs follow [arXiv:2612.03439v1](https://arxiv.org/abs/2612.03439v1).

- **Fig. 1** · [Foreground subtraction](notebooks/01_foreground_spectra.ipynb) · Rebuild the overview spectrum and four local frequency windows.
- **Fig. 6** · [Posterior coverage](notebooks/06_posterior_coverage.ipynb) · Recompute the probability–probability curves on the 16 confirmation injections, including the reported 13/16 coverage of the 95% chirp-mass intervals.
- **Figs. 7 and 8** · [Population generalization](notebooks/07_08_population_generalization.ipynb) · Rebuild the segment-level population tests and the full-band comparison of parameter recovery before and after calibration.

From a clone of this repository, use Python 3.11 and run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

Open the desired notebook and run all cells. For a headless run of all three notebooks:

```bash
jupyter nbconvert --execute --to notebook --output-dir "$PWD/outputs/notebooks" notebooks/*.ipynb
```

The notebooks write PDFs in `outputs/figures/`. See [plotting inputs and provenance](data/figures/README.md) for the data definitions and checksums.

## Conditional normalizing flow example

The [CNF example](examples/cnf/README.md) fits a small frequency-conditioned flow to a synthetic Galactic-binary catalog. It uses the paper's feature encoding and spline-coupling structure and applies a paired shift in standardized log amplitude. The example runs separately from the paper-figure notebooks.

```bash
python -m pip install -r examples/cnf/requirements.txt
python examples/cnf/population_demo.py
```

The script writes a population sample and diagnostic plot to `outputs/cnf/`.

## Repository layout

- [notebooks/](notebooks/) contains executable figure walkthroughs with inline previews.
- [scripts/figures/](scripts/figures/) contains the plotting functions used by the notebooks.
- [data/figures/](data/figures/) contains compact plotting inputs and reference checksums.
- [examples/cnf/](examples/cnf/) contains the CPU population-model demonstration.
- [generate_training_data.py](generate_training_data.py) produces simulated foreground and instrument-noise segments using the fitted CNFs and a Taiji response.
- [train_offline_4channels.py](train_offline_4channels.py) trains the four-channel foreground predictor on saved segments.
- [instrumentnoise_parameter_infer_xspline.py](instrumentnoise_parameter_infer_xspline.py) runs instrumental-noise inference with a pretrained foreground predictor and spline corrections.

The original simulation, training, and noise-inference scripts have separate runtime and data requirements. See [pipeline inputs](docs/pipeline.md) for their roles and required assets.

## Citation

```bibtex
@misc{zhang2026taiji,
  author        = {Zhang, Dingkai and Wang, He and Du, Minghui},
  title         = {Joint Bayesian inference of massive black-hole binaries and
                   instrumental noise with learned Galactic foreground subtraction},
  year          = {2026},
  eprint        = {2612.03439},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.GA}
}
```
