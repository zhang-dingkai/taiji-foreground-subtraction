# Paper figure inputs

These exports reproduce selected plots from Zhang, Wang, and Du,
[arXiv:2612.03439v1](https://arxiv.org/abs/2612.03439v1). The public reference
for the figures is the [arXiv v1 TeX source](https://arxiv.org/src/2612.03439v1).
The input files were prepared from the archived plotting data used for that
version. Array values retain the original precision.

## Fig. 1 · Simulated Taiji spectra

- **overview.npz** contains the averaged frequency grid and combined power
  curves, the native MBHB frequency and amplitude spectral density (ASD), the
  design noise power spectral density (PSD), and the inset centers.
- **windows_abc.npz** and **window_d.npz** contain the frequency grids in Hz,
  the combined powers (raw_power, clean_power, oracle_power), the design noise
  PSD (psd), and the injected MBHB power (p_h). The wide windows have one array
  row per panel, ordered (a), (b), (c).

The source for Figure 1 is the illustrative, known-template subtraction
example in the paper. The foreground-free curve keeps the same MBHB waveform
and noise realization. The notebook starts after the time-delay
interferometry response, noise simulation, and learned foreground prediction.

## Fig. 6 · Posterior coverage

- **confirmation_pulls.npz** contains the statistical-only source and noise
  pulls and the equal-weight mixture pulls for mass ratio and aligned spins.
  Each row represents one of the 16 confirmation injections. Parameter names
  specify the order of the source and mixture columns. The noise columns are
  $\log_{10} A_{\rm acc}$ and $\log_{10} A_{\rm oms}$, in that order.
- **systematic_ratios.json** contains the systematic-to-statistical uncertainty
  ratios fitted on the 32 calibration injections. The notebook applies these
  ratios when constructing intervals for the confirmation set.

The confirmation injections share the paper's reference Galactic foreground.
Their MBHB parameters and instrumental-noise realizations vary. The notebook
recomputes coverage from pulls and the fitted calibration factors.

## Figs. 7 and 8 · Population generalization

- **segment_summary.json** contains the means and bootstrap endpoints for the
  plotted error and residual-power metrics across the 24 population/noise
  conditions in Fig. 7.
- **freq_profile.json** contains the frequency-bin edges and residual-power
  summaries used in Fig. 7(c). The plot divides the stored quantiles by
  $\ln 2$ for the paper's normalization.
- **pe_summary.json** contains the injected values and $16$th, $50$th, and
  $84$th percentiles for the plotted source and noise parameters in Fig. 8.
  The plot centers at the true value and scales by the foreground-free
  half-width.

See [checksums.json](checksums.json) for SHA-256 checksums of the plotting
inputs and the reference PDFs in the public source archive.

The four regenerated plots were checked against the public v1 figure PDFs.
All four rendered identically at 144 dpi in the verified environment
(Python 3.11, NumPy 2.0.2, SciPy 1.13.1, and Matplotlib 3.9.4).
