# Original simulation and inference scripts

The figure notebooks use the archived plot inputs described in [data/figures](../data/figures/README.md). The CNF example fits its own synthetic population. For an upstream rerun, the original scripts use the following entry points and data.

## Generate training segments

[generate_training_data.py](../generate_training_data.py) samples bright and confusion Galactic-binary populations from two fitted conditional normalizing flows (CNFs), evaluates an unequal-arm time-delay interferometry response, and adds modeled A/E instrumental noise. It saves the generated segments as `sample_*.pt`.

The generator requires an orbit file, an HDF5 arm-delay file with the `arms_delay_mean` group, reference HDF5 catalogs for the two populations, and their fitted CNF checkpoints. Supply the paths with `--orbit-file`, `--arms-file`, `--label-ref-file`, `--label-cnf-ckpt`, `--conf-ref-file`, and `--conf-cnf-ckpt`. The runtime imports CuPy, `gwg`, h5py, PyTorch, GBGPU, nflows, scikit-learn, and Triangle. Run `python generate_training_data.py --help` for the remaining options.

## Train the foreground model

[train_offline_4channels.py](../train_offline_4channels.py) consumes the saved segments via `--data-dirs` and writes training results to `--compare-outdir`. It uses PyTorch, NumPy, and Matplotlib. Run `python train_offline_4channels.py --help` for the available training and checkpoint options.

## Infer instrumental-noise amplitudes

[instrumentnoise_parameter_infer_xspline.py](../instrumentnoise_parameter_infer_xspline.py) takes a foreground-predictor checkpoint (`--pth-path`), the signal HDF5 (`--signal-file`), an instrument-noise HDF5 (`--inst-file`), and a fitting frequency range (`--f-min` and `--f-max`). The runtime uses PyTorch, Triangle, h5py, pandas, emcee, corner, SciPy, tqdm, NumPy, and Matplotlib. This entry point covers instrumental-noise inference. The released figure inputs summarize outputs from the separate joint MBHB and noise analyses described in [the preprint](https://arxiv.org/abs/2612.03439v1).

The waveform catalogs, orbit and arm-delay data, and trained models are prerequisites for upstream execution. The CPU [CNF example](../examples/cnf/README.md) and [paper figure notebooks](../notebooks/) can be run from the files in this repository.
