# Frequency-conditioned binary population

This CPU example fits a conditional normalizing flow (CNF) to a small synthetic
catalog. It illustrates how the project models the distribution of Galactic
binary parameters at a given frequency and draws paired populations for
perturbation studies.

From the repository root in a Python environment with pip:

```bash
python -m pip install -r examples/cnf/requirements.txt
python examples/cnf/population_demo.py
```

The script writes `outputs/cnf/population.npz` and `outputs/cnf/population.png`.
Use `--epochs 1` to check the workflow quickly, or `--output-dir` to choose
where the files are written. The NPZ contains the held-out toy catalog,
unperturbed conditional draws, paired amplitude-shifted draws, and held-out
negative log likelihood per epoch in the standardized feature space. Load the arrays with
`np.load(path, allow_pickle=False)`.

## Connection to the paper

The example conditions on `log10(Frequency)`. It uses the six coordinates from
the production generator: the weighted logarithmic frequency derivative
`200 log10(FrequencyDerivative)`, logarithmic amplitude, cosine of inclination,
sine of ecliptic latitude, and sine and cosine of ecliptic longitude. Scaling
statistics come from the training split. The model uses the same sequence of
LU mixing, activation normalization, and conditional rational-quadratic spline
coupling as [the production generator](../../generate_training_data.py), with
fewer layers, bins, and hidden units.

Each draw uses a held-out frequency as its context. The amplitude perturbation
adds 0.5 to the standardized log-amplitude coordinate of that same draw,
keeping the remaining coordinates paired. Its physical amplitude factor
depends on the toy training catalog's log-amplitude scale.

The demonstration uses one synthetic population with deliberately chosen
correlations and requires no catalog download or checkpoint. The paper's
pipeline uses separately fitted bright and confusion populations, reference
catalog counts, a detector response, and a noise model. The example ends at
catalog generation. The foreground and noise figures in the paper use the
separate reproduction notebooks.
