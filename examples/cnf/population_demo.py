"""Train a small frequency-conditioned population flow on synthetic data."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import torch
from nflows import distributions, flows
from nflows.nn import nets
from nflows.transforms import (
    ActNorm,
    CompositeTransform,
    LULinear,
    PiecewiseRationalQuadraticCouplingTransform,
)


FDOT_WEIGHT = 200.0
CATALOG_FIELDS = (
    "Frequency",
    "FrequencyDerivative",
    "Amplitude",
    "Inclination",
    "EclipticLatitude",
    "EclipticLongitude",
    "InitialPhase",
    "Polarization",
)


def synthetic_catalog(size, rng):
    """Generate binary-shaped toy records with frequency-dependent amplitudes."""
    catalog = np.empty(size, dtype=[(name, "f8") for name in CATALOG_FIELDS])
    log_frequency = rng.uniform(-3.7, -2.5, size)
    offset = log_frequency + 3.1
    dispersion = rng.normal(size=size)
    catalog["Frequency"] = 10.0 ** log_frequency
    catalog["FrequencyDerivative"] = 10.0 ** (
        -17.5 + 2.2 * offset + 0.25 * dispersion
    )
    catalog["Amplitude"] = 10.0 ** (
        -22.4 + 0.9 * offset + 0.14 * dispersion + rng.normal(0, 0.17, size)
    )
    catalog["Inclination"] = np.arccos(rng.uniform(-1, 1, size))
    catalog["EclipticLatitude"] = np.arcsin(rng.uniform(-0.75, 0.75, size))
    catalog["EclipticLongitude"] = rng.uniform(0, 2 * np.pi, size)
    catalog["InitialPhase"] = rng.uniform(0, 2 * np.pi, size)
    catalog["Polarization"] = rng.uniform(0, np.pi, size)
    return catalog


def encode(catalog):
    """Use the same feature and context coordinates as the training generator."""
    longitude = catalog["EclipticLongitude"]
    context = np.log10(catalog["Frequency"])[:, None]
    features = np.column_stack((
        FDOT_WEIGHT * np.log10(catalog["FrequencyDerivative"]),
        np.log10(catalog["Amplitude"]),
        np.cos(catalog["Inclination"]),
        np.sin(catalog["EclipticLatitude"]),
        np.sin(longitude),
        np.cos(longitude),
    ))
    return features, context


def decode(features, context, catalog):
    """Decode a draw and retain the paired frequency, phase and polarization."""
    decoded = catalog.copy()
    decoded["Frequency"] = 10.0 ** context[:, 0]
    decoded["FrequencyDerivative"] = 10.0 ** (features[:, 0] / FDOT_WEIGHT)
    decoded["Amplitude"] = 10.0 ** features[:, 1]
    decoded["Inclination"] = np.arccos(np.clip(features[:, 2], -1, 1))
    decoded["EclipticLatitude"] = np.arcsin(np.clip(features[:, 3], -1, 1))
    decoded["EclipticLongitude"] = np.mod(
        np.arctan2(features[:, 4], features[:, 5]), 2 * np.pi
    )
    return decoded


def build_flow():
    """Use the production transform sequence with fewer layers and bins."""
    dim = 6
    transforms = []
    for layer in range(4):
        mask = torch.tensor([(index + layer) % 2 == 0 for index in range(dim)])
        transforms.extend((
            LULinear(features=dim, identity_init=True),
            ActNorm(features=dim),
            PiecewiseRationalQuadraticCouplingTransform(
                mask=mask,
                tails="linear",
                tail_bound=10.0,
                num_bins=8,
                transform_net_create_fn=lambda in_features, out_features: nets.ResidualNet(
                    in_features=in_features,
                    out_features=out_features,
                    context_features=1,
                    hidden_features=32,
                    num_blocks=2,
                    activation=torch.nn.GELU(),
                    use_batch_norm=False,
                ),
            ),
        ))
    return flows.Flow(
        CompositeTransform(transforms),
        distributions.StandardNormal(shape=[dim]),
    )


def train(flow, x_train, context_train, x_test, context_test, epochs):
    """Train on standardized synthetic features and report held-out NLL."""
    optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3)
    losses = []
    for epoch in range(epochs):
        flow.train()
        for indices in torch.randperm(len(x_train)).split(256):
            loss = -flow.log_prob(x_train[indices], context_train[indices]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        flow.eval()
        with torch.no_grad():
            held_out_nll = -flow.log_prob(x_test, context_test).mean().item()
        if not np.isfinite(held_out_nll):
            raise RuntimeError(f"Non-finite held-out loss at epoch {epoch + 1}")
        losses.append(held_out_nll)
    return np.asarray(losses)


def plot_samples(reference, generated, shifted, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.0), layout="constrained")
    for catalog, label, color in [
        (reference, "Synthetic held-out catalog", "#505968"),
        (generated, "Conditional flow draws", "#1d5c96"),
        (shifted, "Paired +0.5 shift in standardized log amplitude", "#a23b72"),
    ]:
        ax.scatter(
            1e3 * catalog["Frequency"],
            np.log10(catalog["Amplitude"]),
            s=10,
            alpha=0.28,
            color=color,
            label=label,
            linewidths=0,
        )
    ax.set(xlabel="Frequency (mHz)", ylabel=r"$\log_{10}\mathcal{A}$", xscale="log")
    ax.set_xticks([0.2, 0.5, 1, 2, 3])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cnf"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_catalog = synthetic_catalog(4096, rng)
    test_catalog = synthetic_catalog(1024, rng)
    features_train, context_train = encode(train_catalog)
    features_test, context_test = encode(test_catalog)
    feat_mean, feat_scale = features_train.mean(axis=0), features_train.std(axis=0)
    ctx_mean, ctx_scale = context_train.mean(axis=0), context_train.std(axis=0)
    x_train = torch.tensor((features_train - feat_mean) / feat_scale, dtype=torch.float32)
    x_test = torch.tensor((features_test - feat_mean) / feat_scale, dtype=torch.float32)
    c_train = torch.tensor((context_train - ctx_mean) / ctx_scale, dtype=torch.float32)
    c_test = torch.tensor((context_test - ctx_mean) / ctx_scale, dtype=torch.float32)

    flow = build_flow()
    held_out_nll = train(flow, x_train, c_train, x_test, c_test, args.epochs)
    with torch.no_grad():
        base = flow.sample(1, context=c_test).squeeze(1).numpy().astype(np.float64)
    shifted = base.copy()
    shifted[:, 1] += 0.5
    base_catalog = decode(base * feat_scale + feat_mean, context_test, test_catalog)
    shifted_catalog = decode(shifted * feat_scale + feat_mean, context_test, test_catalog)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "population.npz",
        held_out=test_catalog,
        base=base_catalog,
        amplitude_shifted=shifted_catalog,
        held_out_nll=held_out_nll,
        amplitude_ratio=10.0 ** (0.5 * feat_scale[1]),
    )
    plot_samples(test_catalog, base_catalog, shifted_catalog, args.output_dir / "population.png")
    print(f"Held-out NLL (first → last epoch): {held_out_nll[0]:.3f} → {held_out_nll[-1]:.3f}")
    print(f"Synthetic amplitude ratio after the paired shift: {10.0 ** (0.5 * feat_scale[1]):.3f}")
    print(f"Saved population.npz and population.png to {args.output_dir}")


if __name__ == "__main__":
    main()
