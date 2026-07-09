"""Generate offline A/E training samples with all GB sources.

The script samples GB parameters with the two CNF models, adds every generated
source that overlaps the selected frequency bin, and injects unequal-arm
theoretical A/E instrument noise.
"""

import argparse
import json
import os
import tempfile
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

_RUNTIME_IMPORT_ERROR = None
try:
    import cupy as cp
    import gwg
    import h5py
    import torch
    from gbgpu.gbgpu import GBGPU
    from nflows import distributions, flows
    from nflows.nn import nets
    from nflows.transforms import ActNorm, CompositeTransform, LULinear
    from nflows.transforms import PiecewiseRationalQuadraticCouplingTransform
    from sklearn.preprocessing import StandardScaler
    from Triangle.Noise import TDIPSDs
except ImportError as exc:
    _RUNTIME_IMPORT_ERROR = exc
    cp = gwg = h5py = torch = None
    GBGPU = None
    distributions = flows = nets = None
    ActNorm = CompositeTransform = LULinear = None
    PiecewiseRationalQuadraticCouplingTransform = None
    StandardScaler = None
    TDIPSDs = None


ROOT = Path(__file__).resolve().parent
ARM_LABELS = ("12", "21", "23", "32", "13", "31")

DIM = 6
CONTEXT_DIM = 1
NUM_LAYERS = 16
HIDDEN_FEATURES = 256
NUM_BLOCKS = 6
NUM_BINS = 128
TAIL_BOUND = 10.0
INCLINATION_WEIGHT = 1.0
FDOT_WEIGHT = 200.0


@contextmanager
def suppress_output(enabled=True):
    if not enabled:
        yield
        return
    with open(os.devnull, "w") as devnull:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            yield


def to_numpy(array):
    if hasattr(array, "get"):
        return array.get()
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def to_channels(array):
    array = np.asarray(array)
    return np.concatenate((array.real, array.imag), axis=-1).astype(
        np.float32, copy=False
    )


def frequency_domain_noise(psd, df, rng):
    scale = np.sqrt(psd / (4.0 * df))
    return (
        rng.standard_normal(psd.shape) + 1j * rng.standard_normal(psd.shape)
    ) * scale


def seed_for_sample(base_seed, sample_index):
    sequence = np.random.SeedSequence([int(base_seed), int(sample_index)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def atomic_torch_save(data, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    try:
        torch.save(data, tmp_name)
        with open(tmp_name, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_name, destination)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def build_frequency_axis(duration, dt):
    n_time = int(duration / dt)
    n_freq = n_time // 2 + 1
    df = 1.0 / duration
    return np.arange(n_freq, dtype=np.float64) * df


def load_arms(path):
    with h5py.File(path, "r") as handle:
        if "arms_delay_mean" not in handle:
            raise KeyError(f"{path} does not contain arms_delay_mean")
        group = handle["arms_delay_mean"]
        missing = [label for label in ARM_LABELS if label not in group]
        if missing:
            raise KeyError(f"{path} is missing arms: {missing}")
        arms = {label: float(group[label][()]) for label in ARM_LABELS}

    if any(not np.isfinite(value) or value <= 0.0 for value in arms.values()):
        raise ValueError(f"Invalid arm delays in {path}: {arms}")
    return arms


def build_conditional_flow_architecture(dim=DIM, context_dim=CONTEXT_DIM):
    base_dist = distributions.StandardNormal(shape=[dim])
    transforms = []
    for i in range(NUM_LAYERS):
        transforms.append(LULinear(features=dim, identity_init=True))
        transforms.append(ActNorm(features=dim))
        mask = [1 if (j + i) % 2 == 0 else 0 for j in range(dim)]
        transforms.append(
            PiecewiseRationalQuadraticCouplingTransform(
                mask=mask,
                tails="linear",
                tail_bound=TAIL_BOUND,
                num_bins=NUM_BINS,
                transform_net_create_fn=lambda in_f, out_f: nets.ResidualNet(
                    in_features=in_f,
                    out_features=out_f,
                    context_features=context_dim,
                    hidden_features=HIDDEN_FEATURES,
                    num_blocks=NUM_BLOCKS,
                    activation=torch.nn.GELU(),
                    use_batch_norm=False,
                    dropout_probability=0,
                ),
            )
        )
    return flows.Flow(CompositeTransform(transforms), base_dist)


class CNFModelWrapper:
    def __init__(self, model_path, ref_catalog_path, device):
        self.device = device
        self.ref_cat = gwg.utils.load_h5(str(ref_catalog_path), key="cat")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)

        self.scaler_feat = StandardScaler()
        self.scaler_ctx = StandardScaler()
        self.scaler_feat.mean_ = checkpoint["s_feat_mean"]
        self.scaler_feat.scale_ = checkpoint["s_feat_scale"]
        self.scaler_ctx.mean_ = checkpoint["s_ctx_mean"]
        self.scaler_ctx.scale_ = checkpoint["s_ctx_scale"]

        self.flow = build_conditional_flow_architecture().to(device)
        self.flow.load_state_dict(checkpoint["model_state_dict"])
        self.flow.eval()
        self.dtype_descr = checkpoint.get(
            "dtype_descr",
            [
                ("Frequency", "f8"),
                ("FrequencyDerivative", "f8"),
                ("Amplitude", "f8"),
                ("Inclination", "f8"),
                ("EclipticLatitude", "f8"),
                ("EclipticLongitude", "f8"),
            ],
        )

    def get_ref_count(self, f_min, f_max):
        return int(
            np.sum(
                (self.ref_cat["Frequency"] >= f_min)
                & (self.ref_cat["Frequency"] <= f_max)
            )
        )

    def sample_parameters(self, f_min, f_max, n_samples):
        if n_samples <= 0:
            return np.array([], dtype=self._output_dtype())

        log_freqs = np.random.uniform(
            np.log10(f_min), np.log10(f_max), n_samples
        ).astype(np.float32)
        context = torch.tensor(
            self.scaler_ctx.transform(log_freqs.reshape(-1, 1)),
            dtype=torch.float32,
            device=self.device,
        )

        chunks = []
        with torch.no_grad():
            for start in range(0, n_samples, 10000):
                current = context[start : start + 10000]
                sample = self.flow.sample(1, context=current).reshape(
                    len(current), -1
                )
                chunks.append(sample.cpu().numpy())

        features = self.scaler_feat.inverse_transform(np.concatenate(chunks, axis=0))
        catalog = np.zeros(n_samples, dtype=self._output_dtype())
        catalog["Frequency"] = 10.0**log_freqs
        catalog["FrequencyDerivative"] = 10.0 ** (features[:, 0] / FDOT_WEIGHT)
        catalog["Amplitude"] = 10.0 ** features[:, 1]
        catalog["Inclination"] = np.arccos(
            np.clip(features[:, 2] / INCLINATION_WEIGHT, -1.0, 1.0)
        )
        catalog["EclipticLatitude"] = np.arcsin(np.clip(features[:, 3], -1.0, 1.0))
        catalog["EclipticLongitude"] = (
            np.arctan2(features[:, 4], features[:, 5]) + 2.0 * np.pi
        ) % (2.0 * np.pi)
        catalog["InitialPhase"] = np.random.uniform(0.0, 2.0 * np.pi, n_samples)
        catalog["Polarization"] = np.random.uniform(0.0, np.pi, n_samples)
        return catalog

    def _output_dtype(self):
        dtype_descr = list(self.dtype_descr)
        names = [item[0] for item in dtype_descr]
        if "InitialPhase" not in names:
            dtype_descr.append(("InitialPhase", "f8"))
        if "Polarization" not in names:
            dtype_descr.append(("Polarization", "f8"))
        return dtype_descr


def dynamic_count(model, f_min, f_max):
    ref_count = model.get_ref_count(f_min, f_max)
    if ref_count == 0:
        return 0
    spread = 2.0 * np.sqrt(ref_count)
    return int(round(max(0.0, ref_count + np.random.uniform(-spread, spread))))


def bleed_padding(f_min):
    if f_min < 0.003:
        return 0.000015
    if f_min < 0.01:
        return 0.0001
    return 0.0005


def dilate_mask(mask, width):
    if width <= 1:
        return mask.astype(np.float32)
    kernel = np.ones(width, dtype=float)
    return (np.convolve(mask.astype(float), kernel, mode="same") > 0).astype(
        np.float32
    )


def generate_all_gb_local_bin(
    catalog, gb, f_axis, duration, dt, start_idx, end_idx, batch_size
):
    num_points = end_idx - start_idx
    if len(catalog) == 0:
        zeros = np.zeros(num_points, dtype=np.complex128)
        return zeros, zeros

    x_local = cp.zeros(num_points, dtype=np.complex128)
    y_local = cp.zeros(num_points, dtype=np.complex128)
    z_local = cp.zeros(num_points, dtype=np.complex128)

    ids = range(0, len(catalog), batch_size)
    for batch_start in ids:
        batch = catalog[batch_start : batch_start + batch_size]
        params = {name: batch[name] for name in batch.dtype.names}

        f_batch, x_batch, y_batch, z_batch = gwg.generate_template(
            params, gb, dt=dt, T=duration, tdi2=True, oversample=1
        )
        start_freqs = to_numpy(f_batch[:, 0])
        signal_start_indices = np.searchsorted(f_axis, start_freqs, side="left")

        for i, signal_start in enumerate(signal_start_indices):
            signal_length = x_batch[i].size
            signal_end = signal_start + signal_length
            overlap_start = max(signal_start, start_idx)
            overlap_end = min(signal_end, end_idx)

            if overlap_start >= overlap_end:
                continue

            src_start = overlap_start - signal_start
            src_end = overlap_end - signal_start
            dst_start = overlap_start - start_idx
            dst_end = overlap_end - start_idx
            x_local[dst_start:dst_end] += x_batch[i][src_start:src_end]
            y_local[dst_start:dst_end] += y_batch[i][src_start:src_end]
            z_local[dst_start:dst_end] += z_batch[i][src_start:src_end]

        del f_batch, x_batch, y_batch, z_batch

    sqrt2 = np.sqrt(2.0)
    sqrt6 = np.sqrt(6.0)
    a_slice = to_numpy((z_local - x_local) / sqrt2)
    e_slice = to_numpy((x_local - 2.0 * y_local + z_local) / sqrt6)

    del x_local, y_local, z_local
    cp.get_default_memory_pool().free_all_blocks()
    return a_slice, e_slice


def prepare_output_dir(output_dir, overwrite):
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(output_dir.glob("sample_*.pt"))
    if existing and not overwrite:
        raise FileExistsError(
            f"{output_dir} already contains sample_*.pt files. Use --overwrite."
        )
    if overwrite:
        for path in existing:
            path.unlink()
        for name in ("sampling_stats.json", "generation_manifest.json"):
            path = output_dir / name
            if path.exists():
                path.unlink()


def write_json(path, data):
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate all-GB A/E samples with unequal-arm theoretical noise."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--arms-file",
        type=Path,
        default=ROOT / "out_data4e7.h5",
        help="HDF5 file with arms_delay_mean/{12,21,23,32,13,31}.",
    )
    parser.add_argument(
        "--label-ref-file", type=Path, default=ROOT / "subtracted4e7_initial.h5"
    )
    parser.add_argument(
        "--label-cnf-ckpt",
        type=Path,
        default=ROOT / "cnf_parameters/largersnr7_gbs_checkpoint_ep1265.pth",
    )
    parser.add_argument(
        "--conf-ref-file",
        type=Path,
        default=ROOT / "confusionnoise_cat4e7_initial_generated.h5",
    )
    parser.add_argument(
        "--conf-cnf-ckpt",
        type=Path,
        default=ROOT / "cnf_parameters/confusionnoise_checkpoint_ep100.pth",
    )
    parser.add_argument(
        "--orbit-file",
        type=Path,
        default=ROOT / "Triangle-Simulator/OrbitData/MicroSateOrbitEclipticTCB",
    )
    parser.add_argument("--f-min", type=float, default=0.00024163156424403717)
    parser.add_argument("--f-max", type=float, default=0.02)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--total-samples", type=int, default=1000)
    parser.add_argument("--focus-range-min", type=float, default=0.00024)
    parser.add_argument("--focus-range-max", type=float, default=0.002)
    parser.add_argument("--focus-factor", type=float, default=2.0)
    parser.add_argument("--duration", type=float, default=3.154e7)
    parser.add_argument("--dt", type=float, default=15.0)
    parser.add_argument("--acc", type=float, default=3.0e-15)
    parser.add_argument("--oms", type=float, default=8.0e-12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-batch-size", type=int, default=5000)
    parser.add_argument("--mask-width", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--stats-every", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet-gwg", action="store_true")
    return parser.parse_args()


def validate_args(args):
    if args.f_min <= 0.0 or args.f_max <= args.f_min:
        raise ValueError("--f-min and --f-max must define a positive range")
    if args.num_points < 2:
        raise ValueError("--num-points must be at least 2")
    if args.total_samples < 1:
        raise ValueError("--total-samples must be positive")
    if args.focus_factor <= 0.0:
        raise ValueError("--focus-factor must be positive")
    if args.duration <= 0.0 or args.dt <= 0.0:
        raise ValueError("--duration and --dt must be positive")
    if args.acc <= 0.0 or args.oms <= 0.0:
        raise ValueError("--acc and --oms must be positive")
    if args.source_batch_size < 1:
        raise ValueError("--source-batch-size must be positive")
    if args.mask_width < 1:
        raise ValueError("--mask-width must be positive")


def build_bin_table(f_axis, args):
    mask = (f_axis >= args.f_min) & (f_axis <= args.f_max)
    if not np.any(mask):
        raise ValueError("No frequency bins fall inside the requested range")

    first = int(np.argmax(mask))
    last = len(f_axis) - int(np.argmax(mask[::-1])) - 1
    starts = []
    for idx in range(first, last + 1, args.num_points):
        if idx + args.num_points <= len(f_axis):
            starts.append(idx)

    if not starts:
        raise ValueError("The requested range is shorter than --num-points")

    weights = np.ones(len(starts), dtype=np.float64)
    if args.focus_factor != 1.0:
        for i, start in enumerate(starts):
            center = f_axis[start + args.num_points // 2]
            if args.focus_range_min <= center <= args.focus_range_max:
                weights[i] = args.focus_factor
    return np.asarray(starts, dtype=np.int64), weights / np.sum(weights)


def init_sampling_stats(f_axis, starts, num_points):
    stats = {}
    for start in starts:
        f_start = f_axis[start]
        f_end = f_axis[start + num_points - 1]
        stats[f"{f_start:.6f}_{f_end:.6f}"] = {
            "start_idx": int(start),
            "count": 0,
        }
    return stats


def main():
    args = parse_args()
    validate_args(args)
    if _RUNTIME_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Missing runtime dependency. Activate the environment with CuPy, "
            "GBGPU, GWG, nflows, scikit-learn, and Triangle available."
        ) from _RUNTIME_IMPORT_ERROR

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    cp.random.seed(args.seed)

    args.output_dir = args.output_dir.resolve()
    prepare_output_dir(args.output_dir, args.overwrite)

    f_axis = build_frequency_axis(args.duration, args.dt)
    df = 1.0 / args.duration
    starts, probabilities = build_bin_table(f_axis, args)
    sampling_stats = init_sampling_stats(f_axis, starts, args.num_points)
    stats_path = args.output_dir / "sampling_stats.json"

    arms = load_arms(args.arms_file)
    noise_model = TDIPSDs(sacc=args.acc, sro=args.oms)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gb = GBGPU(
        use_gpu=(device.type == "cuda"),
        orbit_file=str(args.orbit_file),
        unequal_arm=True,
    )
    label_cnf = CNFModelWrapper(args.label_cnf_ckpt, args.label_ref_file, device)
    conf_cnf = CNFModelWrapper(args.conf_cnf_ckpt, args.conf_ref_file, device)

    manifest = {
        "created_unix": time.time(),
        "generator": Path(__file__).name,
        "target": "all generated GB sources in one target",
        "noise_model": "TDIPSDs.PSD_A2_unequal/PSD_E2_unequal",
        "acc": args.acc,
        "oms": args.oms,
        "arms_file": str(args.arms_file.resolve()),
        "arms_delay_mean": arms,
        "duration": args.duration,
        "dt": args.dt,
        "num_points": args.num_points,
        "f_min": args.f_min,
        "f_max": args.f_max,
        "seed": args.seed,
        "total_samples": args.total_samples,
    }
    write_json(args.output_dir / "generation_manifest.json", manifest)

    print(f"Output: {args.output_dir}")
    print(f"Device: {device}")
    print(f"Frequency bins: {len(starts)}")
    print(f"Samples: {args.total_samples}")

    for sample_idx in range(args.total_samples):
        t0 = time.time()
        start_idx = int(np.random.choice(starts, p=probabilities))
        end_idx = start_idx + args.num_points
        f_slice = f_axis[start_idx:end_idx]
        f_start = float(f_slice[0])
        f_end = float(f_slice[-1])
        stats_key = f"{f_start:.6f}_{f_end:.6f}"
        sampling_stats[stats_key]["count"] += 1

        sample_min = max(0.0, f_start - bleed_padding(f_start))
        n_label = dynamic_count(label_cnf, sample_min, f_end)
        n_conf = dynamic_count(conf_cnf, sample_min, f_end)

        catalogs = []
        if n_label > 0:
            catalogs.append(label_cnf.sample_parameters(sample_min, f_end, n_label))
        if n_conf > 0:
            catalogs.append(conf_cnf.sample_parameters(sample_min, f_end, n_conf))
        catalog = (
            np.concatenate(catalogs)
            if catalogs
            else np.array([], dtype=label_cnf._output_dtype())
        )

        with suppress_output(args.quiet_gwg):
            gb_a, gb_e = generate_all_gb_local_bin(
                catalog,
                gb,
                f_axis,
                args.duration,
                args.dt,
                start_idx,
                end_idx,
                args.source_batch_size,
            )

        psd_a = np.asarray(
            noise_model.PSD_A2_unequal(f_slice, arms), dtype=np.float64
        )
        psd_e = np.asarray(
            noise_model.PSD_E2_unequal(f_slice, arms), dtype=np.float64
        )
        if np.any(~np.isfinite(psd_a)) or np.any(psd_a <= 0.0):
            raise ValueError(f"Invalid A-channel PSD at sample {sample_idx}")
        if np.any(~np.isfinite(psd_e)) or np.any(psd_e <= 0.0):
            raise ValueError(f"Invalid E-channel PSD at sample {sample_idx}")

        noise_seed = seed_for_sample(args.seed, sample_idx)
        rng = np.random.default_rng(noise_seed)
        noise_a = frequency_domain_noise(psd_a, df, rng)
        noise_e = frequency_domain_noise(psd_e, df, rng)

        input_a = gb_a + noise_a
        input_e = gb_e + noise_e
        norm_a = float(np.mean(np.abs(input_a)))
        norm_e = float(np.mean(np.abs(input_e)))
        if norm_a <= 0.0 or norm_e <= 0.0:
            raise ValueError(f"Invalid normalization at sample {sample_idx}")

        inputs = np.stack(
            (to_channels(input_a / norm_a), to_channels(input_e / norm_e)),
            axis=0,
        )
        targets = np.stack(
            (to_channels(gb_a / norm_a), to_channels(gb_e / norm_e)),
            axis=0,
        )[None, ...]

        mask_a = dilate_mask(np.abs(gb_a) > 0.0, args.mask_width)
        mask_e = dilate_mask(np.abs(gb_e) > 0.0, args.mask_width)
        masks = np.stack(
            (
                np.concatenate((mask_a, mask_a)),
                np.concatenate((mask_e, mask_e)),
            ),
            axis=0,
        )[None, ...]

        stats = {
            "f_slice": f_slice,
            "sqrt_psd_A": np.float64(norm_a),
            "sqrt_psd_E": np.float64(norm_e),
            "inst_psd_A": psd_a,
            "inst_psd_E": psd_e,
            "real_inst_psd_A": noise_a,
            "real_inst_psd_E": noise_e,
            "bin_key": stats_key,
            "bin_start_idx": int(start_idx),
            "bin_start_freq": np.float64(f_start),
            "bin_end_freq": np.float64(f_end),
            "n_label": int(n_label),
            "n_conf": int(n_conf),
            "n_sources": int(len(catalog)),
            "A_acc_true": np.float64(noise_model.sa),
            "A_oms_true": np.float64(noise_model.so),
            "arms_delay_mean": dict(arms),
            "noise_model": "TDIPSDs.PSD_A2_unequal/PSD_E2_unequal",
            "noise_seed": np.uint64(noise_seed),
        }

        out_file = args.output_dir / f"sample_{sample_idx:06d}_bin_{start_idx}.pt"
        atomic_torch_save(
            {"inputs": inputs, "targets": targets, "masks": masks, "stats": stats},
            out_file,
        )

        if (sample_idx + 1) % args.stats_every == 0:
            write_json(stats_path, sampling_stats)
        if (sample_idx + 1) % args.log_every == 0:
            elapsed = time.time() - t0
            print(
                f"{sample_idx + 1}/{args.total_samples} "
                f"f={f_start:.6e} sources={len(catalog)} time={elapsed:.2f}s"
            )

    write_json(stats_path, sampling_stats)
    print(f"Done. Stats written to {stats_path}")


if __name__ == "__main__":
    main()
