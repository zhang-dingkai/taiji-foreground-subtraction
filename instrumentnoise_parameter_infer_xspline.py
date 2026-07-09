import argparse
import os
import multiprocessing as mp

import h5py
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from tqdm import tqdm
import emcee
import corner
from scipy.interpolate import CubicSpline
from Triangle.Noise import TDIPSDs


class Iteration(nn.Module):
    def __init__(self, in_channels=4, out_channels=4):
        super().__init__()
        self.kernel_size = 31

        def make_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv1d(in_c, out_c, kernel_size=self.kernel_size, stride=1, padding="same"),
                nn.BatchNorm1d(out_c),
                nn.ReLU(inplace=True),
            )

        self.enc1 = make_block(in_channels, 128)
        self.enc2 = make_block(128, 256)
        self.enc3 = make_block(256, 512)
        self.enc4 = make_block(512, 1024)
        self.enc5 = make_block(1024, 2048)

        self.bottleneck = nn.Sequential(
            make_block(2048, 2048),
            make_block(2048, 2048),
        )

        self.dec1 = make_block(4096, 1024)
        self.dec2 = make_block(2048, 512)
        self.dec3 = make_block(1024, 256)
        self.dec4 = make_block(512, 128)
        self.dec5 = make_block(256, 64)

        self.final_conv = nn.Conv1d(64, out_channels, kernel_size=15, stride=1, padding="same")

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)

        b = self.bottleneck(e5)

        d1 = self.dec1(torch.cat([b, e5], dim=1))
        d2 = self.dec2(torch.cat([d1, e4], dim=1))
        d3 = self.dec3(torch.cat([d2, e3], dim=1))
        d4 = self.dec4(torch.cat([d3, e2], dim=1))
        d5 = self.dec5(torch.cat([d4, e1], dim=1))

        return self.final_conv(d5)


def split_theta(theta, n_knots):
    log_A_acc = theta[0]
    log_A_oms = theta[1]
    spline_A = theta[2 : 2 + n_knots]
    spline_E = theta[2 + n_knots : 2 + 2 * n_knots]
    return log_A_acc, log_A_oms, spline_A, spline_E


def log_prior(theta, n_knots, spline_bound=0.15, sigma_y=0.05, sigma_diff=0.05):
    log_A_acc, log_A_oms, spline_A, spline_E = split_theta(theta, n_knots)

    if not (-16.0 < log_A_acc < -13.0 and -13.0 < log_A_oms < -9.0):
        return -np.inf

    spline_values = np.concatenate([spline_A, spline_E])
    if np.any(spline_values < -spline_bound) or np.any(spline_values > spline_bound):
        return -np.inf

    penalty_zero = -0.15 * np.sum((spline_values / sigma_y) ** 2)
    penalty_smooth = -0.15 * (
        np.sum((np.diff(spline_A) / sigma_diff) ** 2)
        + np.sum((np.diff(spline_E) / sigma_diff) ** 2)
    )
    return penalty_zero + penalty_smooth


def log_likelihood(theta, f, psd_res_A, psd_res_E, knot_freqs, n_knots, temperature=1.0):
    log_A_acc, log_A_oms, spline_A, spline_E = split_theta(theta, n_knots)

    noise_model = TDIPSDs(sacc=10 ** log_A_acc, sro=10 ** log_A_oms)
    Sn_A = noise_model.PSD_A2(f)
    Sn_E = noise_model.PSD_E2(f)

    log_knot_freqs = np.log10(knot_freqs)
    log_f = np.log10(f)

    spline_scale_A = 10 ** CubicSpline(log_knot_freqs, spline_A)(log_f)
    spline_scale_E = 10 ** CubicSpline(log_knot_freqs, spline_E)(log_f)

    Sn_A_eff = Sn_A * spline_scale_A
    Sn_E_eff = Sn_E * spline_scale_E

    if (
        np.any(Sn_A_eff <= 0)
        or np.any(Sn_E_eff <= 0)
        or np.any(~np.isfinite(Sn_A_eff))
        or np.any(~np.isfinite(Sn_E_eff))
    ):
        return -np.inf

    valid = (f > 1e-5) & (f < 0.03)
    if not np.any(valid):
        return -np.inf

    lnL_A = np.sum(np.log(Sn_A_eff[valid]) + psd_res_A[valid] / Sn_A_eff[valid])
    lnL_E = np.sum(np.log(Sn_E_eff[valid]) + psd_res_E[valid] / Sn_E_eff[valid])
    return -0.5 * (lnL_A + lnL_E) / temperature


def log_probability(theta, f, psd_res_A, psd_res_E, knot_freqs, n_knots, temperature):
    lp = log_prior(theta, n_knots)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta, f, psd_res_A, psd_res_E, knot_freqs, n_knots, temperature)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll


def load_h5_simple(path):
    try:
        df = pd.read_hdf(path, key="tdi")
        return {"f": df["f"].values, "A": df["A"].values, "E": df["E"].values}
    except Exception:
        pass

    try:
        df = pd.read_hdf(path, key="S")
        return {"f": df["f"].values, "A": df["A"].values, "E": df["E"].values}
    except Exception:
        pass

    with h5py.File(path, "r") as h5:
        if "A" in h5 and "E" in h5 and "f" in h5:
            return {"f": h5["f"][:], "A": h5["A"][:], "E": h5["E"][:]}
        if "tdi" in h5 and "f" in h5["tdi"] and "A" in h5["tdi"] and "E" in h5["tdi"]:
            return {"f": h5["tdi"]["f"][:], "A": h5["tdi"]["A"][:], "E": h5["tdi"]["E"][:]}

    raise RuntimeError(f"Cannot parse HDF5 structure: {path}")


def align_by_value(target_f, src_data, src_name="data", atol=1e-12, rtol=1e-7):
    src_f = src_data["f"]
    start_idx = np.searchsorted(src_f, target_f[0])
    end_idx = start_idx + len(target_f)

    if start_idx < 0 or end_idx > len(src_f):
        raise ValueError(f"{src_name} does not cover the requested frequency range.")

    aligned_f = src_f[start_idx:end_idx]
    if len(aligned_f) != len(target_f):
        raise ValueError(f"{src_name} frequency range has an unexpected length.")

    if not np.allclose(aligned_f, target_f, rtol=rtol, atol=atol):
        max_diff = np.max(np.abs(aligned_f - target_f))
        raise ValueError(f"{src_name} frequency axis is not aligned. Max difference: {max_diff:.3e}")

    return src_data["A"][start_idx:end_idx], src_data["E"][start_idx:end_idx]


def generate_noise_realization(psd_arr, df):
    scale = np.sqrt(np.abs(psd_arr) / (4.0 * df))
    return (np.random.randn(len(psd_arr)) + 1j * np.random.randn(len(psd_arr))) * scale


def prepare_tensor_4ch(data_A, data_E):
    arr = np.stack(
        [
            np.real(data_A),
            np.imag(data_A),
            np.real(data_E),
            np.imag(data_E),
        ],
        axis=0,
    )
    return torch.from_numpy(arr).unsqueeze(0).float()


def parse_output_4ch(tensor):
    out = tensor.squeeze(0).detach().cpu().numpy()
    if out.ndim != 2 or out.shape[0] != 4:
        raise ValueError(f"Expected model output with shape [4, L], got {out.shape}")
    pred_A = out[0] + 1j * out[1]
    pred_E = out[2] + 1j * out[3]
    return pred_A, pred_E


def smooth_in_linear_space(y, window=200):
    window = int(window)
    if window <= 1 or len(y) == 0:
        return y
    if len(y) == 1:
        return y.copy()
    window = min(window, len(y))
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    y_padded = np.pad(y, (pad_left, pad_right), mode="reflect")
    kernel = np.ones(window) / window
    return np.convolve(y_padded, kernel, mode="valid")


def get_psd(x, df):
    return np.abs(x) ** 2 * (2.0 * df)


def plot_physics_corner(flat_samples, outpath):
    true_acc_log = np.log10(3e-15)
    true_oms_log = np.log10(8e-12)
    flat_physics = flat_samples[:, :2]

    acc_min = min(np.min(flat_physics[:, 0]), true_acc_log)
    acc_max = max(np.max(flat_physics[:, 0]), true_acc_log)
    oms_min = min(np.min(flat_physics[:, 1]), true_oms_log)
    oms_max = max(np.max(flat_physics[:, 1]), true_oms_log)

    acc_margin = max((acc_max - acc_min) * 0.1, 0.05)
    oms_margin = max((oms_max - oms_min) * 0.1, 0.05)

    fig = plt.figure(figsize=(10, 10))
    fig_corner = corner.corner(
        flat_physics,
        fig=fig,
        range=[(acc_min - acc_margin, acc_max + acc_margin), (oms_min - oms_margin, oms_max + oms_margin)],
        labels=[r"$\log_{10}(A_{acc})$", r"$\log_{10}(A_{oms})$"],
        truths=[true_acc_log, true_oms_log],
        truth_color="#d13854",
        show_titles=True,
        title_kwargs={"fontsize": 14},
        label_kwargs={"fontsize": 15, "labelpad": 25},
        quantiles=[0.16, 0.5, 0.84],
        bins=40,
        smooth=1.0,
        smooth1d=1.0,
        color="#2c525c",
        fill_contours=True,
        alpha_fill_contours=0.3,
        max_n_ticks=5,
    )
    for ax in fig_corner.axes:
        ax.tick_params(axis="both", which="major", labelsize=10)
    fig_corner.subplots_adjust(bottom=0.15, left=0.15)
    fig_corner.savefig(outpath, dpi=300)
    plt.close(fig_corner)


def plot_mcmc_fit_comparison(
    f_mcmc,
    psd_res_A,
    psd_res_E,
    psd_input_A,
    psd_input_E,
    flat_samples,
    knot_freqs,
    n_knots,
    outpath,
):
    psd_res_mean = 0.5 * (psd_res_A + psd_res_E)
    psd_input_mean = 0.5 * (psd_input_A + psd_input_E)
    smoothed_residual = smooth_in_linear_space(psd_res_mean, window=200)

    fig, (ax_psd, ax_ratio) = plt.subplots(
        2,
        1,
        figsize=(12, 10),
        dpi=300,
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    ax_psd.loglog(f_mcmc, smoothed_residual, color="black", linewidth=2.0, label="Smoothed Residual")
    ax_psd.loglog(f_mcmc, psd_input_mean, color="gray", alpha=0.65, linewidth=0.1, label="Raw Input")
    ax_psd.loglog(f_mcmc, psd_res_mean, color="magenta", alpha=0.4, linewidth=0.1, label="Raw Residual")

    sample_count = min(12, len(flat_samples))
    sample_indices = np.random.choice(len(flat_samples), size=sample_count, replace=False)

    log_knot_freqs = np.log10(knot_freqs)
    log_f = np.log10(f_mcmc)

    for i, sample_idx in enumerate(sample_indices):
        _, _, spline_A, spline_E = split_theta(flat_samples[sample_idx], n_knots)
        spline_scale_A = 10 ** CubicSpline(log_knot_freqs, spline_A)(log_f)
        spline_scale_E = 10 ** CubicSpline(log_knot_freqs, spline_E)(log_f)
        spline_scale_mean = 0.5 * (spline_scale_A + spline_scale_E)
        label = "Estimated U-Net Bias" if i == 0 else None
        ax_ratio.plot(f_mcmc, spline_scale_mean, color="tab:blue", alpha=0.35, linewidth=2.0, label=label)

    design = TDIPSDs(sacc=3e-15, sro=8e-12)
    design_mean = 0.5 * (design.PSD_A2(f_mcmc) + design.PSD_E2(f_mcmc))
    ax_psd.loglog(f_mcmc, design_mean, color="red", linestyle="--", linewidth=2.5, label="Taiji Design Goal")

    ax_psd.set_ylabel("PSD [1/Hz]", fontsize=12)
    ax_psd.set_title("MCMC Noise Parameter Estimation", fontsize=14)
    ax_psd.grid(True, which="both", alpha=0.3)
    ax_psd.legend(loc="upper left", framealpha=0.9, fontsize=10)

    ax_ratio.axhline(1.0, color="red", linestyle="--", linewidth=2.5, label="Perfect No-Bias (1.0x)")
    ax_ratio.set_xlabel("Frequency (Hz)", fontsize=12)
    ax_ratio.set_ylabel("U-Net Distortion Ratio", fontsize=12)
    ax_ratio.set_xscale("log")
    ax_ratio.set_yscale("log")
    ax_ratio.grid(True, which="both", alpha=0.3)
    ax_ratio.set_xlim(f_mcmc[0], f_mcmc[-1])
    ax_ratio.legend(loc="lower left", framealpha=0.9, fontsize=10)

    for legend in [ax_psd.get_legend(), ax_ratio.get_legend()]:
        if legend is not None:
            for handle in legend.legend_handles:
                handle.set_alpha(1.0)
                handle.set_linewidth(3.0)

    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def run_mcmc_analysis(residual_A, residual_E, input_A, input_E, f_axis, df_freq, out_dir, args):
    valid = f_axis > 1e-5
    f_mcmc = f_axis[valid]
    residual_A_mcmc = residual_A[valid]
    residual_E_mcmc = residual_E[valid]
    input_A_mcmc = input_A[valid]
    input_E_mcmc = input_E[valid]

    psd_res_A = get_psd(residual_A_mcmc, df_freq)
    psd_res_E = get_psd(residual_E_mcmc, df_freq)
    psd_input_A = get_psd(input_A_mcmc, df_freq)
    psd_input_E = get_psd(input_E_mcmc, df_freq)

    knot_freqs = np.logspace(np.log10(f_mcmc[0]), np.log10(f_mcmc[-1]), num=args.n_knots)
    ndim = 2 + 2 * args.n_knots

    nwalkers = args.mcmc_walkers
    if nwalkers < 2 * ndim:
        raise ValueError(f"--mcmc-walkers must be at least {2 * ndim} for {ndim} dimensions.")

    p0 = np.zeros((nwalkers, ndim))
    p0[:, 0] = np.log10(3.0e-15) + args.init_sigma_physics * np.random.randn(nwalkers)
    p0[:, 1] = np.log10(8.0e-12) + args.init_sigma_physics * np.random.randn(nwalkers)
    p0[:, 2:] = args.init_sigma_spline * np.random.randn(nwalkers, ndim - 2)

    n_cpu = max(1, min(args.mcmc_cpus, mp.cpu_count()))
    print(f"Running AE MCMC with {nwalkers} walkers, {args.mcmc_steps} steps, {ndim} dimensions, {n_cpu} CPU workers.")

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_cpu) as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers,
            ndim,
            log_probability,
            args=(f_mcmc, psd_res_A, psd_res_E, knot_freqs, args.n_knots, args.mcmc_temperature),
            pool=pool,
        )
        sampler.run_mcmc(p0, args.mcmc_steps, progress=True)

    discard = args.mcmc_discard if args.mcmc_discard is not None else min(600, args.mcmc_steps // 3)
    flat_samples = sampler.get_chain(discard=discard, thin=args.mcmc_thin, flat=True)
    if len(flat_samples) == 0:
        raise RuntimeError("No MCMC samples remain after discard/thinning.")

    plot_mcmc_fit_comparison(
        f_mcmc=f_mcmc,
        psd_res_A=psd_res_A,
        psd_res_E=psd_res_E,
        psd_input_A=psd_input_A,
        psd_input_E=psd_input_E,
        flat_samples=flat_samples,
        knot_freqs=knot_freqs,
        n_knots=args.n_knots,
        outpath=os.path.join(out_dir, "mcmc_fit_comparison_with_ratio.png"),
    )

    plot_physics_corner(
        flat_samples=flat_samples,
        outpath=os.path.join(out_dir, "mcmc_corner_physics_only.png"),
    )

    median_acc, median_oms = np.median(flat_samples[:, :2], axis=0)
    print("MCMC completed.")
    print(f"Estimated A_acc: {10 ** median_acc:.3e} (reference: 3.000e-15)")
    print(f"Estimated A_oms: {10 ** median_oms:.3e} (reference: 8.000e-12)")


def make_left_context(values, split_idx, pad_len):
    if split_idx >= pad_len:
        return values[split_idx - pad_len : split_idx]

    segment = values[:split_idx]
    if len(segment) == 0:
        return np.full(pad_len, values[split_idx], dtype=values.dtype)
    if len(segment) == 1:
        return np.pad(segment, (pad_len - 1, 0), mode="edge")
    return np.pad(segment, (pad_len - len(segment), 0), mode="reflect")


def make_right_context(values, split_idx, pad_len):
    segment = values[split_idx:]
    if len(segment) == 0:
        return np.full(pad_len, values[split_idx - 1], dtype=values.dtype)
    if len(segment) == 1:
        return np.pad(segment, (0, pad_len - 1), mode="edge")
    padded = np.pad(segment, (0, pad_len), mode="reflect")
    return padded[-pad_len:]


def build_window_starts(padded_len, win_len, stride):
    if padded_len < win_len:
        raise ValueError("Padded sequence is shorter than the inference window.")

    starts = list(range(0, padded_len - win_len + 1, stride))
    last_start = padded_len - win_len
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def load_model(path, device):
    model = Iteration(in_channels=4, out_channels=4).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}

    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise RuntimeError(
            "Failed to load the checkpoint into the 4-channel model. "
            "Make sure the checkpoint was trained with in_channels=4 and out_channels=4."
        ) from exc

    model.eval()
    return model


def validate_args(args):
    if args.f_min < 1e-5:
        raise ValueError("--f-min must be at least 1e-5 for this pipeline.")
    if args.f_min >= args.f_max:
        raise ValueError("--f-min must be smaller than --f-max.")
    if not (0.0 <= args.crop_percent < 0.5):
        raise ValueError("--crop-percent must be in the interval [0, 0.5).")
    if args.num_points <= 0:
        raise ValueError("--num-points must be positive.")
    if args.mcmc_temperature <= 0:
        raise ValueError("--mcmc-temperature must be positive.")
    if args.n_knots < 2:
        raise ValueError("--n-knots must be at least 2.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth-path", type=str, required=True)
    parser.add_argument("--signal-file", type=str, default="out_data4e7.h5")
    parser.add_argument("--inst-file", type=str, default="instrumentnoise.h5")
    parser.add_argument("--f-min", type=float, required=True)
    parser.add_argument("--f-max", type=float, required=True)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--crop-percent", type=float, default=0.1)
    parser.add_argument("--output-dir", type=str, default="inference_combined_result")
    parser.add_argument("--mcmc-walkers", type=int, default=64)
    parser.add_argument("--mcmc-steps", type=int, default=700)
    parser.add_argument("--mcmc-discard", type=int, default=None)
    parser.add_argument("--mcmc-thin", type=int, default=1)
    parser.add_argument("--mcmc-cpus", type=int, default=64)
    parser.add_argument("--mcmc-temperature", type=float, default=1.0)
    parser.add_argument("--n-knots", type=int, default=6)
    parser.add_argument("--init-sigma-physics", type=float, default=1e-3)
    parser.add_argument("--init-sigma-spline", type=float, default=0.1)

    args = parser.parse_args()
    validate_args(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Using device: {device}")
    model = load_model(args.pth_path, device)

    print("Loading data.")
    sig_data = load_h5_simple(args.signal_file)
    inst_data = load_h5_simple(args.inst_file)

    master_f = sig_data["f"]
    if len(master_f) < 2:
        raise ValueError("The signal frequency axis must contain at least two points.")
    df = master_f[1] - master_f[0]

    idx_1e5 = np.searchsorted(master_f, 1e-5)
    idx_fmin = np.searchsorted(master_f, args.f_min)
    idx_fmax = np.searchsorted(master_f, args.f_max)

    if idx_fmax <= idx_1e5:
        raise ValueError("The selected frequency range is empty.")

    f_global = master_f[idx_1e5:idx_fmax]
    global_inst_psd_A, global_inst_psd_E = align_by_value(f_global, inst_data, "instrument data")
    global_sig_A = sig_data["A"][idx_1e5:idx_fmax]
    global_sig_E = sig_data["E"][idx_1e5:idx_fmax]

    global_noise_A = generate_noise_realization(global_inst_psd_A, df)
    global_noise_E = generate_noise_realization(global_inst_psd_E, df)

    global_input_A = global_sig_A + global_noise_A
    global_input_E = global_sig_E + global_noise_E

    split_idx = idx_fmin - idx_1e5
    proc_input_A = global_input_A[split_idx:]
    proc_input_E = global_input_E[split_idx:]

    if len(proc_input_A) == 0 or len(proc_input_E) == 0:
        raise ValueError("No samples remain after applying --f-min.")

    win_len = args.num_points
    crop = int(win_len * args.crop_percent)
    valid_len = win_len - 2 * crop
    stride = valid_len
    pad_len = win_len

    if valid_len <= 0:
        raise ValueError("The valid window length is non-positive. Reduce --crop-percent.")

    pad_left_A = make_left_context(global_input_A, split_idx, pad_len)
    pad_left_E = make_left_context(global_input_E, split_idx, pad_len)
    pad_right_A = make_right_context(global_input_A, split_idx, pad_len)
    pad_right_E = make_right_context(global_input_E, split_idx, pad_len)

    input_A_padded = np.concatenate([pad_left_A, proc_input_A, pad_right_A])
    input_E_padded = np.concatenate([pad_left_E, proc_input_E, pad_right_E])
    padded_len = len(input_A_padded)

    full_pred_A_padded = np.zeros(padded_len, dtype=np.complex128)
    full_pred_E_padded = np.zeros(padded_len, dtype=np.complex128)
    filled = np.zeros(padded_len, dtype=bool)

    starts = build_window_starts(padded_len, win_len, stride)
    print(f"Running 4-channel overlap-discard inference on {len(starts)} windows.")

    for start in tqdm(starts):
        end = start + win_len
        chunk_A = input_A_padded[start:end]
        chunk_E = input_E_padded[start:end]

        if len(chunk_A) != win_len or len(chunk_E) != win_len:
            continue

        norm_A = np.mean(np.abs(chunk_A))
        norm_E = np.mean(np.abs(chunk_E))
        if norm_A == 0 or norm_E == 0:
            raise ValueError("Encountered a zero normalization factor during inference.")

        model_input = prepare_tensor_4ch(chunk_A / norm_A, chunk_E / norm_E).to(device)
        with torch.no_grad():
            model_output = model(model_input)

        pred_A, pred_E = parse_output_4ch(model_output)
        pred_A *= norm_A
        pred_E *= norm_E

        pred_valid_A = pred_A[crop : win_len - crop]
        pred_valid_E = pred_E[crop : win_len - crop]

        out_start = start + crop
        out_end = out_start + valid_len
        full_pred_A_padded[out_start:out_end] = pred_valid_A
        full_pred_E_padded[out_start:out_end] = pred_valid_E
        filled[out_start:out_end] = True

    proc_slice = slice(pad_len, pad_len + len(proc_input_A))
    if not np.all(filled[proc_slice]):
        missing = np.count_nonzero(~filled[proc_slice])
        raise RuntimeError(f"Inference did not fill {missing} processed samples.")

    full_pred_A = full_pred_A_padded[proc_slice]
    full_pred_E = full_pred_E_padded[proc_slice]

    residual_A_proc = proc_input_A - full_pred_A
    residual_E_proc = proc_input_E - full_pred_E

    raw_input_A_low = global_input_A[:split_idx]
    raw_input_E_low = global_input_E[:split_idx]

    combined_residual_A = np.concatenate([raw_input_A_low, residual_A_proc])
    combined_residual_E = np.concatenate([raw_input_E_low, residual_E_proc])

    run_mcmc_analysis(
        residual_A=combined_residual_A,
        residual_E=combined_residual_E,
        input_A=global_input_A,
        input_E=global_input_E,
        f_axis=f_global,
        df_freq=df,
        out_dir=args.output_dir,
        args=args,
    )


if __name__ == "__main__":
    main()
