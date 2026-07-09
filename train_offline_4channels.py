import argparse
import glob
import itertools
import os
import time
from contextlib import nullcontext

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, RandomSampler


class Iteration(nn.Module):
    def __init__(self, in_channels=4, out_channels=4):
        super().__init__()
        kernel_size = 31

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv1d(in_c, out_c, kernel_size=kernel_size, stride=1, padding="same"),
                nn.BatchNorm1d(out_c),
                nn.ReLU(inplace=True),
            )

        self.enc1 = block(in_channels, 128)
        self.enc2 = block(128, 256)
        self.enc3 = block(256, 512)
        self.enc4 = block(512, 1024)
        self.enc5 = block(1024, 2048)

        self.bottleneck = nn.Sequential(
            block(2048, 2048),
            block(2048, 2048),
        )

        self.dec1 = block(4096, 1024)
        self.dec2 = block(2048, 512)
        self.dec3 = block(1024, 256)
        self.dec4 = block(512, 128)
        self.dec5 = block(256, 64)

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


class OfflineDataset(Dataset):
    def __init__(self, data_dirs, label_idx=0):
        super().__init__()
        self.files = []
        for data_dir in data_dirs:
            matched = glob.glob(os.path.join(data_dir, "*.pt"))
            self.files.extend(matched)
            print(f"{data_dir}: {len(matched)} files")

        if not self.files:
            raise RuntimeError("No .pt files found in the provided directories.")

        self.label_idx = label_idx
        print(f"Total files: {len(self.files)}")
        print(f"Label index: {self.label_idx}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = torch.load(self.files[idx], map_location="cpu", weights_only=False)
        inputs = data["inputs"]
        targets = data["targets"][self.label_idx]
        stats = data["stats"]
        return inputs, targets, stats


def cpu_collate_fn(batch):
    inputs = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    stats = [item[2] for item in batch]

    inputs_t = torch.from_numpy(np.ascontiguousarray(np.stack(inputs)))
    targets_t = torch.from_numpy(np.ascontiguousarray(np.stack(targets)))

    return inputs_t, targets_t, stats


def to_4ch_tensor(tensor):
    batch, channels, length_total = tensor.shape
    length = length_total // 2

    a_real = tensor[:, 0, :length]
    a_imag = tensor[:, 0, length:]
    e_real = tensor[:, 1, :length]
    e_imag = tensor[:, 1, length:]

    return torch.stack([a_real, a_imag, e_real, e_imag], dim=1)


def smooth_curve(y, window=5):
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return y

    window = int(window)
    if window <= 1:
        return y

    window = min(window, y.size)
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(y, kernel, mode="same")


def save_comparison_image(pred_tensor, target_tensor, input_tensor, stats, outpath):
    def revert_to_2ch(tensor):
        a_channel = torch.cat([tensor[0], tensor[1]], dim=0)
        e_channel = torch.cat([tensor[2], tensor[3]], dim=0)
        return torch.stack([a_channel, e_channel], dim=0)

    pred_tensor = revert_to_2ch(pred_tensor)
    target_tensor = revert_to_2ch(target_tensor)
    input_tensor = revert_to_2ch(input_tensor)

    pred_np = pred_tensor.detach().float().cpu().numpy()
    target_np = target_tensor.detach().float().cpu().numpy()
    input_np = input_tensor.detach().float().cpu().numpy()

    _, length_total = pred_np.shape
    length = length_total // 2
    f_axis = stats["f_slice"]
    df = 1.0 / 3.154e7

    sqrt_psd_a = stats["sqrt_psd_A"]
    sqrt_psd_e = stats["sqrt_psd_E"]
    inst_a = stats.get("inst_psd_A", stats.get("inst_psd_A1"))
    inst_e = stats.get("inst_psd_E", stats.get("inst_psd_E1"))

    if "real_inst_psd_A" in stats:
        psd_a_plot = np.abs(stats["real_inst_psd_A"]) ** 2 * 2.0 * df
        psd_e_plot = np.abs(stats["real_inst_psd_E"]) ** 2 * 2.0 * df
    else:
        psd_a_plot = stats.get("total_psd_A_plot", inst_a)
        psd_e_plot = stats.get("total_psd_E_plot", inst_e)

    mean_asd_a = np.sqrt(np.mean(inst_a))
    mean_asd_e = np.sqrt(np.mean(inst_e))

    def to_complex(flat_vec):
        return flat_vec[:length] + 1j * flat_vec[length:]

    def to_physical(flat_vec, norm_arr):
        complex_phys = to_complex(flat_vec) * norm_arr
        return np.concatenate([np.real(complex_phys), np.imag(complex_phys)])

    def asd_from_whitened(flat_vec, norm_arr):
        return np.abs(to_complex(flat_vec)) * norm_arr * np.sqrt(2.0 * df)

    pred_phys_a = to_physical(pred_np[0], sqrt_psd_a)
    target_phys_a = to_physical(target_np[0], sqrt_psd_a)
    asd_input_a = asd_from_whitened(input_np[0], sqrt_psd_a)
    asd_pred_a = asd_from_whitened(pred_np[0], sqrt_psd_a)
    asd_res_a = asd_from_whitened(input_np[0] - pred_np[0], sqrt_psd_a)
    asd_noise_a = np.sqrt(psd_a_plot)

    pred_phys_e = to_physical(pred_np[1], sqrt_psd_e)
    target_phys_e = to_physical(target_np[1], sqrt_psd_e)
    asd_input_e = asd_from_whitened(input_np[1], sqrt_psd_e)
    asd_pred_e = asd_from_whitened(pred_np[1], sqrt_psd_e)
    asd_res_e = asd_from_whitened(input_np[1] - pred_np[1], sqrt_psd_e)
    asd_noise_e = np.sqrt(psd_e_plot)

    fig, axes = plt.subplots(3, 2, figsize=(14, 15), constrained_layout=True)

    axes[0, 0].plot(target_phys_a, label="Target", linewidth=1)
    axes[0, 0].plot(pred_phys_a, label="Prediction", linewidth=1)
    axes[0, 0].set_title("A channel")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[1, 0].plot(target_phys_a - pred_phys_a, linewidth=1)
    axes[1, 0].set_title("A channel residual")
    axes[1, 0].grid(True, alpha=0.3)

    axes[2, 0].loglog(f_axis, asd_input_a, linewidth=1.0, label="Input")
    axes[2, 0].loglog(f_axis, asd_noise_a, linestyle="--", linewidth=1.0, label="Noise")
    axes[2, 0].axhline(y=mean_asd_a, linestyle="-.", linewidth=2.0, label="Mean noise")
    axes[2, 0].loglog(f_axis, asd_pred_a, linestyle="--", linewidth=1.2, label="Prediction")
    axes[2, 0].loglog(f_axis, asd_res_a, linestyle="--", linewidth=1.0, label="Input - prediction")
    axes[2, 0].set_title(f"A channel ASD: {f_axis[0]:.6f}-{f_axis[-1]:.6f} Hz")
    axes[2, 0].legend(fontsize="small")
    axes[2, 0].grid(True, which="both", linestyle="--", alpha=0.5)

    axes[0, 1].plot(target_phys_e, label="Target", linewidth=1)
    axes[0, 1].plot(pred_phys_e, label="Prediction", linewidth=1)
    axes[0, 1].set_title("E channel")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 1].plot(target_phys_e - pred_phys_e, linewidth=1)
    axes[1, 1].set_title("E channel residual")
    axes[1, 1].grid(True, alpha=0.3)

    axes[2, 1].loglog(f_axis, asd_input_e, linewidth=1.0, label="Input")
    axes[2, 1].loglog(f_axis, asd_noise_e, linestyle="--", linewidth=1.0, label="Noise")
    axes[2, 1].axhline(y=mean_asd_e, linestyle="-.", linewidth=2.0, label="Mean noise")
    axes[2, 1].loglog(f_axis, asd_pred_e, linestyle="--", linewidth=1.2, label="Prediction")
    axes[2, 1].loglog(f_axis, asd_res_e, linestyle="--", linewidth=1.0, label="Input - prediction")
    axes[2, 1].set_title(f"E channel ASD: {f_axis[0]:.6f}-{f_axis[-1]:.6f} Hz")
    axes[2, 1].legend(fontsize="small")
    axes[2, 1].grid(True, which="both", linestyle="--", alpha=0.5)

    n_label = stats.get("n_label", "?")
    n_conf = stats.get("n_conf", "?")
    fig.suptitle(f"Label N={n_label}, configuration N={n_conf}", fontsize=14)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def compute_loss(preds, targets, inputs, target_inst_energy):
    loss_mse = ((preds - targets) ** 2).mean()

    residuals = inputs - preds
    res_energy_a = residuals[:, 0, :] ** 2 + residuals[:, 1, :] ** 2
    res_energy_e = residuals[:, 2, :] ** 2 + residuals[:, 3, :] ** 2
    res_energy = torch.stack([res_energy_a, res_energy_e], dim=1)

    res_energy_bin_mean = torch.nn.functional.avg_pool1d(
        res_energy, kernel_size=64, stride=64
    )
    target_energy_bin_mean = torch.nn.functional.avg_pool1d(
        target_inst_energy, kernel_size=64, stride=64
    )

    ratio = res_energy_bin_mean / target_energy_bin_mean
    loss_is = (ratio - torch.log(ratio) - 1.0).mean()

    return loss_mse + 0.15 * loss_is


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dirs", nargs="+", required=True)
    parser.add_argument("--compare-outdir", type=str, default="./training_outputs")
    parser.add_argument("--train-mode", type=str, choices=["epochs", "steps"], default="steps")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--total-batches", type=int, default=10000)
    parser.add_argument("--label-idx", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--plot-every", type=int, default=100)
    parser.add_argument("--resume-path", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.total_batches < 0:
        raise ValueError("--total-batches must be non-negative.")

    if args.resume_path:
        args.resume_path = os.path.abspath(os.path.expanduser(args.resume_path))
        if not os.path.isfile(args.resume_path):
            raise FileNotFoundError(args.resume_path)

    os.makedirs(args.compare_outdir, exist_ok=True)
    comp_dir = os.path.join(args.compare_outdir, "comparison_images")
    checkpoint_dir = os.path.join(args.compare_outdir, "checkpoints")
    os.makedirs(comp_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = OfflineDataset(args.data_dirs, label_idx=args.label_idx)

    if args.train_mode == "steps":
        sampler = RandomSampler(
            dataset,
            replacement=True,
            num_samples=args.total_batches * args.batch_size,
        )
        train_loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            collate_fn=cpu_collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=cpu_collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    model = Iteration(in_channels=4, out_channels=4).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    train_losses = []
    batch_x = []
    loss_buffer = []
    global_batch_idx = 0

    if args.resume_path:
        print(f"Loading checkpoint: {args.resume_path}")
        ckpt = torch.load(args.resume_path, map_location="cpu", weights_only=False)

        required_keys = {"batch_idx", "model_state_dict"}
        missing_keys = required_keys.difference(ckpt)
        if missing_keys:
            raise KeyError(f"Missing checkpoint keys: {sorted(missing_keys)}")

        model_to_load = model.module if isinstance(model, nn.DataParallel) else model
        model_state = {
            key.removeprefix("module."): value
            for key, value in ckpt["model_state_dict"].items()
        }
        model_to_load.load_state_dict(model_state)

        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        else:
            print("Optimizer state not found; starting a new optimizer state.")

        global_batch_idx = int(ckpt["batch_idx"])
        train_losses = ckpt.get("train_losses", [])
        batch_x = ckpt.get("batch_x", [])
        print(f"Resumed from batch {global_batch_idx}.")

        del ckpt, model_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.train_mode == "steps" and global_batch_idx > args.total_batches:
        raise ValueError(
            f"Checkpoint batch {global_batch_idx} exceeds total batches {args.total_batches}."
        )

    def checkpoint_payload(batch_idx):
        state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        return {
            "batch_idx": batch_idx,
            "model_state_dict": state_dict,
            "optimizer_state_dict": optimizer.state_dict(),
            "train_losses": train_losses,
            "batch_x": batch_x,
        }

    def save_training_checkpoint(path, batch_idx):
        tmp_path = f"{path}.tmp"
        try:
            torch.save(checkpoint_payload(batch_idx), tmp_path)
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def get_batch_iterator():
        if args.train_mode == "steps":
            remaining_batches = args.total_batches - global_batch_idx
            print(f"Remaining batches: {remaining_batches}")
            yield from itertools.islice(train_loader, remaining_batches)
        else:
            for epoch in range(args.epochs):
                print(f"Epoch {epoch + 1}/{args.epochs}")
                yield from train_loader

    amp_context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    start_time = time.time()

    try:
        for inputs_cpu, targets_cpu, stats_list in get_batch_iterator():
            batch_start = time.time()

            inputs = inputs_cpu.to(device, non_blocking=True)
            targets = targets_cpu.to(device, non_blocking=True)

            inputs = to_4ch_tensor(inputs)
            targets = to_4ch_tensor(targets)

            real_noise_a = torch.tensor(
                np.array([s["real_inst_psd_A"] for s in stats_list]),
                dtype=torch.complex64,
                device=device,
            )
            real_noise_e = torch.tensor(
                np.array([s["real_inst_psd_E"] for s in stats_list]),
                dtype=torch.complex64,
                device=device,
            )

            real_energy_a = real_noise_a.real ** 2 + real_noise_a.imag ** 2
            real_energy_e = real_noise_e.real ** 2 + real_noise_e.imag ** 2

            norm_a = torch.tensor(
                [s["sqrt_psd_A"] for s in stats_list],
                dtype=torch.float32,
                device=device,
            ).view(-1, 1)
            norm_e = torch.tensor(
                [s["sqrt_psd_E"] for s in stats_list],
                dtype=torch.float32,
                device=device,
            ).view(-1, 1)

            target_psd_a = real_energy_a / (norm_a ** 2)
            target_psd_e = real_energy_e / (norm_e ** 2)
            target_psd = torch.stack([target_psd_a, target_psd_e], dim=1)

            optimizer.zero_grad(set_to_none=True)

            with amp_context:
                preds = model(inputs)
                loss = compute_loss(preds, targets, inputs, target_psd)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_buffer.append(loss.item())

            mean_loss = float(np.mean(loss_buffer))
            train_losses.append(mean_loss)
            batch_x.append(global_batch_idx + 1)
            loss_buffer = []

            ax.clear()
            ax.plot(batch_x, train_losses, label="Training loss", alpha=0.6)
            if len(train_losses) >= 5:
                ax.plot(batch_x, smooth_curve(train_losses, 10), label="Smoothed", linewidth=2.0)
            ax.set_yscale("log")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.savefig(os.path.join(args.compare_outdir, "loss_curve.png"), dpi=150)

            elapsed = time.time() - batch_start
            total_elapsed = time.time() - start_time
            print(
                f"Batch {global_batch_idx + 1:06d} | "
                f"loss={mean_loss:.6e} | "
                f"batch_time={elapsed:.2f}s | "
                f"elapsed={total_elapsed:.2f}s"
            )

            if (global_batch_idx + 1) % args.plot_every == 0:
                ckpt_path = os.path.join(
                    checkpoint_dir,
                    f"model_batch_{global_batch_idx + 1:06d}.pth",
                )
                save_training_checkpoint(ckpt_path, global_batch_idx + 1)
                print(f"Checkpoint saved: {ckpt_path}")

            if (global_batch_idx + 1) % 5000 == 0:
                plot_idx = 0
                for idx, stats in enumerate(stats_list):
                    if 0.0008 <= stats["f_slice"][0] <= 0.002:
                        plot_idx = idx
                        break

                save_comparison_image(
                    preds[plot_idx],
                    targets[plot_idx],
                    inputs[plot_idx],
                    stats_list[plot_idx],
                    os.path.join(comp_dir, f"comparison_batch_{global_batch_idx + 1:06d}.png"),
                )

            global_batch_idx += 1

    except KeyboardInterrupt:
        path = os.path.join(checkpoint_dir, f"model_batch_{global_batch_idx:06d}.pth")
        save_training_checkpoint(path, global_batch_idx)
        print(f"Interrupted. Checkpoint saved: {path}")
    finally:
        plt.close("all")
        print("Training finished.")


if __name__ == "__main__":
    main()
