
"""
MBHB + Model emcee sampling with a heterodyne likelihood.

Main model

For c in {A, E},

    r_c(f; theta) = d_c(f) - h_c(f; theta) - ghat_c(f; theta_cache)

with one of two diagonal effective PSD models:

    inst-fixed: S_c,eff(f) = S_c,inst(f)
    inst-mult:  S_c,eff(f) = S_c,inst(f) * 10 ** s_c(log10 f)

The model predicts and subtracts the galactic-binary foreground residual for
each walker proposal.

"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pickle
import time
import traceback
import multiprocessing as mp
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

try:
    from scipy.interpolate import CubicSpline
except Exception:
    CubicSpline = None

try:
    import cupy as cp
except Exception:
    cp = None

DAY = 86400.0

MBHB_SAMPLING_NAMES = [
    "log10_chirp_mass", "mass_ratio", "spin_1z", "spin_2z", "coalescence_time",
    "coalescence_phase", "log10_luminosity_distance", "cos_inclination", "longitude",
    "sin_latitude", "psi",
]
DEFAULT_ORBIT_DIR = os.environ.get(
    "TRIANGLE_ORBIT_DIR",
    "/home/disk/zhang4/Triangle-Simulator/OrbitData/MicroSateOrbitEclipticTCB",
)

TORCH_REAL_DTYPE_MAP = {"float32": torch.float32, "float64": torch.float64}
TORCH_UNET_DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


# ======================================================================================
# Small utilities
# ======================================================================================

def import_object(spec: str):
    if ":" not in spec:
        raise ValueError(f"Import spec must be 'module.submodule:object', got: {spec}")
    module_name, obj_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, obj_name)


def load_file(path: str) -> Dict[str, Any]:
    ext = os.path.splitext(path)[1].lower()
    if ext != ".pkl":
        raise ValueError("This script expects a notebook-style .pkl input file.")
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict-like object from pickle, got {type(obj)}")
    required = ["frequency", "AET", "parameters", "response_kwargs"]
    missing = [k for k in required if k not in obj]
    if missing:
        raise KeyError(f"Input .pkl missing keys: {missing}")
    return obj



def parse_torch_real_dtype(name: str) -> torch.dtype:
    key = str(name).lower()
    if key not in TORCH_REAL_DTYPE_MAP:
        raise ValueError(f"Unsupported real dtype '{name}'.")
    return TORCH_REAL_DTYPE_MAP[key]


def parse_torch_unet_dtype(name: str) -> torch.dtype:
    key = str(name).lower()
    if key not in TORCH_UNET_DTYPE_MAP:
        raise ValueError(f"Unsupported U-Net dtype '{name}'.")
    return TORCH_UNET_DTYPE_MAP[key]


def torch_complex_dtype_from_real(real_dtype: torch.dtype) -> torch.dtype:
    if real_dtype == torch.float32:
        return torch.complex64
    if real_dtype == torch.float64:
        return torch.complex128
    raise ValueError(f"Unsupported real dtype for complex pairing: {real_dtype}")


def numpy_real_dtype_from_torch(real_dtype: torch.dtype):
    return np.float32 if real_dtype == torch.float32 else np.float64


def numpy_complex_dtype_from_torch(real_dtype: torch.dtype):
    return np.complex64 if real_dtype == torch.float32 else np.complex128


def torch_dtype_to_array_dtype(dtype: torch.dtype):
    if dtype == torch.float32:
        return np.float32
    if dtype == torch.float64:
        return np.float64
    if dtype == torch.complex64:
        return np.complex64
    if dtype == torch.complex128:
        return np.complex128
    return None


def to_numpy_array(x: Any) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    if hasattr(x, "get"):
        x = x.get()
    return np.asarray(x)


def to_backend_array(x: Any, xp, dtype=None):
    if xp is np:
        arr = to_numpy_array(x)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        return arr
    if cp is None:
        raise RuntimeError("cupy is not available")
    return xp.asarray(x, dtype=dtype)


def to_torch_tensor(x: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    if cp is not None and isinstance(x, cp.ndarray):
        arr = x
        array_dtype = torch_dtype_to_array_dtype(dtype)
        if array_dtype is not None and arr.dtype != array_dtype:
            arr = arr.astype(array_dtype, copy=False)
        arr = cp.ascontiguousarray(arr)
        t = torch.from_dlpack(arr)
        if t.device != device:
            t = t.to(device=device)
        if t.dtype != dtype:
            t = t.to(dtype=dtype)
        return t
    return torch.as_tensor(x, dtype=dtype, device=device)


def as_numpy_complex(x: Any) -> np.ndarray:
    arr = to_numpy_array(x)
    if not np.iscomplexobj(arr):
        return arr.astype(np.complex128)
    return arr.astype(np.complex128, copy=False)


def as_numpy_real(x: Any) -> np.ndarray:
    return to_numpy_array(x).astype(np.float64, copy=False)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def fmt_seconds(sec: float) -> str:
    sec = float(sec)
    if sec < 1e-3:
        return f"{sec * 1e6:.1f} us"
    if sec < 1.0:
        return f"{sec * 1e3:.2f} ms"
    return f"{sec:.3f} s"


def timing_print(enabled: bool, tag: str, message: str) -> None:
    if enabled:
        print(f"[timing][{tag}] {message}", flush=True)


def finite_debug_summary(x: Any) -> Dict[str, Any]:
    arr = to_numpy_array(x)
    out: Dict[str, Any] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "size": int(arr.size)}
    if arr.size == 0:
        out.update({"all_finite": True, "finite_fraction": 1.0})
        return out
    if np.iscomplexobj(arr):
        finite = np.isfinite(arr.real) & np.isfinite(arr.imag)
        abs_arr = np.abs(arr)
    else:
        finite = np.isfinite(arr)
        abs_arr = np.abs(arr)
    out["all_finite"] = bool(np.all(finite))
    out["finite_fraction"] = float(np.count_nonzero(finite) / arr.size)
    out["nan_count"] = int(np.count_nonzero(~finite))
    if np.any(finite):
        out["abs_min_finite"] = float(np.min(abs_arr[finite]))
        out["abs_max_finite"] = float(np.max(abs_arr[finite]))
    return out


# ======================================================================================
# Parameter conversion: 11D MBHB block
# ======================================================================================

def param_arr_to_dict(theta: np.ndarray) -> Dict[str, np.ndarray]:
    theta = np.asarray(theta)
    return {
        "chirp_mass": np.power(10.0, theta[..., 0]),
        "mass_ratio": theta[..., 1],
        "spin_1z": theta[..., 2],
        "spin_2z": theta[..., 3],
        "coalescence_time": theta[..., 4],
        "coalescence_phase": theta[..., 5],
        "luminosity_distance": np.power(10.0, theta[..., 6]),
        "inclination": np.arccos(np.clip(theta[..., 7], -1.0, 1.0)),
        "longitude": theta[..., 8],
        "latitude": np.arcsin(np.clip(theta[..., 9], -1.0, 1.0)),
        "psi": theta[..., 10],
    }


def param_dict_to_arr(p: Dict[str, Any]) -> np.ndarray:
    return np.array([
        np.log10(p["chirp_mass"]),
        p["mass_ratio"],
        p["spin_1z"],
        p["spin_2z"],
        p["coalescence_time"],
        p["coalescence_phase"],
        np.log10(p["luminosity_distance"]),
        np.cos(p["inclination"]),
        p["longitude"],
        np.sin(p["latitude"]),
        p["psi"],
    ], dtype=np.float64)


def mbhb_parameter_summary(theta_ref: np.ndarray) -> Dict[str, Any]:
    p = param_arr_to_dict(np.asarray(theta_ref, dtype=np.float64))

    def scalar(name: str) -> float:
        return float(np.asarray(p[name]).reshape(-1)[0])

    chirp_mass = scalar("chirp_mass")
    q = scalar("mass_ratio")
    eta = q / (1.0 + q) ** 2
    total_mass = chirp_mass / eta ** (3.0 / 5.0)
    total_mass_sec = total_mass * 4.92549095e-6
    f_isco_hz = 1.0 / (6.0 ** 1.5 * np.pi * total_mass_sec)
    return {
        "physical": {k: scalar(k) for k in [
            "chirp_mass", "mass_ratio", "spin_1z", "spin_2z", "coalescence_time",
            "coalescence_phase", "luminosity_distance", "inclination", "longitude", "latitude", "psi"
        ]},
        "sampling_theta_11d": np.asarray(theta_ref, dtype=np.float64).tolist(),
        "derived": {"eta": float(eta), "total_mass": float(total_mass), "f_isco_hz": float(f_isco_hz)},
    }


# ======================================================================================
# Priors
# ======================================================================================
@dataclass
class BoxPrior:
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def from_json(cls, s: str) -> "BoxPrior":
        cfg = json.loads(s)
        names = [
            "log10_chirp_mass", "mass_ratio", "spin_1z", "spin_2z", "coalescence_time",
            "coalescence_phase", "log10_luminosity_distance", "cos_inclination", "longitude",
            "sin_latitude", "psi",
        ]
        lower = np.array([cfg[k][0] for k in names], dtype=np.float64)
        upper = np.array([cfg[k][1] for k in names], dtype=np.float64)
        return cls(lower=lower, upper=upper)

    def sample(self, size: Tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
        u = rng.random(size + (len(self.lower),))
        return self.lower + (self.upper - self.lower) * u

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        inside = np.all((x >= self.lower) & (x <= self.upper), axis=-1)
        out = np.full(inside.shape, -np.inf, dtype=np.float64)
        if np.any(inside):
            vol = np.prod(self.upper - self.lower)
            out[inside] = -np.log(vol)
        return out


@dataclass
class JointMBHBSplinePrior:
    mbhb_prior: BoxPrior
    nknots: int
    covariance_model: str = "inst-fixed"
    y_bound: float = 0.5
    sigma_y: float = 0.05
    sigma_diff: float = 0.05
    init_sigma_y: float = 1e-3

    def __post_init__(self):
        self.covariance_model = str(self.covariance_model).lower()
        if self.covariance_model not in {"inst-fixed", "inst-mult"}:
            raise ValueError("covariance_model must be 'inst-fixed' or 'inst-mult'.")

    @property
    def has_spline(self) -> bool:
        return self.covariance_model == "inst-mult"

    @property
    def ndim(self) -> int:
        if not self.has_spline:
            return 11
        return 11 + 2 * int(self.nknots)

    @property
    def parameter_names(self) -> List[str]:
        names = list(MBHB_SAMPLING_NAMES)
        if not self.has_spline:
            return names
        names += [f"spline_y_A_{i}" for i in range(int(self.nknots))]
        names += [f"spline_y_E_{i}" for i in range(int(self.nknots))]
        return names

    def split(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x)
        theta = x[..., :11]
        if not self.has_spline:
            empty = np.zeros(x.shape[:-1] + (0,), dtype=np.float64)
            return theta, empty, empty
        k = int(self.nknots)
        return theta, x[..., 11:11+k], x[..., 11+k:11+2*k]

    def sample(self, size: Tuple[int, ...], rng: np.random.Generator, mbhb_prior: Optional[BoxPrior] = None) -> np.ndarray:
        p = mbhb_prior if mbhb_prior is not None else self.mbhb_prior
        mbhb = p.sample(size, rng)
        if not self.has_spline:
            return mbhb
        y = self.init_sigma_y * rng.standard_normal(size + (2 * int(self.nknots),))
        y = np.clip(y, -0.5 * self.y_bound, 0.5 * self.y_bound)
        return np.concatenate([mbhb, y], axis=-1)

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != self.ndim:
            raise ValueError(f"Expected ndim={self.ndim}, got shape {x.shape}")
        theta, yA, yE = self.split(x)
        out = self.mbhb_prior.logpdf(theta)
        if not self.has_spline:
            return out
        y = np.concatenate([yA, yE], axis=-1)
        bad = np.any(np.abs(y) > self.y_bound, axis=-1)
        out[bad] = -np.inf
        good = np.isfinite(out)
        if np.any(good):
            penalty = np.zeros_like(out[good])
            if self.sigma_y > 0:
                penalty += -0.5 * np.sum((y[good] / self.sigma_y) ** 2, axis=-1)
            if self.nknots > 1 and self.sigma_diff > 0:
                dA = np.diff(yA[good], axis=-1)
                dE = np.diff(yE[good], axis=-1)
                penalty += -0.5 * (np.sum((dA / self.sigma_diff) ** 2, axis=-1) +
                                   np.sum((dE / self.sigma_diff) ** 2, axis=-1))
            out[good] += penalty
        return out


# ======================================================================================
# U-Net model and predictor
# ======================================================================================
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
        self.bottleneck = nn.Sequential(make_block(2048, 2048), make_block(2048, 2048))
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


UNET_LAYOUT_DESCRIPTIONS = {
    "4ch": "4-channel real/imag AE: [A.real, A.imag, E.real, E.imag] with length L",
}


def infer_unet_layout(state_dict: Dict[str, torch.Tensor]) -> str:
    key_in = "enc1.0.weight"
    key_out = "final_conv.weight"
    if key_in not in state_dict or key_out not in state_dict:
        raise KeyError("Checkpoint is missing enc1.0.weight or final_conv.weight.")
    in_channels = int(state_dict[key_in].shape[1])
    out_channels = int(state_dict[key_out].shape[0])
    if in_channels != 4 or out_channels != 4:
        raise ValueError(
            f"Unsupported U-Net checkpoint layout: in={in_channels}, out={out_channels}. "
            "This script is fixed to the 4-channel [A.real, A.imag, E.real, E.imag] layout."
        )
    return "4ch"


def reflect_pad_complex_lastdim(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    xr = F.pad(x.real.unsqueeze(1), (left, right), mode="reflect").squeeze(1)
    xi = F.pad(x.imag.unsqueeze(1), (left, right), mode="reflect").squeeze(1)
    return torch.complex(xr, xi)


class GBUNetBatchPredictor:
    def __init__(self, ckpt_path: str, device: torch.device, infer_batch_size_windows: int = 4096,
                 win_len: int = 512, crop_percent: float = 0.1, model_dtype: torch.dtype = torch.float32,
                 timing: bool = False, timing_every: int = 1,
                 timing_tag: str = "unet"):
        self.device = device
        self.win_len = int(win_len)
        self.crop_percent = float(crop_percent)
        self.crop = int(round(self.win_len * self.crop_percent))
        self.stride = self.win_len - 2 * self.crop
        if self.crop <= 0 or self.stride <= 0:
            raise ValueError("crop-percent must leave a positive valid window length.")
        self.infer_batch_size_windows = int(infer_batch_size_windows)
        self.model_dtype = model_dtype
        self.timing = bool(timing)
        self.timing_every = max(1, int(timing_every))
        self.timing_tag = str(timing_tag)
        self._call_count = 0

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.layout = infer_unet_layout(state_dict)
        self.layout_description = UNET_LAYOUT_DESCRIPTIONS[self.layout]
        channels = 4
        self.model = Iteration(in_channels=channels, out_channels=channels).to(
            device=self.device,
            dtype=self.model_dtype,
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def _model_input(self, wA: torch.Tensor, wE: torch.Tensor) -> torch.Tensor:
        x = torch.stack([wA.real, wA.imag, wE.real, wE.imag], dim=1)
        return x.to(self.model_dtype)

    def _model_output(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if y.dtype not in (torch.float32, torch.float64):
            y = y.float()
        return torch.complex(y[:, 0, :], y[:, 1, :]), torch.complex(y[:, 2, :], y[:, 3, :])

    @torch.inference_mode()
    def predict_batch(self, resA: torch.Tensor, resE: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t_total0 = time.perf_counter()
        self._call_count += 1
        do_timing = self.timing and (self._call_count % self.timing_every == 0)
        if resA.ndim != 2 or resE.ndim != 2:
            raise ValueError("predict_batch expects [B,L] complex tensors")
        B, L = resA.shape
        if L < self.win_len:
            raise ValueError(f"Processing band length {L} must be >= win_len={self.win_len}")
        t0 = time.perf_counter()
        xA_pad = reflect_pad_complex_lastdim(resA, self.crop, self.win_len)
        xE_pad = reflect_pad_complex_lastdim(resE, self.crop, self.win_len)
        t_pad = time.perf_counter() - t0

        t0 = time.perf_counter()
        num_steps = int(math.ceil(L / self.stride))
        wA = xA_pad.unfold(-1, self.win_len, self.stride)[:, :num_steps, :]
        wE = xE_pad.unfold(-1, self.win_len, self.stride)[:, :num_steps, :]
        normA = torch.mean(torch.abs(wA), dim=-1)
        normE = torch.mean(torch.abs(wE), dim=-1)
        normA = torch.where(normA > 0, normA, torch.ones_like(normA))
        normE = torch.where(normE > 0, normE, torch.ones_like(normE))
        x = self._model_input(
            (wA / normA[..., None]).reshape(-1, self.win_len),
            (wE / normE[..., None]).reshape(-1, self.win_len),
        )
        if x.shape[-1] != self.win_len:
            raise RuntimeError(
                f"Internal U-Net input length mismatch for 4ch layout: got {x.shape[-1]}, expected {self.win_len}."
            )
        n_total = x.shape[0]
        t_prep = time.perf_counter() - t0

        preds_A, preds_E = [], []
        t0 = time.perf_counter()
        n_micro = 0
        for i in range(0, n_total, self.infer_batch_size_windows):
            j = min(i + self.infer_batch_size_windows, n_total)
            pA, pE = self._model_output(self.model(x[i:j]))
            preds_A.append(pA)
            preds_E.append(pE)
            n_micro += 1
        t_forward = time.perf_counter() - t0

        t0 = time.perf_counter()
        predA = torch.cat(preds_A, dim=0).reshape(B, num_steps, self.win_len).to(wA.dtype) * normA[..., None]
        predE = torch.cat(preds_E, dim=0).reshape(B, num_steps, self.win_len).to(wE.dtype) * normE[..., None]
        predA_valid = predA[:, :, self.crop:-self.crop].reshape(B, -1)[:, :L]
        predE_valid = predE[:, :, self.crop:-self.crop].reshape(B, -1)[:, :L]
        t_stitch = time.perf_counter() - t0
        timing_print(
            do_timing,
            self.timing_tag,
            f"predict_batch call={self._call_count} B={B} L={L} windows={num_steps} total_windows={n_total} micro_batches={n_micro} | pad={fmt_seconds(t_pad)} prep={fmt_seconds(t_prep)} forward={fmt_seconds(t_forward)} stitch={fmt_seconds(t_stitch)} total={fmt_seconds(time.perf_counter()-t_total0)}",
        )
        return predA_valid, predE_valid


# ======================================================================================
# Waveform / response generation
# ======================================================================================
class MBHBResponseFactory:
    def __init__(self, waveform_class_spec: str, response_class_spec: str,
                 orbit_object_spec: Optional[str], orbit_class_spec: str, orbit_dir: Optional[str],
                 waveform_mode: str, response_extra_json: str, use_gpu_waveform: bool):
        self.waveform_class_spec = waveform_class_spec
        self.response_class_spec = response_class_spec
        self.orbit_object_spec = orbit_object_spec
        self.orbit_class_spec = orbit_class_spec
        self.orbit_dir = orbit_dir
        self.waveform_mode = waveform_mode
        self.response_extra_json = response_extra_json
        self.use_gpu_waveform = bool(use_gpu_waveform)
        self.orbit_obj = None

    def _build_orbit(self):
        if self.orbit_object_spec:
            return import_object(self.orbit_object_spec)
        if self.orbit_dir:
            OrbitClass = import_object(self.orbit_class_spec)
            return OrbitClass(OrbitDir=self.orbit_dir)
        return None

    def build(self):
        WaveformClass = import_object(self.waveform_class_spec)
        ResponseClass = import_object(self.response_class_spec)
        orbit_obj = self._build_orbit()
        self.orbit_obj = orbit_obj
        extra = json.loads(self.response_extra_json) if self.response_extra_json else {}
        waveform_generator = WaveformClass(mode=self.waveform_mode, use_gpu=self.use_gpu_waveform)
        if orbit_obj is None:
            try:
                response_generator = ResponseClass(waveform_generator=waveform_generator,
                                                   use_gpu=self.use_gpu_waveform, **extra)
            except TypeError as e:
                raise RuntimeError("The selected response class likely needs an orbit object. Provide --orbit-dir or --orbit-object.") from e
        else:
            response_generator = ResponseClass(orbit_class=orbit_obj, waveform_generator=waveform_generator,
                                               use_gpu=self.use_gpu_waveform, **extra)
        return response_generator


def reconstruct_ae_noise_from_orbit(frequency: np.ndarray, response_kwargs: Dict[str, Any], orbit_obj: Any,
                                    psd_class_spec: str = "Triangle.Noise:TDIPSDs",
                                    mosa_labels_spec: str = "Triangle.Constants:MOSA_labels") -> Tuple[np.ndarray, np.ndarray]:
    if orbit_obj is None:
        raise RuntimeError("Cannot rebuild AE noise without an orbit object.")
    if "tmin" not in response_kwargs or "tmax" not in response_kwargs:
        raise KeyError("response_kwargs must contain 'tmin' and 'tmax' to rebuild AE noise.")
    TDIPSDs = import_object(psd_class_spec)
    mosa_labels = import_object(mosa_labels_spec)
    psd_func = TDIPSDs()
    arm_time = (float(response_kwargs["tmin"]) + float(response_kwargs["tmax"])) / 2.0 * DAY
    ltt_functions = orbit_obj.LTTfunctions()
    arms = {key: ltt_functions[key](arm_time) for key in mosa_labels}
    freq = as_numpy_real(frequency)
    return as_numpy_real(psd_func.PSD_A2_unequal(freq, arms)), as_numpy_real(psd_func.PSD_E2_unequal(freq, arms))


class MBHBDirectFrequencyModel:
    def __init__(self, response_generator, frequency_score: np.ndarray, frequency_proc_full: np.ndarray,
                 response_kwargs: Dict[str, Any], use_gpu_arrays: bool = False,
                 real_dtype=np.float64, complex_dtype=np.complex128,
                 template_nonfinite_policy: str = "zero", response_batch_size: int = 4,
                 gpu_id: Optional[int] = None, timing: bool = False, timing_every: int = 1, timing_tag: str = "template"):
        self.response_generator = response_generator
        self.xp = cp if (use_gpu_arrays and cp is not None) else np
        self.real_dtype = real_dtype
        self.complex_dtype = complex_dtype
        self.template_nonfinite_policy = str(template_nonfinite_policy)
        self.response_batch_size = int(response_batch_size)
        self.gpu_id = gpu_id
        self.timing = bool(timing)
        self.timing_every = max(1, int(timing_every))
        self.timing_tag = str(timing_tag)
        self._call_count = 0
        self.frequency_score = as_numpy_real(frequency_score)
        self.frequency_proc_full = as_numpy_real(frequency_proc_full)
        self.response_kwargs = dict(response_kwargs)
        self.response_kwargs["drop_T"] = True
        self._frequency_score_xp = to_backend_array(self.frequency_score, self.xp, dtype=np.float64)
        self._frequency_proc_full_xp = to_backend_array(self.frequency_proc_full, self.xp, dtype=np.float64)

    def _handle_nonfinite_response(self, out):
        if self.template_nonfinite_policy == "zero":
            return self.xp.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        all_finite = bool(to_numpy_array(self.xp.all(self.xp.isfinite(out))))
        if not all_finite:
            raise FloatingPointError("Response generated NaN/Inf values.")
        return out

    def _response_from_theta(self, theta: np.ndarray, freqs) -> Any:
        theta = np.asarray(theta, dtype=np.float64)

        def _call_response(param_dict):
            if self.xp is cp and self.gpu_id is not None:
                with cp.cuda.Device(self.gpu_id):
                    out_local = self.response_generator.Response(parameters=param_dict, freqs=freqs, **self.response_kwargs)
            else:
                out_local = self.response_generator.Response(parameters=param_dict, freqs=freqs, **self.response_kwargs)
            out_local = to_backend_array(out_local, self.xp, dtype=self.complex_dtype)
            return self._handle_nonfinite_response(out_local)

        if theta.ndim == 1:
            out = _call_response(param_arr_to_dict(theta))
            if out.shape[0] < 2:
                raise ValueError(f"Response returned shape {out.shape}; expected AE in first dimension")
            return out[:2]
        out = _call_response(param_arr_to_dict(theta))
        if out.ndim == 2 and theta.shape[0] == 1:
            out = out[:, None, :]
        if out.ndim != 3:
            raise ValueError(f"Batched Response returned shape {out.shape}; expected [2,N,F]")
        return out[:2]

    def _response_batch(self, theta_batch: np.ndarray, freqs_backend, stage_name: str):
        theta_batch = np.asarray(theta_batch, dtype=np.float64)
        if theta_batch.ndim == 1:
            theta_batch = theta_batch[None, :]
        self._call_count += 1
        do_timing = self.timing and (self._call_count % self.timing_every == 0)
        t_total0 = time.perf_counter()
        chunks = []
        for i in range(0, theta_batch.shape[0], self.response_batch_size):
            j = min(i + self.response_batch_size, theta_batch.shape[0])
            h_chunk = self._response_from_theta(theta_batch[i:j], freqs_backend)
            h_chunk = self.xp.transpose(h_chunk, (1, 0, 2))
            chunks.append(h_chunk.astype(self.complex_dtype, copy=False))
        out = chunks[0] if len(chunks) == 1 else self.xp.concatenate(chunks, axis=0)
        timing_print(do_timing, self.timing_tag,
                     f"{stage_name} call={self._call_count} batch={theta_batch.shape[0]} freqs={len(freqs_backend)} chunks={len(chunks)} total={fmt_seconds(time.perf_counter()-t_total0)}")
        return out

    def score_template_batch(self, theta_batch: np.ndarray):
        return self._response_batch(theta_batch, self._frequency_score_xp, "score_template")

    def proc_template_batch(self, theta_batch: np.ndarray):
        return self._response_batch(theta_batch, self._frequency_proc_full_xp, "proc_template")

    def template_batch_at_frequency(self, theta_batch: np.ndarray, frequency: np.ndarray, stage_name: str = "template"):
        frequency_xp = to_backend_array(as_numpy_real(frequency), self.xp, dtype=np.float64)
        return self._response_batch(theta_batch, frequency_xp, stage_name)


# ======================================================================================
# Data extraction
# ======================================================================================
@dataclass
class LoadedProblem:
    frequency: np.ndarray
    data_A: np.ndarray
    data_E: np.ndarray
    theta_ref: np.ndarray
    response_kwargs: Dict[str, Any]
    diag_psd_A: Optional[np.ndarray]
    diag_psd_E: Optional[np.ndarray]
    raw_obj: Dict[str, Any]


def extract_problem_from_loaded(obj: Dict[str, Any]) -> LoadedProblem:
    frequency = as_numpy_real(obj["frequency"])
    AET = to_numpy_array(obj["AET"])
    if AET.ndim != 2 or AET.shape[0] < 2:
        raise ValueError(f"Expected AET shape [>=2,Nf], got {AET.shape}")
    truth = obj["parameters"]
    theta_ref = param_dict_to_arr(truth)
    response_kwargs = obj["response_kwargs"]
    psd_A = obj.get("psd_A")
    psd_E = obj.get("psd_E")
    return LoadedProblem(
        frequency=frequency,
        data_A=as_numpy_complex(AET[0]),
        data_E=as_numpy_complex(AET[1]),
        theta_ref=theta_ref,
        response_kwargs=dict(response_kwargs),
        diag_psd_A=None if psd_A is None else as_numpy_real(psd_A),
        diag_psd_E=None if psd_E is None else as_numpy_real(psd_E),
        raw_obj=obj,
    )


class SplineBasis:
    """Precomputed linear/cubic basis evaluated in log10 frequency."""
    def __init__(self, frequency: np.ndarray, nknots: int, device: torch.device, real_dtype: torch.dtype,
                 kind: str = "linear"):
        freq = as_numpy_real(frequency)
        if np.any(freq <= 0):
            raise ValueError("SplineBasis requires positive frequencies.")
        self.frequency = freq
        self.nknots = int(nknots)
        self.x_eval = np.log10(freq)
        self.x_knots = np.linspace(float(self.x_eval[0]), float(self.x_eval[-1]), self.nknots)
        kind = str(kind).lower()
        if kind not in {"linear", "cubic"}:
            raise ValueError("--spline-kind must be linear or cubic")
        if kind == "cubic" and CubicSpline is None:
            print("[warn] scipy CubicSpline unavailable; falling back to linear spline basis.", flush=True)
            kind = "linear"
        basis = np.zeros((len(freq), self.nknots), dtype=np.float64)
        eye = np.eye(self.nknots)
        if kind == "cubic":
            for k in range(self.nknots):
                cs = CubicSpline(self.x_knots, eye[k], extrapolate=True)
                basis[:, k] = cs(self.x_eval)
        else:
            for k in range(self.nknots):
                basis[:, k] = np.interp(self.x_eval, self.x_knots, eye[k])
        self.kind = kind
        self.basis_np = basis
        self.basis_t = torch.as_tensor(basis, dtype=real_dtype, device=device)

    def eval(self, y: torch.Tensor, indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        Bmat = self.basis_t if indices is None else self.basis_t[indices]
        return torch.matmul(y, Bmat.transpose(0, 1))


# ======================================================================================
# Heterodyned likelihood and dense U-Net correction
# ======================================================================================

class BaseInstrumentHeterodynedAELikelihood:
    """Fixed-instrument-PSD heterodyne likelihood for d - h(theta), no U-Net subtraction."""
    def __init__(self, template_model: MBHBDirectFrequencyModel,
                 frequency_score: np.ndarray, data_A_score: np.ndarray, data_E_score: np.ndarray,
                 psd_A_score: np.ndarray, psd_E_score: np.ndarray, df: float,
                 base_theta: np.ndarray, num_het_frequency: int = 128,
                 min_h0_abs: float = 1e-25, device: torch.device = torch.device("cpu"),
                 real_dtype: torch.dtype = torch.float64, complex_dtype: torch.dtype = torch.complex128,
                 timing: bool = False, timing_every: int = 1, timing_tag: str = "base-heterodyne"):
        self.template_model = template_model
        self.frequency_score = as_numpy_real(frequency_score)
        self.data_A_score = to_torch_tensor(data_A_score, dtype=complex_dtype, device=device)
        self.data_E_score = to_torch_tensor(data_E_score, dtype=complex_dtype, device=device)
        self.psd_A_score = to_torch_tensor(psd_A_score, dtype=real_dtype, device=device)
        self.psd_E_score = to_torch_tensor(psd_E_score, dtype=real_dtype, device=device)
        self.df = float(df)
        self.device = device
        self.real_dtype = real_dtype
        self.complex_dtype = complex_dtype
        self.num_het_frequency = int(num_het_frequency)
        self.min_h0_abs = float(min_h0_abs)
        self.timing = bool(timing)
        self.timing_every = max(1, int(timing_every))
        self.timing_tag = str(timing_tag)
        self._call_count = 0
        self._build_sparse_grid(np.asarray(base_theta, dtype=np.float64))
        self._precompute_coefficients()

    def _complex_nan_to_zero(self, x: torch.Tensor) -> torch.Tensor:
        finite = torch.isfinite(x.real) & torch.isfinite(x.imag)
        return torch.where(finite, x, torch.zeros((), dtype=x.dtype, device=self.device))

    def _index_sum1(self, values: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((self.Nbin,) + tuple(values.shape[1:]), dtype=values.dtype, device=self.device)
        out.index_add_(0, self.group_idx, values)
        return out

    def _build_sparse_grid(self, base_theta: np.ndarray) -> None:
        fmin = float(np.min(self.frequency_score)) * 0.999999999999
        fmax = float(np.max(self.frequency_score)) * 1.000000000001
        het_frequency = np.logspace(np.log10(fmin), np.log10(fmax), self.num_het_frequency)
        h0_trial = self.template_model.template_batch_at_frequency(base_theta[None, :], het_frequency, "het_base_probe")[0]
        h0_trial_np = to_numpy_array(h0_trial)
        valid = np.where(np.max(np.abs(h0_trial_np), axis=0) > self.min_h0_abs)[0]
        if valid.size >= 2:
            het_frequency = np.logspace(np.log10(float(het_frequency[valid[0]])),
                                        np.log10(float(het_frequency[valid[-1]])),
                                        self.num_het_frequency)
        h0_het = self.template_model.template_batch_at_frequency(base_theta[None, :], het_frequency, "het_base_sparse")[0]
        h0_score = self.template_model.score_template_batch(base_theta[None, :])[0]
        h0_het_np = np.asarray(to_numpy_array(h0_het), dtype=np.complex128)
        small = np.abs(h0_het_np) < self.min_h0_abs
        if np.any(small):
            h0_het_np = h0_het_np.copy()
            h0_het_np[small] = self.min_h0_abs
        self.het_frequency = as_numpy_real(het_frequency)
        self.het_df = to_torch_tensor(np.diff(self.het_frequency), dtype=self.real_dtype, device=self.device)
        self.Nbin = self.het_frequency.size - 1
        self.h0_het = to_torch_tensor(h0_het_np, dtype=self.complex_dtype, device=self.device)
        self.h0_dense_all = to_torch_tensor(h0_score, dtype=self.complex_dtype, device=self.device)
        active = (self.frequency_score >= self.het_frequency[0]) & (self.frequency_score <= self.het_frequency[-1])
        active_idx_np = np.where(active)[0]
        if active_idx_np.size == 0:
            raise RuntimeError("No score frequencies fall inside heterodyne grid.")
        dense_frequency = self.frequency_score[active_idx_np]
        group_idx_np = np.searchsorted(self.het_frequency, dense_frequency, side="right") - 1
        group_idx_np = np.clip(group_idx_np, 0, self.Nbin - 1).astype(np.int64, copy=False)
        offset_np = dense_frequency - self.het_frequency[group_idx_np]
        self.active_idx = torch.as_tensor(active_idx_np, dtype=torch.long, device=self.device)
        self.group_idx = torch.as_tensor(group_idx_np, dtype=torch.long, device=self.device)
        self.frequency_offset = to_torch_tensor(offset_np, dtype=self.real_dtype, device=self.device)
        self.h0_dense = self.h0_dense_all[:, self.active_idx]

    def _precompute_coefficients(self) -> None:
        psdA = self.psd_A_score[self.active_idx]
        psdE = self.psd_E_score[self.active_idx]
        wA = (4.0 * self.df) / psdA
        wE = (4.0 * self.df) / psdE
        h0A = self.h0_dense[0]
        h0E = self.h0_dense[1]
        off = self.frequency_offset
        B0A = self._index_sum1(torch.abs(h0A) ** 2 * wA)
        B1A = self._index_sum1(torch.abs(h0A) ** 2 * wA * off)
        B0E = self._index_sum1(torch.abs(h0E) ** 2 * wE)
        B1E = self._index_sum1(torch.abs(h0E) ** 2 * wE * off)
        self.B0 = torch.stack([B0A, B0E], dim=-1)
        self.B1 = torch.stack([B1A, B1E], dim=-1)
        dA = self.data_A_score[self.active_idx]
        dE = self.data_E_score[self.active_idx]
        A0A = self._index_sum1(torch.conj(dA) * h0A * wA)
        A1A = self._index_sum1(torch.conj(dA) * h0A * wA * off)
        A0E = self._index_sum1(torch.conj(dE) * h0E * wE)
        A1E = self._index_sum1(torch.conj(dE) * h0E * wE * off)
        self.A0 = torch.stack([A0A, A0E], dim=-1)
        self.A1 = torch.stack([A1A, A1E], dim=-1)
        data_quad = torch.sum(torch.abs(dA) ** 2 * wA) + torch.sum(torch.abs(dE) ** 2 * wE)
        self.data_const = (-0.5 * data_quad.real).to(dtype=self.real_dtype)

    def score_batch(self, theta_mbhb: np.ndarray) -> torch.Tensor:
        theta_mbhb = np.asarray(theta_mbhb, dtype=np.float64)
        if theta_mbhb.ndim == 1:
            theta_mbhb = theta_mbhb[None, :]
        self._call_count += 1
        do_timing = self.timing and (self._call_count % self.timing_every == 0)
        t0 = time.perf_counter()
        h_het = self.template_model.template_batch_at_frequency(theta_mbhb, self.het_frequency, "het_template")
        h_het_t = to_torch_tensor(h_het, dtype=self.complex_dtype, device=self.device)
        ratio = self._complex_nan_to_zero(h_het_t / self.h0_het.unsqueeze(0))
        r0 = ratio[:, :, :-1].permute(0, 2, 1)
        r1 = ((ratio[:, :, 1:] - ratio[:, :, :-1]) / self.het_df[None, None, :]).permute(0, 2, 1)
        ll1 = torch.sum((torch.abs(r0) ** 2) * self.B0[None, :, :], dim=(1, 2))
        ll1 = ll1 + 2.0 * torch.sum((torch.conj(r0) * r1).real * self.B1[None, :, :], dim=(1, 2))
        ll2 = torch.sum(self.A0[None, :, :] * r0 + self.A1[None, :, :] * r1, dim=(1, 2)).real
        score = torch.nan_to_num((-0.5 * ll1 + ll2).real + self.data_const, nan=-float("inf"))
        timing_print(do_timing, self.timing_tag,
                     f"score_batch call={self._call_count} B={theta_mbhb.shape[0]} total={fmt_seconds(time.perf_counter()-t0)}")
        return score


class DenseCovarianceCorrection:
    """Dense correction over the scored/processed band.

    It returns L_dense(d - h - U-Net, S_eff) - L_dense(d - h, S_inst).
    For inst-fixed, S_eff = S_inst.  For inst-mult, S_eff = S_inst * 10**s(log10 f).
    """
    def __init__(self, frequency_score: np.ndarray, psd_A_score: np.ndarray, psd_E_score: np.ndarray,
                 df: float, spline_basis: Optional[SplineBasis], covariance_model: str = "inst-fixed",
                 score_indices: Optional[torch.Tensor] = None,
                 include_logdet: bool = True, device: torch.device = torch.device("cpu"),
                 real_dtype: torch.dtype = torch.float64, complex_dtype: torch.dtype = torch.complex128):
        self.frequency_score = as_numpy_real(frequency_score)
        self.psd_A = to_torch_tensor(psd_A_score, dtype=real_dtype, device=device)
        self.psd_E = to_torch_tensor(psd_E_score, dtype=real_dtype, device=device)
        self.df = float(df)
        self.spline_basis = spline_basis
        self.covariance_model = str(covariance_model).lower()
        self.include_logdet = bool(include_logdet)
        self.device = device
        self.real_dtype = real_dtype
        self.complex_dtype = complex_dtype
        if score_indices is None:
            self.score_indices_t = torch.arange(len(self.frequency_score), dtype=torch.long, device=device)
        else:
            self.score_indices_t = score_indices.to(device=device, dtype=torch.long)
        if self.covariance_model not in {"inst-fixed", "inst-mult"}:
            raise ValueError("covariance_model must be 'inst-fixed' or 'inst-mult'.")

    def effective_psd(self, yA: Optional[torch.Tensor], yE: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = self.score_indices_t
        psdA = self.psd_A[idx]
        psdE = self.psd_E[idx]
        tiny = torch.finfo(self.real_dtype).tiny
        if self.covariance_model == "inst-fixed":
            B = int(yA.shape[0]) if yA is not None else 1
            return torch.clamp(psdA[None, :].expand(B, -1), min=tiny), torch.clamp(psdE[None, :].expand(B, -1), min=tiny)
        if self.spline_basis is None:
            raise RuntimeError("Spline basis is required for covariance_model='inst-mult'.")
        if yA is None or yE is None:
            raise RuntimeError("Spline coefficients yA/yE are required for covariance_model='inst-mult'.")
        logTA = torch.clamp(self.spline_basis.eval(yA.to(dtype=self.real_dtype, device=self.device), idx), min=-8.0, max=8.0)
        logTE = torch.clamp(self.spline_basis.eval(yE.to(dtype=self.real_dtype, device=self.device), idx), min=-8.0, max=8.0)
        ten = torch.as_tensor(10.0, dtype=self.real_dtype, device=self.device)
        SeffA = psdA[None, :] * torch.pow(ten, logTA)
        SeffE = psdE[None, :] * torch.pow(ten, logTE)
        return torch.clamp(SeffA, min=tiny), torch.clamp(SeffE, min=tiny)

    def delta_batch(self, yA: Optional[torch.Tensor], yE: Optional[torch.Tensor],
                    resA_before: torch.Tensor, resE_before: torch.Tensor,
                    subA: torch.Tensor, subE: torch.Tensor) -> torch.Tensor:
        idx = self.score_indices_t
        SeffA, SeffE = self.effective_psd(yA, yE)
        resA_before = resA_before[:, idx]
        resE_before = resE_before[:, idx]
        finalA = resA_before - subA[:, idx]
        finalE = resE_before - subE[:, idx]
        psdA = self.psd_A[idx]
        psdE = self.psd_E[idx]
        base_quad = 4.0 * self.df * (
            torch.sum(torch.abs(resA_before) ** 2 / psdA[None, :], dim=-1) +
            torch.sum(torch.abs(resE_before) ** 2 / psdE[None, :], dim=-1)
        )
        eff_quad = 4.0 * self.df * (
            torch.sum(torch.abs(finalA) ** 2 / SeffA, dim=-1) +
            torch.sum(torch.abs(finalE) ** 2 / SeffE, dim=-1)
        )
        out = -0.5 * eff_quad.real - (-0.5 * base_quad.real)
        if self.include_logdet:
            out = out - 0.5 * (torch.sum(torch.log(SeffA), dim=-1) + torch.sum(torch.log(SeffE), dim=-1))
        return torch.nan_to_num(out, nan=-float("inf"), posinf=-float("inf"), neginf=-float("inf"))


class FastCovSplineHeterodyneLikelihood:
    """Fixed instrumental heterodyne base plus dense covariance/U-Net correction."""
    def __init__(self, template_model: MBHBDirectFrequencyModel,
                 frequency_score: np.ndarray, data_A_score: np.ndarray, data_E_score: np.ndarray,
                 psd_A_score: np.ndarray, psd_E_score: np.ndarray, df: float,
                 base_theta: np.ndarray, spline_basis: Optional[SplineBasis], covariance_model: str = "inst-fixed",
                 num_het_frequency: int = 128, min_h0_abs: float = 1e-25,
                 device: torch.device = torch.device("cpu"), real_dtype: torch.dtype = torch.float64,
                 complex_dtype: torch.dtype = torch.complex128, include_logdet: bool = True,
                 timing: bool = False, timing_every: int = 1, timing_tag: str = "fast-covspline-het"):
        self.base = BaseInstrumentHeterodynedAELikelihood(
            template_model=template_model,
            frequency_score=frequency_score,
            data_A_score=data_A_score,
            data_E_score=data_E_score,
            psd_A_score=psd_A_score,
            psd_E_score=psd_E_score,
            df=df,
            base_theta=base_theta,
            num_het_frequency=num_het_frequency,
            min_h0_abs=min_h0_abs,
            device=device,
            real_dtype=real_dtype,
            complex_dtype=complex_dtype,
            timing=timing,
            timing_every=timing_every,
            timing_tag=timing_tag + "-base",
        )
        self.correction = DenseCovarianceCorrection(
            frequency_score=frequency_score,
            psd_A_score=psd_A_score,
            psd_E_score=psd_E_score,
            df=df,
            spline_basis=spline_basis,
            covariance_model=covariance_model,
            score_indices=self.base.active_idx,
            include_logdet=include_logdet,
            device=device,
            real_dtype=real_dtype,
            complex_dtype=complex_dtype,
        )
        self.covariance_model = self.correction.covariance_model

    def score_base_batch(self, theta_mbhb: np.ndarray) -> torch.Tensor:
        return self.base.score_batch(theta_mbhb)

    def delta_batch(self, yA: Optional[torch.Tensor], yE: Optional[torch.Tensor],
                    resA_before: torch.Tensor, resE_before: torch.Tensor,
                    subA: torch.Tensor, subE: torch.Tensor) -> torch.Tensor:
        return self.correction.delta_batch(yA, yE, resA_before, resE_before, subA, subE)

# ======================================================================================
# Main scorer with per-row U-Net subtraction cache
# ======================================================================================
class MBHBUNetScorer:
    def __init__(self, problem: LoadedProblem, template_model: MBHBDirectFrequencyModel,
                 predictor: GBUNetBatchPredictor, likelihood: FastCovSplineHeterodyneLikelihood,
                 score_mask_global: np.ndarray, proc_start_in_score: int, proc_end_in_score: int,
                 proc_mask_global_full: np.ndarray, proc_keep_idx_in_proc: np.ndarray,
                 device: torch.device, nknots: int, gb_subtract_scale: float = 1.0,
                 real_dtype: torch.dtype = torch.float64, complex_dtype: torch.dtype = torch.complex128,
                 unet_update_every: int = 1, unet_freeze_after_step: int = 0,
                 timing: bool = False, timing_every: int = 1, timing_tag: str = "scorer"):
        self.problem = problem
        self.template_model = template_model
        self.predictor = predictor
        self.likelihood = likelihood
        self.device = device
        self.nknots = int(nknots)
        self.gb_subtract_scale = float(gb_subtract_scale)
        self.real_dtype = real_dtype
        self.complex_dtype = complex_dtype
        self.unet_update_every = max(1, int(unet_update_every))
        self.unet_freeze_after_step = max(0, int(unet_freeze_after_step))
        self.timing = bool(timing)
        self.timing_every = max(1, int(timing_every))
        self.timing_tag = str(timing_tag)
        self._call_count = 0
        self._mcmc_step_index: Optional[int] = None
        self._last_unet_bucket = None

        self.score_mask_global = np.asarray(score_mask_global, dtype=bool)
        self.proc_mask_global_full = np.asarray(proc_mask_global_full, dtype=bool)
        self.proc_start_in_score = int(proc_start_in_score)
        self.proc_end_in_score = int(proc_end_in_score)
        self.proc_keep_idx_in_proc = np.asarray(proc_keep_idx_in_proc, dtype=np.int64)
        self.proc_keep_idx_in_proc_t = torch.as_tensor(self.proc_keep_idx_in_proc, dtype=torch.long, device=device)
        self.frequency_score = self.template_model.frequency_score.copy()
        self.frequency_proc_full = self.template_model.frequency_proc_full.copy()

        self.data_A_proc_full = to_torch_tensor(problem.data_A[self.proc_mask_global_full], dtype=self.complex_dtype, device=device)
        self.data_E_proc_full = to_torch_tensor(problem.data_E[self.proc_mask_global_full], dtype=self.complex_dtype, device=device)
        self._cached_subA_proc_full: Optional[torch.Tensor] = None
        self._cached_subE_proc_full: Optional[torch.Tensor] = None
        self._cached_gb_power_proc: Optional[torch.Tensor] = None
        self._per_walker_gb_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def set_mcmc_step(self, step_index: Optional[int]) -> None:
        self._mcmc_step_index = None if step_index is None else int(step_index)

    def _unet_bucket(self):
        if self._mcmc_step_index is not None:
            step = max(1, int(self._mcmc_step_index))
        else:
            step = max(1, int(self._call_count))
        if self.unet_freeze_after_step > 0 and step > self.unet_freeze_after_step:
            step = self.unet_freeze_after_step
        return (step - 1) // self.unet_update_every

    def _unet_cache_enabled(self, walker_indices: Optional[np.ndarray], force_refresh: bool) -> bool:
        return (
            walker_indices is not None
            and not bool(force_refresh)
            and (self.unet_update_every > 1 or self.unet_freeze_after_step > 0)
        )

    def _split_theta(self, theta_full: np.ndarray) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        theta_full = np.asarray(theta_full, dtype=np.float64)
        if theta_full.ndim == 1:
            theta_full = theta_full[None, :]
        if self.likelihood.covariance_model == "inst-fixed":
            if theta_full.shape[-1] != 11:
                raise ValueError(f"Expected 11 MBHB parameters, got shape {theta_full.shape}.")
            empty = torch.zeros((theta_full.shape[0], 0), dtype=self.real_dtype, device=self.device)
            return theta_full, empty, empty
        k = self.nknots
        expected = 11 + 2 * k
        if theta_full.shape[-1] != expected:
            raise ValueError(f"Expected {expected} parameters for inst-mult, got shape {theta_full.shape}.")
        theta_mbhb = theta_full[:, :11]
        yA = torch.as_tensor(theta_full[:, 11:11+k], dtype=self.real_dtype, device=self.device)
        yE = torch.as_tensor(theta_full[:, 11+k:11+2*k], dtype=self.real_dtype, device=self.device)
        return theta_mbhb, yA, yE

    def _compute_proc_residual_before(self, theta_mbhb: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        B = theta_mbhb.shape[0]
        h_proc_full = self.template_model.proc_template_batch(theta_mbhb)
        h_proc_t = to_torch_tensor(h_proc_full, dtype=self.complex_dtype, device=self.device)
        dataA = self.data_A_proc_full.unsqueeze(0).expand(B, -1)
        dataE = self.data_E_proc_full.unsqueeze(0).expand(B, -1)
        return dataA - h_proc_t[:, 0, :], dataE - h_proc_t[:, 1, :]

    def _predict_unet_subtraction(
        self,
        resA_full: torch.Tensor,
        resE_full: torch.Tensor,
        bucket,
        walker_indices: Optional[np.ndarray] = None,
        force_refresh: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Return per-row U-Net subtraction for the current batch.

        Safety rule:
          - If walker_indices are provided and --unet-update-every > 1, cache by
            walker id within the current bucket.
          - If walker_indices are absent, do not reuse cached U-Net outputs.
            This is the safe path for diagnostic or scalar calls where stable
            walker ids are unavailable.
        """
        B = int(resA_full.shape[0])
        cache_enabled = self._unet_cache_enabled(walker_indices, force_refresh)
        info: Dict[str, Any] = {
            "cache_enabled": bool(cache_enabled),
            "cache_hits": 0,
            "cache_misses": B,
            "bucket": bucket,
            "walker_indices_present": walker_indices is not None,
            "freeze_after_step": self.unet_freeze_after_step,
            "frozen": bool(self.unet_freeze_after_step > 0 and self._mcmc_step_index is not None and int(self._mcmc_step_index) > self.unet_freeze_after_step),
        }

        if not cache_enabled:
            gbA_proc, gbE_proc = self.predictor.predict_batch(resA_full, resE_full)
            gbA_proc = (self.gb_subtract_scale * gbA_proc).to(dtype=self.complex_dtype, device=self.device).detach()
            gbE_proc = (self.gb_subtract_scale * gbE_proc).to(dtype=self.complex_dtype, device=self.device).detach()
            gb_power = (torch.sum(torch.abs(gbA_proc) ** 2, dim=-1) +
                        torch.sum(torch.abs(gbE_proc) ** 2, dim=-1)).real.detach()
            # Keep these fields populated for sanity/diagnostic output, but they
            # are not reused unless explicit walker-index caching is active.
            self._cached_subA_proc_full = gbA_proc
            self._cached_subE_proc_full = gbE_proc
            self._cached_gb_power_proc = gb_power
            self._last_unet_bucket = bucket
            return gbA_proc, gbE_proc, gb_power, info

        walker_indices_np = np.asarray(walker_indices, dtype=np.int64).reshape(-1)
        if walker_indices_np.shape[0] != B:
            raise ValueError("walker_indices length must match batch size")

        if self._last_unet_bucket != bucket:
            self._per_walker_gb_cache.clear()
            self._last_unet_bucket = bucket

        missing_rows = [i for i, wid in enumerate(walker_indices_np) if int(wid) not in self._per_walker_gb_cache]
        info["cache_misses"] = len(missing_rows)
        info["cache_hits"] = B - len(missing_rows)

        if missing_rows:
            idx_t = torch.as_tensor(missing_rows, dtype=torch.long, device=self.device)
            gbA_new, gbE_new = self.predictor.predict_batch(
                resA_full.index_select(0, idx_t),
                resE_full.index_select(0, idx_t),
            )
            gbA_new = (self.gb_subtract_scale * gbA_new).to(dtype=self.complex_dtype, device=self.device).detach()
            gbE_new = (self.gb_subtract_scale * gbE_new).to(dtype=self.complex_dtype, device=self.device).detach()
            for j, row in enumerate(missing_rows):
                self._per_walker_gb_cache[int(walker_indices_np[row])] = (gbA_new[j].detach(), gbE_new[j].detach())

        gbA_proc = torch.stack([self._per_walker_gb_cache[int(wid)][0] for wid in walker_indices_np], dim=0)
        gbE_proc = torch.stack([self._per_walker_gb_cache[int(wid)][1] for wid in walker_indices_np], dim=0)
        gb_power = (torch.sum(torch.abs(gbA_proc) ** 2, dim=-1) +
                    torch.sum(torch.abs(gbE_proc) ** 2, dim=-1)).real.detach()
        self._cached_subA_proc_full = gbA_proc
        self._cached_subE_proc_full = gbE_proc
        self._cached_gb_power_proc = gb_power
        return gbA_proc, gbE_proc, gb_power, info

    def score_batch(self, theta_full: np.ndarray, return_components: bool = False,
                    return_debug: bool = False, force_unet_refresh: bool = False,
                    walker_indices: Optional[np.ndarray] = None):
        theta_full = np.asarray(theta_full, dtype=np.float64)
        if theta_full.ndim == 1:
            theta_full = theta_full[None, :]
        B = theta_full.shape[0]
        if walker_indices is not None:
            walker_indices = np.asarray(walker_indices, dtype=np.int64).reshape(-1)
            if walker_indices.shape[0] != B:
                raise ValueError("walker_indices length must match theta batch size")
        self._call_count += 1
        do_timing = self.timing and (self._call_count % self.timing_every == 0)
        t0 = time.perf_counter()
        theta_mbhb, yA, yE = self._split_theta(theta_full)
        bucket = self._unet_bucket()

        score_base = self.likelihood.score_base_batch(theta_mbhb)
        resA_full, resE_full = self._compute_proc_residual_before(theta_mbhb)
        subA_full, subE_full, gb_power, cache_info = self._predict_unet_subtraction(
            resA_full,
            resE_full,
            bucket=bucket,
            walker_indices=walker_indices,
            force_refresh=force_unet_refresh,
        )

        keep = self.proc_keep_idx_in_proc_t
        resA = resA_full[:, keep]
        resE = resE_full[:, keep]
        subA = subA_full[:, keep]
        subE = subE_full[:, keep]
        delta = self.likelihood.delta_batch(yA, yE, resA, resE, subA, subE)
        score = score_base + delta

        timing_print(
            do_timing,
            self.timing_tag,
            f"score_batch call={self._call_count} B={B} cache_enabled={cache_info['cache_enabled']} "
            f"hits={cache_info['cache_hits']} misses={cache_info['cache_misses']} bucket={bucket} "
            f"total={fmt_seconds(time.perf_counter()-t0)}",
        )
        if not return_components:
            if return_debug:
                return {
                    "score_after": score.detach().cpu().numpy(),
                    "nan_debug": {
                        "score_after": finite_debug_summary(score),
                        "unet_cache": cache_info,
                    },
                }
            return score.detach().cpu().numpy()
        zeroA = torch.zeros_like(subA)
        zeroE = torch.zeros_like(subE)
        delta_before = self.likelihood.delta_batch(yA, yE, resA, resE, zeroA, zeroE)
        score_before = score_base + delta_before
        out = {
            "score_after": score.detach().cpu().numpy(),
            "score_before": score_before.detach().cpu().numpy(),
            "score_base_heterodyne": score_base.detach().cpu().numpy(),
            "delta_after_unet": delta.detach().cpu().numpy(),
            "pred_gb_power_proc": gb_power.detach().cpu().numpy(),
            "frequency_score": self.frequency_score.copy(),
            "frequency_proc_full": self.frequency_proc_full.copy(),
            "cached_subA_proc_full": subA_full.detach().cpu().numpy(),
            "cached_subE_proc_full": subE_full.detach().cpu().numpy(),
            "unet_cache": cache_info,
        }
        if return_debug:
            out["nan_debug"] = {
                "theta_full": finite_debug_summary(theta_full),
                "cached_subA_proc_full": finite_debug_summary(subA_full),
                "cached_subE_proc_full": finite_debug_summary(subE_full),
                "resA_before": finite_debug_summary(resA),
                "resE_before": finite_debug_summary(resE),
                "score_after": finite_debug_summary(score),
                "score_before": finite_debug_summary(score_before),
                "covariance_model": self.likelihood.covariance_model,
                "unet_cache": cache_info,
            }
        return out

# ======================================================================================
# Scorer builders and workers
# ======================================================================================

def parse_gpu_ids(spec: str) -> List[int]:
    spec = (spec or "").strip()
    if not spec:
        return []
    return [int(x) for x in spec.split(",") if x.strip() != ""]


def resolve_torch_device(device_arg: str) -> torch.device:
    if str(device_arg).startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable; using CPU.", flush=True)
        return torch.device("cpu")
    return torch.device(device_arg)


def build_default_local_prior(theta_ref: np.ndarray, width_scale: float) -> BoxPrior:
    th = np.asarray(theta_ref, dtype=np.float64).copy()
    s = float(width_scale)
    lower = th.copy(); upper = th.copy()
    lower[0], upper[0] = th[0] - s * 0.1, th[0] + s * 0.1
    lower[1], upper[1] = max(0.0, th[1] - s * 0.1), min(1.0, th[1] + s * 0.1)
    lower[2], upper[2] = max(-0.99, th[2] - s * 0.5), min(0.99, th[2] + s * 0.5)
    lower[3], upper[3] = max(-0.99, th[3] - s * 0.5), min(0.99, th[3] + s * 0.5)
    lower[4], upper[4] = th[4] - s * 1e-3, th[4] + s * 1e-3
    lower[5], upper[5] = 0.0, 2.0 * np.pi
    lower[6], upper[6] = th[6] - s * 0.3, th[6] + s * 0.3
    lower[7], upper[7] = -1.0, 1.0
    lower[8], upper[8] = 0.0, 2.0 * np.pi
    lower[9], upper[9] = -1.0, 1.0
    lower[10], upper[10] = 0.0, np.pi
    return BoxPrior(lower=lower, upper=upper)


def local_box_prior_around_center(center: np.ndarray, prior: BoxPrior, fraction: float) -> BoxPrior:
    """Build an initialization box centered at `center` and clipped to `prior`.

    This only controls the initial walkers.  The actual sampling prior remains `prior`.
    """
    frac = float(fraction)
    if frac <= 0.0:
        return prior
    center = np.asarray(center, dtype=np.float64)
    if center.shape != prior.lower.shape:
        raise ValueError(f"Initialization center has shape {center.shape}, expected {prior.lower.shape}.")
    half = 0.5 * frac * (prior.upper - prior.lower)
    lower = np.maximum(prior.lower, center - half)
    upper = np.minimum(prior.upper, center + half)
    bad = ~(upper > lower)
    if np.any(bad):
        names = [MBHB_SAMPLING_NAMES[i] for i in np.where(bad)[0]]
        raise ValueError(f"Initialization center is outside/too close to prior boundary for parameters: {names}")
    return BoxPrior(lower=lower, upper=upper)


def build_init_mbhb_prior(theta_ref: np.ndarray, prior: BoxPrior, fraction: float) -> BoxPrior:
    # Backward-compatible old behavior: initialize around theta_ref.
    return local_box_prior_around_center(theta_ref, prior, fraction)


def make_init_info(theta_ref: np.ndarray, init_prior: BoxPrior, fraction: float) -> Dict[str, Any]:
    return {
        "init_mode": "truth-local",
        "init_fraction_of_prior": float(fraction),
        "uses_truth_as_center": True,
        "init_center_11d": np.asarray(theta_ref, dtype=np.float64).tolist(),
        "init_prior_lower": np.asarray(init_prior.lower, dtype=np.float64).tolist(),
        "init_prior_upper": np.asarray(init_prior.upper, dtype=np.float64).tolist(),
    }


def build_single_device_scorer(args, device: torch.device, preloaded_problem: Optional[LoadedProblem] = None,
                               quiet: bool = False, gpu_id_override: Optional[int] = None) -> Tuple[LoadedProblem, MBHBUNetScorer]:
    scorer_real_dtype = parse_torch_real_dtype(args.scorer_real_dtype)
    # Heterodyne coefficients are safest in float64.
    if scorer_real_dtype != torch.float64:
        if not quiet:
            print("[warn] promoting scorer dtype to float64 for heterodyne stability.", flush=True)
        scorer_real_dtype = torch.float64
    scorer_complex_dtype = torch_complex_dtype_from_real(scorer_real_dtype)
    scorer_real_np_dtype = numpy_real_dtype_from_torch(scorer_real_dtype)
    scorer_complex_np_dtype = numpy_complex_dtype_from_torch(scorer_real_dtype)
    unet_dtype = parse_torch_unet_dtype(args.unet_dtype)
    if device.type == "cuda":
        local_gpu_id = int(device.index if device.index is not None else 0)
    else:
        local_gpu_id = None
    if gpu_id_override is not None:
        local_gpu_id = int(gpu_id_override)

    use_gpu_waveform_arrays = bool(args.use_gpu_waveform and device.type == "cuda" and cp is not None)
    if (not quiet) and args.use_gpu_waveform and cp is None:
        print("[warn] --use-gpu-waveform requested but cupy unavailable; response arrays on CPU.", flush=True)

    problem = preloaded_problem or extract_problem_from_loaded(load_file(args.data_file))
    if int(args.score_stride) < 1:
        raise RuntimeError("--score-stride must be >= 1")
    score_mask_requested = (problem.frequency >= args.score_f_min) & (problem.frequency <= args.score_f_max)
    proc_mask_requested = (problem.frequency >= args.proc_f_min) & (problem.frequency <= args.proc_f_max)
    if not np.any(score_mask_requested):
        raise RuntimeError("No frequencies remain after score-band mask.")
    if not np.any(proc_mask_requested):
        raise RuntimeError("No frequencies remain after proc-band mask.")
    if np.any(proc_mask_requested & ~score_mask_requested):
        raise RuntimeError("Processing band must be contained inside score band.")
    score_idx_full = np.where(score_mask_requested)[0]
    score_idx = score_idx_full[::int(args.score_stride)]
    score_mask_global = np.zeros_like(score_mask_requested, dtype=bool)
    score_mask_global[score_idx] = True
    score_frequency = problem.frequency[score_mask_global]

    proc_idx_full = np.where(proc_mask_requested)[0]
    proc_frequency_full = problem.frequency[proc_mask_requested]
    proc_positions = np.where((score_idx >= proc_idx_full[0]) & (score_idx <= proc_idx_full[-1]))[0]
    if proc_positions.size == 0:
        raise RuntimeError("No strided score points fall inside proc band.")
    proc_start_in_score = int(proc_positions[0])
    proc_end_in_score = int(proc_positions[-1]) + 1
    proc_idx_scored = score_idx[proc_start_in_score:proc_end_in_score]
    proc_keep_idx_in_proc = (proc_idx_scored - proc_idx_full[0]).astype(np.int64, copy=False)
    if not np.array_equal(score_idx, proc_idx_full):
        raise RuntimeError(
            "Fast dense-correction mode expects score band and proc band to be identical with --score-stride 1. "
            "Set --score-f-min/--proc-f-min and --score-f-max/--proc-f-max equal, and use --score-stride 1."
        )

    response_factory = MBHBResponseFactory(
        waveform_class_spec=args.waveform_class,
        response_class_spec=args.response_class,
        orbit_object_spec=args.orbit_object,
        orbit_class_spec=args.orbit_class,
        orbit_dir=args.orbit_dir or None,
        waveform_mode=args.waveform_mode,
        response_extra_json=args.response_extra_json,
        use_gpu_waveform=args.use_gpu_waveform,
    )
    if cp is not None and local_gpu_id is not None and use_gpu_waveform_arrays:
        with cp.cuda.Device(local_gpu_id):
            response_generator = response_factory.build()
    else:
        response_generator = response_factory.build()
    orbit_obj = response_factory.orbit_obj
    response_call_kwargs = dict(problem.response_kwargs)
    response_call_kwargs["drop_T"] = True

    template_model = MBHBDirectFrequencyModel(
        response_generator=response_generator,
        frequency_score=score_frequency,
        frequency_proc_full=proc_frequency_full,
        response_kwargs=response_call_kwargs,
        use_gpu_arrays=use_gpu_waveform_arrays,
        real_dtype=scorer_real_np_dtype,
        complex_dtype=scorer_complex_np_dtype,
        template_nonfinite_policy=args.template_nonfinite_policy,
        response_batch_size=args.response_batch_size,
        gpu_id=local_gpu_id,
        timing=args.timing,
        timing_every=args.timing_every,
        timing_tag=f"template-gpu{local_gpu_id if local_gpu_id is not None else 'cpu'}",
    )
    predictor = GBUNetBatchPredictor(
        ckpt_path=args.unet_ckpt,
        device=device,
        infer_batch_size_windows=args.infer_batch_size_windows,
        win_len=args.win_len,
        crop_percent=args.crop_percent,
        model_dtype=unet_dtype,
        timing=args.timing,
        timing_every=args.timing_every,
        timing_tag=f"unet-gpu{local_gpu_id if local_gpu_id is not None else 'cpu'}",
    )
    if not quiet:
        print(
            f"[info] U-Net layout={predictor.layout} ({predictor.layout_description}); device={device}",
            flush=True,
        )
    if proc_frequency_full.size < predictor.win_len:
        raise RuntimeError(f"Processing band length {proc_frequency_full.size} < win_len={predictor.win_len}")

    if problem.diag_psd_A is None or problem.diag_psd_E is None:
        if orbit_obj is None:
            raise RuntimeError("Diagonal PSD not found in pkl and no orbit object available to rebuild it.")
        problem.diag_psd_A, problem.diag_psd_E = reconstruct_ae_noise_from_orbit(
            frequency=problem.frequency,
            response_kwargs=response_call_kwargs,
            orbit_obj=orbit_obj,
            psd_class_spec=args.noise_psd_class,
            mosa_labels_spec=args.mosa_labels,
        )
        if not quiet:
            print("[info] Rebuilt diagonal AE PSD from Orbit + TDIPSDs.", flush=True)
    psd_A_score = problem.diag_psd_A[score_mask_global]
    psd_E_score = problem.diag_psd_E[score_mask_global]
    df_band = float(np.median(np.diff(score_frequency)))

    spline_basis = None
    if str(args.covariance_model).lower() == "inst-mult":
        spline_basis = SplineBasis(score_frequency, int(args.spline_nknots), device=device,
                                   real_dtype=scorer_real_dtype, kind=args.spline_kind)
    likelihood = FastCovSplineHeterodyneLikelihood(
        template_model=template_model,
        frequency_score=score_frequency,
        data_A_score=problem.data_A[score_mask_global],
        data_E_score=problem.data_E[score_mask_global],
        psd_A_score=psd_A_score,
        psd_E_score=psd_E_score,
        df=df_band,
        base_theta=problem.theta_ref,
        spline_basis=spline_basis,
        covariance_model=args.covariance_model,
        num_het_frequency=int(args.het_num_frequency),
        min_h0_abs=float(args.het_min_h0_abs),
        device=device,
        real_dtype=scorer_real_dtype,
        complex_dtype=scorer_complex_dtype,
        include_logdet=not bool(args.no_logdet),
        timing=args.timing,
        timing_every=args.timing_every,
        timing_tag=f"covspline-heterodyne-gpu{local_gpu_id if local_gpu_id is not None else 'cpu'}",
    )
    if not quiet:
        if spline_basis is None:
            print("[info] Using fixed-PSD heterodyned likelihood with dense U-Net correction.", flush=True)
        else:
            print(
                f"[info] Using covariance-spline heterodyned likelihood: knots={args.spline_nknots}, "
                f"kind={spline_basis.kind}.",
                flush=True,
            )

    scorer = MBHBUNetScorer(
        problem=problem,
        template_model=template_model,
        predictor=predictor,
        likelihood=likelihood,
        score_mask_global=score_mask_global,
        proc_start_in_score=proc_start_in_score,
        proc_end_in_score=proc_end_in_score,
        proc_mask_global_full=proc_mask_requested,
        proc_keep_idx_in_proc=proc_keep_idx_in_proc,
        device=device,
        nknots=int(args.spline_nknots),
        gb_subtract_scale=float(args.gb_subtract_scale),
        real_dtype=scorer_real_dtype,
        complex_dtype=scorer_complex_dtype,
        unet_update_every=int(args.unet_update_every),
        unet_freeze_after_step=int(args.unet_freeze_after_step),
        timing=args.timing,
        timing_every=args.timing_every,
        timing_tag=f"scorer-gpu{local_gpu_id if local_gpu_id is not None else 'cpu'}",
    )
    return problem, scorer


def _gpu_worker_main(gpu_id: int, args_dict: Dict[str, Any], task_queue, result_queue):
    try:
        args = SimpleNamespace(**args_dict)
        if int(getattr(args, "torch_num_threads", 0)) > 0:
            torch.set_num_threads(int(getattr(args, "torch_num_threads", 0)))
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        _problem, scorer = build_single_device_scorer(args, device=device, preloaded_problem=None, quiet=True, gpu_id_override=gpu_id)
        result_queue.put({
            "status": "ready",
            "gpu_id": gpu_id,
            "unet_layout": scorer.predictor.layout,
            "unet_layout_description": scorer.predictor.layout_description,
        })
        while True:
            msg = task_queue.get()
            if msg is None or msg.get("cmd") == "stop":
                break
            try:
                if hasattr(scorer, "set_mcmc_step"):
                    scorer.set_mcmc_step(msg.get("mcmc_step", None))
                walker_indices = msg.get("walker_indices", None)
                if walker_indices is not None:
                    walker_indices = np.asarray(walker_indices, dtype=np.int64)
                scores = scorer.score_batch(np.asarray(msg["theta"], dtype=np.float64), walker_indices=walker_indices)
                result_queue.put({"status": "ok", "task_id": msg["task_id"], "gpu_id": gpu_id,
                                  "scores": np.asarray(scores, dtype=np.float64)})
            except Exception as e:
                result_queue.put({"status": "error", "task_id": msg.get("task_id"), "gpu_id": gpu_id,
                                  "error": repr(e), "traceback": traceback.format_exc()})
    except Exception as e:
        result_queue.put({"status": "fatal", "gpu_id": gpu_id, "error": repr(e), "traceback": traceback.format_exc()})


class DualGPUScorerManager:
    def __init__(self, args, gpu_ids: Sequence[int]):
        self.gpu_ids = list(gpu_ids)[:2]
        if len(self.gpu_ids) < 2:
            raise ValueError("DualGPUScorerManager requires at least two gpu ids")
        self.ctx = mp.get_context("spawn")
        self.task_queues = []
        self.result_queues = []
        self.procs = []
        self.task_counter = 0
        self._mcmc_step_index = None
        self.timing = bool(getattr(args, "timing", False))
        self.timing_every = max(1, int(getattr(args, "timing_every", 1)))
        self._call_count = 0
        args_dict = dict(vars(args))
        for gid in self.gpu_ids:
            tq = self.ctx.Queue()
            rq = self.ctx.Queue()
            p = self.ctx.Process(target=_gpu_worker_main, args=(gid, args_dict, tq, rq), daemon=True)
            p.start()
            self.task_queues.append(tq); self.result_queues.append(rq); self.procs.append(p)
        for rq, gid in zip(self.result_queues, self.gpu_ids):
            msg = rq.get()
            if msg.get("status") != "ready":
                raise RuntimeError(f"GPU worker {gid} failed during startup: {msg}")
            layout = msg.get("unet_layout", "unknown")
            description = msg.get("unet_layout_description", "unknown")
            print(f"[info] GPU {gid} U-Net layout={layout} ({description}).", flush=True)

    def close(self):
        for tq in self.task_queues:
            try:
                tq.put({"cmd": "stop"})
            except Exception:
                pass
        for p in self.procs:
            try:
                p.join(timeout=5)
            except Exception:
                pass
            if p.is_alive():
                try:
                    p.terminate()
                except Exception:
                    pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def set_mcmc_step(self, step_index: Optional[int]) -> None:
        self._mcmc_step_index = None if step_index is None else int(step_index)

    def score_batch(self, theta_batch: np.ndarray, walker_indices: Optional[np.ndarray] = None) -> np.ndarray:
        theta_batch = np.asarray(theta_batch, dtype=np.float64)
        if theta_batch.ndim == 1:
            theta_batch = theta_batch[None, :]
        n = theta_batch.shape[0]
        if n == 0:
            return np.empty((0,), dtype=np.float64)
        if walker_indices is not None:
            walker_indices = np.asarray(walker_indices, dtype=np.int64).reshape(-1)
            if walker_indices.shape[0] != n:
                raise ValueError("walker_indices length does not match theta batch size")
        self._call_count += 1
        t0 = time.perf_counter()

        # When walker IDs are known, route each walker to a stable GPU so its
        # per-walker U-Net cache stays local to the same worker.  Without walker
        # IDs, split by position and do not enable scorer-side cache reuse.
        if walker_indices is not None:
            route = ((walker_indices // 2) % 2).astype(np.int64, copy=False)
            pos_chunks = [np.where(route == idx)[0] for idx in range(2)]
        else:
            if n == 1:
                pos_chunks = [np.arange(n), np.empty((0,), dtype=np.int64)]
            else:
                n0 = (n + 1) // 2
                pos_chunks = [np.arange(0, n0), np.arange(n0, n)]

        chunks = [theta_batch[pos] for pos in pos_chunks]
        idx_chunks = [None if walker_indices is None else walker_indices[pos] for pos in pos_chunks]
        out_parts = [None, None]
        for idx, chunk in enumerate(chunks):
            if chunk.shape[0] == 0:
                continue
            self.task_counter += 1
            self.task_queues[idx].put({
                "task_id": self.task_counter,
                "theta": chunk,
                "walker_indices": idx_chunks[idx],
                "mcmc_step": self._mcmc_step_index,
            })
        for idx, chunk in enumerate(chunks):
            if chunk.shape[0] == 0:
                continue
            msg = self.result_queues[idx].get()
            if msg.get("status") != "ok":
                raise RuntimeError(f"GPU worker {msg.get('gpu_id')} failed: {msg.get('error')}\n{msg.get('traceback','')}")
            out_parts[idx] = np.asarray(msg["scores"], dtype=np.float64)
        out = np.empty((n,), dtype=np.float64)
        for idx, part in enumerate(out_parts):
            if part is not None:
                out[pos_chunks[idx]] = part
        timing_print(self.timing and (self._call_count % self.timing_every == 0), "dual-manager",
                     f"call={self._call_count} n={n} walker_indexed={walker_indices is not None} total={fmt_seconds(time.perf_counter()-t0)}")
        return out

# ======================================================================================
# MCMC backend
# ======================================================================================


def atomic_savez(path: str, **arrays) -> None:
    tmp = path + ".tmp"
    np.savez(tmp, **arrays)
    if not tmp.endswith(".npz"):
        tmp_npz = tmp + ".npz"
    else:
        tmp_npz = tmp
    os.replace(tmp_npz, path)


def should_write_checkpoint(args, step_in_run: int) -> bool:
    every = int(getattr(args, "checkpoint_every", 0))
    return every > 0 and step_in_run > 0 and (step_in_run % every == 0)


def save_checkpoint(path: str, backend: str, args, completed_steps: int, chain=None, log_like=None, log_prob=None, last_coords=None):
    resume_completed = int(getattr(args, "resume_completed_steps_runtime", 0) or 0)
    payload = {
        "backend": np.array(backend),
        # Number of MCMC samples/steps stored in this checkpoint's chain array.
        # When --resume-from is used, this is the number of NEW steps in the
        # current continuation run, not the old+new total.
        "completed_steps": np.array(int(completed_steps)),
        "resume_completed_steps": np.array(resume_completed),
        "total_completed_steps": np.array(resume_completed + int(completed_steps)),
        "ndim": np.array(int(args.ndim_runtime)),
        "ntemps": np.array(int(args.ntemps)),
        "nwalkers": np.array(int(args.nwalkers)),
        "thin_by": np.array(int(args.thin_by)),
    }
    if getattr(args, "resume_from_runtime", ""):
        payload["resume_from"] = np.array(str(args.resume_from_runtime))
        payload["resume_backend"] = np.array(str(getattr(args, "resume_backend_runtime", "unknown")))
    if hasattr(args, "parameter_names_runtime"):
        payload["parameter_names"] = np.asarray(args.parameter_names_runtime)
    if chain is not None:
        payload["chain"] = np.asarray(chain)
    if log_like is not None:
        payload["log_like"] = np.asarray(log_like)
    if log_prob is not None:
        payload["log_prob"] = np.asarray(log_prob)
    if last_coords is not None:
        payload["last_coords"] = np.asarray(last_coords)
    atomic_savez(path, **payload)


def _checkpoint_scalar(ckpt, key: str, default=None):
    """Read a scalar metadata value from an npz checkpoint robustly."""
    if key not in ckpt.files:
        return default
    value = ckpt[key]
    try:
        value = value.item()
    except Exception:
        pass
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value


def _checkpoint_parameter_names(ckpt) -> Optional[List[str]]:
    if "parameter_names" not in ckpt.files:
        return None
    arr = np.asarray(ckpt["parameter_names"])
    try:
        return [str(x) for x in arr.tolist()]
    except Exception:
        return None


def _extract_last_coords_from_checkpoint(ckpt) -> Tuple[np.ndarray, str]:
    """Return emcee walker coordinates from either last_coords or chain."""
    if "last_coords" in ckpt.files:
        return np.asarray(ckpt["last_coords"], dtype=np.float64), "last_coords"
    if "chain" not in ckpt.files:
        raise KeyError("Checkpoint has neither 'last_coords' nor 'chain'; cannot resume.")
    chain = np.asarray(ckpt["chain"], dtype=np.float64)
    if chain.ndim != 3 or chain.shape[0] < 1:
        raise ValueError(f"Cannot infer emcee last coords from chain shape {chain.shape}.")
    return chain[-1, :, :], "chain[-1, :, :]"


def load_resume_checkpoint(path: str, prior: JointMBHBSplinePrior, nwalkers: int, args) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load and validate initial coordinates for continuing an MCMC run.

    This is a practical resume: it restores the last walker coordinates from an
    old checkpoint and starts a new sampler from those coordinates.  It does not
    restore the random-number-generator state or sampler internals, so the future
    random trajectory will not be bit-for-bit identical to an uninterrupted run.
    """
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        raise FileNotFoundError(f"--resume-from checkpoint does not exist: {path}")
    ndim = int(prior.ndim)
    with np.load(path, allow_pickle=True) as ckpt:
        coords, source = _extract_last_coords_from_checkpoint(ckpt)
        old_backend = str(_checkpoint_scalar(ckpt, "backend", "unknown"))
        old_ndim = int(_checkpoint_scalar(ckpt, "ndim", -1))
        old_ntemps = int(_checkpoint_scalar(ckpt, "ntemps", -1))
        old_nwalkers = int(_checkpoint_scalar(ckpt, "nwalkers", -1))
        old_thin_by = int(_checkpoint_scalar(ckpt, "thin_by", -1))
        old_completed = int(_checkpoint_scalar(ckpt, "completed_steps", 0))
        old_total_completed = int(_checkpoint_scalar(ckpt, "total_completed_steps", old_completed))
        old_parameter_names = _checkpoint_parameter_names(ckpt)

    expected_shape = (int(nwalkers), ndim)
    if coords.shape != expected_shape:
        raise ValueError(
            f"Resume coordinate shape mismatch: checkpoint gives {coords.shape}, expected {expected_shape}. "
            "Keep --nwalkers, --covariance-model, and --spline-nknots consistent with the old run."
        )
    if old_backend != "unknown" and old_backend != "emcee":
        raise ValueError(f"Resume backend mismatch: checkpoint backend={old_backend}, current backend=emcee.")
    if old_ndim > 0 and old_ndim != ndim:
        raise ValueError(f"Resume ndim mismatch: checkpoint ndim={old_ndim}, current ndim={ndim}.")
    if old_ntemps > 0 and old_ntemps != 1:
        raise ValueError(f"Resume ntemps mismatch: checkpoint ntemps={old_ntemps}, current ntemps=1.")
    if old_nwalkers > 0 and old_nwalkers != int(nwalkers):
        raise ValueError(f"Resume nwalkers mismatch: checkpoint nwalkers={old_nwalkers}, current nwalkers={nwalkers}.")
    current_names = getattr(args, "parameter_names_runtime", None)
    if old_parameter_names is not None and current_names is not None:
        current_names = [str(x) for x in list(current_names)]
        if len(old_parameter_names) == len(current_names) and old_parameter_names != current_names:
            raise ValueError(
                "Resume parameter_names mismatch between checkpoint and current run. "
                "This usually means the parameter order changed."
            )
    if not np.all(np.isfinite(coords)):
        raise ValueError("Resume coordinates contain NaN/Inf values.")
    lp = prior.logpdf(coords.reshape(-1, ndim))
    if not np.all(np.isfinite(lp)):
        bad = int(np.count_nonzero(~np.isfinite(lp)))
        raise ValueError(
            f"Resume coordinates are outside the current prior for {bad}/{lp.size} walkers. "
            "Use the same --prior-json / covariance settings as the old run."
        )
    info = {
        "enabled": True,
        "path": path,
        "backend": old_backend,
        "source": source,
        "completed_steps": old_total_completed,
        "checkpoint_completed_steps": old_completed,
        "thin_by": old_thin_by,
        "shape": list(coords.shape),
    }
    print(f"[info] Resuming MCMC from checkpoint: {path}", flush=True)
    print(f"[info] Loaded resume coordinates from {source}; shape={coords.shape}; previous_total_steps={old_total_completed}", flush=True)
    return coords, info


class EmceeBackend:
    def run(self, scorer, prior: JointMBHBSplinePrior, init_mbhb_prior: BoxPrior, args, rng: np.random.Generator):
        ndim = prior.ndim
        args.ndim_runtime = ndim
        args.ntemps = 1
        checkpoint_path = args.checkpoint_file or os.path.join(args.outdir, "mcmc_checkpoint.npz")
        nwalkers = int(args.nwalkers)
        current_step = {"n": 1}
        resume_info: Dict[str, Any] = {"enabled": False, "path": "", "completed_steps": 0}
        args.resume_from_runtime = str(getattr(args, "resume_from", "") or "")
        args.resume_backend_runtime = ""
        args.resume_completed_steps_runtime = 0

        import emcee
        if args.resume_from_runtime:
            coords, resume_info = load_resume_checkpoint(args.resume_from_runtime, prior, nwalkers, args)
            args.resume_backend_runtime = str(resume_info.get("backend", "unknown"))
            args.resume_completed_steps_runtime = int(resume_info.get("completed_steps", 0) or 0)
        else:
            coords = prior.sample((nwalkers,), rng=rng, mbhb_prior=init_mbhb_prior)
        resume_step_offset = int(getattr(args, "resume_completed_steps_runtime", 0) or 0)
        track_walker_indices = int(args.unet_update_every) > 1 or int(args.unet_freeze_after_step) > 0
        even_walker_indices = np.arange(0, nwalkers, 2, dtype=np.int64)
        odd_walker_indices = np.arange(1, nwalkers, 2, dtype=np.int64)
        split_call_state = {"next_split": 0}

        def infer_walker_indices(batch_len: int) -> Optional[np.ndarray]:
            if not track_walker_indices:
                return None
            if batch_len == nwalkers:
                split_call_state["next_split"] = 0
                return np.arange(nwalkers, dtype=np.int64)
            split = split_call_state["next_split"] % 2
            split_call_state["next_split"] += 1
            idx = even_walker_indices if split == 0 else odd_walker_indices
            if batch_len == idx.shape[0]:
                return idx
            return None

        def log_prob_batch(thetas):
            thetas = np.asarray(thetas, dtype=np.float64)
            walker_indices = infer_walker_indices(len(thetas))
            lp = prior.logpdf(thetas)
            out = np.full(lp.shape, -np.inf, dtype=np.float64)
            good = np.isfinite(lp)
            if np.any(good):
                if hasattr(scorer, "set_mcmc_step"):
                    scorer.set_mcmc_step(current_step["n"])
                good_walker_indices = None if walker_indices is None else walker_indices[good]
                ll = scorer.score_batch(thetas[good], walker_indices=good_walker_indices)
                out[good] = lp[good] + ll
            return out

        if track_walker_indices:
            msg = f"[info] emcee per-walker U-Net cache active: update_every={int(args.unet_update_every)}"
            if int(args.unet_freeze_after_step) > 0:
                msg += f", freeze_after_step={int(args.unet_freeze_after_step)}"
            msg += "; using fixed even/odd StretchMove split."
            print(msg, flush=True)
        sampler = emcee.EnsembleSampler(
            nwalkers,
            ndim,
            log_prob_batch,
            vectorize=True,
            moves=emcee.moves.StretchMove(a=float(args.emcee_stretch_a), randomize_split=not track_walker_indices),
        )
        print(f"[info] Starting emcee MCMC: nsteps={args.nsteps}, nwalkers={nwalkers}, ndim={ndim}, resume_offset={resume_step_offset}", flush=True)
        t0 = time.time()
        last_coords = np.asarray(coords, dtype=np.float64)
        progress_bar = tqdm(total=int(args.nsteps), desc="mcmc", unit="step", dynamic_ncols=True,
                            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")
        try:
            step_idx = 0
            while step_idx < int(args.nsteps):
                current_step["n"] = resume_step_offset + step_idx + 1
                if hasattr(scorer, "set_mcmc_step"):
                    scorer.set_mcmc_step(current_step["n"])
                n_block = min(max(1, int(args.unet_update_every)), int(args.nsteps) - step_idx)
                freeze_after = int(args.unet_freeze_after_step)
                if freeze_after > 0:
                    next_abs_step = resume_step_offset + step_idx + 1
                    if next_abs_step <= freeze_after:
                        n_block = min(n_block, freeze_after - next_abs_step + 1)
                for state in sampler.sample(last_coords, iterations=n_block, progress=False, skip_initial_state_check=True):
                    step_idx += 1
                    progress_bar.update(1)
                    last_coords = np.asarray(state.coords, dtype=np.float64)
                    if should_write_checkpoint(args, step_idx):
                        save_checkpoint(checkpoint_path, "emcee", args, sampler.get_chain().shape[0],
                                        chain=sampler.get_chain(flat=False), log_prob=sampler.get_log_prob(flat=False),
                                        last_coords=last_coords)
        except KeyboardInterrupt:
            if sampler.get_chain().shape[0] > 0:
                save_checkpoint(checkpoint_path, "emcee", args, sampler.get_chain().shape[0],
                                chain=sampler.get_chain(flat=False), log_prob=sampler.get_log_prob(flat=False),
                                last_coords=last_coords)
                print(f"[info] Saved interrupt checkpoint to {checkpoint_path}", flush=True)
            raise
        finally:
            progress_bar.close()
        dt = time.time() - t0
        chain = sampler.get_chain(flat=False)
        log_prob = sampler.get_log_prob(flat=False)
        save_checkpoint(checkpoint_path, "emcee", args, chain.shape[0], chain=chain, log_prob=log_prob, last_coords=last_coords)
        return {"backend": "emcee", "runtime_sec": dt, "sampler": sampler,
                "chain": chain, "log_prob": log_prob, "completed_steps": int(chain.shape[0]),
                "total_completed_steps": int(resume_step_offset + chain.shape[0]),
                "checkpoint_file": checkpoint_path, "resume_info": resume_info}


# ======================================================================================
# Diagnostics and CLI
# ======================================================================================

def extend_theta_ref(theta_ref: np.ndarray, nknots: int, covariance_model: str = "inst-fixed") -> np.ndarray:
    theta = np.asarray(theta_ref, dtype=np.float64).copy()
    if str(covariance_model).lower() == "inst-fixed":
        return theta
    return np.concatenate([theta, np.zeros(2 * int(nknots), dtype=np.float64)])


def run_sanity(scorer: MBHBUNetScorer, theta_ref_full: np.ndarray) -> Dict[str, Any]:
    out = scorer.score_batch(theta_ref_full[None, :], return_components=True, return_debug=True, force_unet_refresh=True)
    pred = out.get("pred_gb_power_proc")
    return {
        "score_before_unet": float(out["score_before"][0]),
        "score_after_unet": float(out["score_after"][0]),
        "pred_gb_power_proc": None if pred is None else float(np.asarray(pred).reshape(-1)[0]),
        "nan_debug": out.get("nan_debug", {}),
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MBHB + U-Net covariance-spline emcee sampler")
    p.add_argument("--mode", choices=["sanity", "ptmcmc"], default="ptmcmc")
    p.add_argument("--data-file", required=True)
    p.add_argument("--outdir", default="./mbhb_unet_fixedpsd_out")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--waveform-class", default="Triangle_BBH.Waveform:BBHxWaveformGenerator")
    p.add_argument("--response-class", default="Triangle_BBH.Response:BBHxFDTDIResponseGenerator")
    p.add_argument("--orbit-object", default=None)
    p.add_argument("--orbit-class", default="Triangle.Orbit:Orbit")
    p.add_argument("--orbit-dir", default=DEFAULT_ORBIT_DIR)
    p.add_argument("--waveform-mode", default="primary")
    p.add_argument("--response-extra-json", default="{}")
    p.add_argument("--use-gpu-waveform", action="store_true")
    p.add_argument("--template-nonfinite-policy", choices=["zero", "error"], default="zero")
    p.add_argument("--response-batch-size", type=int, default=64)

    p.add_argument("--score-f-min", type=float, default=1e-5)
    p.add_argument("--score-f-max", type=float, default=0.01)
    p.add_argument("--proc-f-min", type=float, default=1e-4)
    p.add_argument("--proc-f-max", type=float, default=0.01)
    p.add_argument("--score-stride", type=int, default=1)
    p.add_argument("--gb-subtract-scale", type=float, default=1.0)
    p.add_argument("--het-num-frequency", type=int, default=256)
    p.add_argument("--het-min-h0-abs", type=float, default=1e-25)
    p.add_argument("--no-logdet", action="store_true", help="Disable the PSD log-determinant term.")

    p.add_argument("--unet-ckpt", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch-num-threads", type=int, default=0,
                   help="Set torch intra-op CPU threads via torch.set_num_threads; 0 leaves PyTorch default.")
    p.add_argument("--gpu-ids", default="", help="Comma-separated GPU ids for dual-GPU scoring, e.g. '0,1'.")
    p.add_argument("--infer-batch-size-windows", type=int, default=512)
    p.add_argument("--win-len", type=int, default=512)
    p.add_argument("--crop-percent", type=float, default=0.1)
    p.add_argument("--unet-dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--unet-update-every", type=int, default=15)
    p.add_argument("--unet-freeze-after-step", type=int, default=20000,
                   help="If positive, update the per-walker U-Net cache with --unet-update-every through this absolute MCMC step, then keep the cached subtraction fixed.")
    p.add_argument("--scorer-real-dtype", choices=["float32", "float64"], default="float64")

    p.add_argument("--noise-psd-class", default="Triangle.Noise:TDIPSDs")
    p.add_argument("--mosa-labels", default="Triangle.Constants:MOSA_labels")

    p.add_argument("--covariance-model", choices=["inst-fixed", "inst-mult"], default="inst-fixed",
                   help="inst-fixed samples only the 11 MBHB parameters; inst-mult also samples A/E multiplicative PSD spline coefficients.")
    p.add_argument("--spline-nknots", type=int, default=8)
    p.add_argument("--spline-kind", choices=["linear", "cubic"], default="cubic")
    p.add_argument("--spline-y-bound", type=float, default=0.15)
    p.add_argument("--spline-sigma-y", type=float, default=0.05)
    p.add_argument("--spline-sigma-diff", type=float, default=0.05)
    p.add_argument("--init-spline-sigma-y", type=float, default=1e-3)

    p.add_argument("--prior-json", default="")
    p.add_argument("--prior-width-scale", type=float, default=0.5)
    p.add_argument("--init-fraction-of-prior", type=float, default=0.01,
                   help="Width of the truth-local initialization box as a fraction of the MBHB prior width.")

    p.add_argument("--nwalkers", type=int, default=128)
    p.add_argument("--nsteps", type=int, default=5000)
    p.add_argument("--thin-by", type=int, default=1)
    p.add_argument("--emcee-stretch-a", type=float, default=1.7)
    p.add_argument("--checkpoint-file", default="")
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--resume-from", default="",
                   help="Path to an old mcmc_checkpoint.npz. If set, initialize walkers from its last_coords and continue sampling from there.")

    p.add_argument("--timing", dest="timing", action="store_true")
    p.add_argument("--no-timing", dest="timing", action="store_false")
    p.set_defaults(timing=False)
    p.add_argument("--timing-every", type=int, default=32)
    return p


def main():
    args = build_argparser().parse_args()
    args.ntemps = 1
    args.unet_layout = "4ch"
    args.covariance_model = str(args.covariance_model).lower()
    if int(getattr(args, "torch_num_threads", 0)) > 0:
        torch.set_num_threads(int(args.torch_num_threads))
        print(f"[info] torch.set_num_threads({int(args.torch_num_threads)})", flush=True)
    if int(args.unet_update_every) < 1:
        raise RuntimeError("--unet-update-every must be >= 1")
    if int(args.unet_freeze_after_step) < 0:
        raise RuntimeError("--unet-freeze-after-step must be >= 0")
    if args.covariance_model == "inst-mult" and int(args.spline_nknots) < 2:
        raise RuntimeError("--spline-nknots must be >= 2 for --covariance-model inst-mult")
    if int(args.het_num_frequency) < 3:
        raise RuntimeError("--het-num-frequency must be >= 3")
    ensure_dir(args.outdir)
    rng = np.random.default_rng(args.seed)

    obj = load_file(args.data_file)
    problem = extract_problem_from_loaded(obj)
    print("[info] MBHB parameters extracted from pkl:", flush=True)
    print(json.dumps(mbhb_parameter_summary(problem.theta_ref), indent=2, ensure_ascii=False), flush=True)

    if args.prior_json:
        mbhb_prior = BoxPrior.from_json(args.prior_json)
        print("[info] Using MBHB prior from --prior-json.", flush=True)
    else:
        mbhb_prior = build_default_local_prior(problem.theta_ref, width_scale=args.prior_width_scale)
        print(f"[info] Using default local MBHB prior with width_scale={args.prior_width_scale}.", flush=True)
    init_mbhb_prior = build_init_mbhb_prior(problem.theta_ref, mbhb_prior, args.init_fraction_of_prior)
    init_info = make_init_info(problem.theta_ref, init_mbhb_prior, args.init_fraction_of_prior)
    print("[info] MBHB walker initialization:", flush=True)
    print(json.dumps(init_info, indent=2, ensure_ascii=False), flush=True)

    prior = JointMBHBSplinePrior(
        mbhb_prior=mbhb_prior,
        nknots=int(args.spline_nknots),
        covariance_model=args.covariance_model,
        y_bound=float(args.spline_y_bound),
        sigma_y=float(args.spline_sigma_y),
        sigma_diff=float(args.spline_sigma_diff),
        init_sigma_y=float(args.init_spline_sigma_y),
    )
    args.ndim_runtime = prior.ndim
    args.parameter_names_runtime = prior.parameter_names

    with open(os.path.join(args.outdir, "run_config.json"), "w", encoding="utf-8") as f:
        cfg = vars(args).copy()
        cfg["parameter_names"] = prior.parameter_names
        cfg["init_info"] = init_info
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.outdir, "truth_summary.json"), "w", encoding="utf-8") as f:
        json.dump(mbhb_parameter_summary(problem.theta_ref), f, indent=2, ensure_ascii=False)

    gpu_ids = parse_gpu_ids(args.gpu_ids)
    use_dual_gpu = (args.mode == "ptmcmc" and len(gpu_ids) >= 2 and torch.cuda.is_available())
    if use_dual_gpu:
        print(f"[info] Using dual-GPU scoring on GPUs {gpu_ids[:2]}.", flush=True)
        scorer_obj = DualGPUScorerManager(args, gpu_ids[:2])
        problem_for_modes = problem
    else:
        device = resolve_torch_device(args.device)
        problem_for_modes, scorer_obj = build_single_device_scorer(args, device=device, preloaded_problem=problem, quiet=False)

    try:
        theta_ref_full = extend_theta_ref(problem_for_modes.theta_ref, int(args.spline_nknots), args.covariance_model)
        if args.mode == "sanity":
            if use_dual_gpu:
                local_problem, local_scorer = build_single_device_scorer(
                    args,
                    device=torch.device(f"cuda:{gpu_ids[0]}"),
                    preloaded_problem=problem,
                    quiet=True,
                    gpu_id_override=gpu_ids[0],
                )
                out = run_sanity(local_scorer, extend_theta_ref(local_problem.theta_ref, int(args.spline_nknots), args.covariance_model))
            else:
                out = run_sanity(scorer_obj, theta_ref_full)
            print(json.dumps(out, indent=2, ensure_ascii=False))
            with open(os.path.join(args.outdir, "sanity.json"), "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
            return

        backend = EmceeBackend()
        result = backend.run(scorer=scorer_obj, prior=prior, init_mbhb_prior=init_mbhb_prior, args=args, rng=rng)
        summary = {
            "backend": result.get("backend"),
            "runtime_sec": result.get("runtime_sec"),
            "theta_ref_11d": problem.theta_ref.tolist(),
            "theta_ref_full": theta_ref_full.tolist(),
            "ndim": prior.ndim,
            "covariance_model": args.covariance_model,
            "spline_nknots": int(args.spline_nknots),
            "used_dual_gpu": bool(use_dual_gpu),
            "gpu_ids": gpu_ids[:2] if use_dual_gpu else [],
            "completed_steps": result.get("completed_steps"),
            "total_completed_steps": result.get("total_completed_steps", result.get("completed_steps")),
            "resume_info": result.get("resume_info", {"enabled": False}),
            "checkpoint_file": result.get("checkpoint_file"),
            "unet_update_every": int(args.unet_update_every),
            "unet_freeze_after_step": int(args.unet_freeze_after_step),
            "init_info": init_info,
        }
        with open(os.path.join(args.outdir, "sampler_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        np.savez(os.path.join(args.outdir, "emcee_chain.npz"),
                 chain=result["chain"], log_prob=result["log_prob"], theta_ref_full=theta_ref_full)
        print(f"Saved emcee chain to {os.path.join(args.outdir, 'emcee_chain.npz')}")
    finally:
        if hasattr(scorer_obj, "close"):
            scorer_obj.close()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
