#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_sc_channel_denoising.py - Channel Equalization in Semantic Communication (Section 7.1)

Implements the DMCE-style diffusion CSI denoising + ADJSCC zero-forcing (ZF) equalization
evaluation pipeline from Section 7.1 of the A2SM paper:
1) Load 14-frame RENEW Argos CSI tensors y of shape (B, 16, 14, 52)
   [16 = 2 (Real/Imag) * 8 Antennas, 14 Time frames, 52 Subcarriers].
2) Corrupt y at target SNR_obs to form initial noisy CSI estimate h_hat and denoise it
   using the pretrained A2SM / EDM diffusion model without retraining or fine-tuning to
   obtain denoised CSI h_tilde.
3) Randomly select 1 antenna out of A = 8 and 48 active data subcarriers out of 52, and
   slice T consecutive time frames to map each complex ADJSCC semantic latent symbol z_i
   to its corresponding channel coefficient h_i, h_hat_i, and h_tilde_i.
4) Transmit power-normalized symbols r_i = h_i * z_i + sigma * n_i (Eq. 31), apply ZF
   equalization r_eq_i = r_i / h_tilde_i, decode via ADJSCC decoder, and evaluate PSNR
   and MSSSIM.
"""

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import click
import dnnlib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T
import tqdm
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure, PeakSignalNoiseRatio

from torch_utils import distributed as dist
from torch_utils import save_utils
from training.dataset import renewRfProcessedDataset
from training.sampler import inference_edm_sampler as edm_sampler
from training.sampler import padding_mask_from_original_shape

# Ensure misc/ADJSCC submodule is importable.
_WORKSPACE_DIR = Path(__file__).resolve().parent
_ADJSCC_DIR = _WORKSPACE_DIR / 'misc' / 'ADJSCC'
if str(_ADJSCC_DIR) not in sys.path:
    sys.path.insert(0, str(_ADJSCC_DIR))

from misc.ADJSCC.util_module import (
    Attention_Decoder,
    Attention_Decoder_H,
    Attention_Encoder,
    Attention_Encoder_H,
)

# IEEE 802.11n OFDM subcarrier constants (52 active subcarriers = 48 data + 4 pilots).
PILOT_SUBCARRIER_INDICES_52 = (5, 19, 32, 46)
DATA_SUBCARRIER_INDICES_48 = tuple(i for i in range(52) if i not in PILOT_SUBCARRIER_INDICES_52)

DIFFUSION_TIME_SLOTS = 14
DIFFUSION_SUBCARRIERS = 52
VALID_SUBCARRIERS = 48
DIFFUSION_ANTENNAS = 8
MAX_DIFFUSION_SYMBOLS = DIFFUSION_TIME_SLOTS * VALID_SUBCARRIERS  # 14 * 48 = 672


# ----------------------------------------------------------------------------
# Self-contained SC & ADJSCC Helper Utilities
# ----------------------------------------------------------------------------

def _power2ceil(original: int) -> int:
    return int(2 ** np.ceil(np.log2(original)))


def dB_to_ratio(dB):
    return 10.0 ** (dB / 10.0)


def ratio_to_dB(ratio):
    if isinstance(ratio, torch.Tensor):
        ratio = ratio.item()
    if ratio <= 0:
        return -100.0
    return float(10.0 * np.log10(ratio))


def cal_SNR(predict: torch.Tensor, truth: torch.Tensor, complex_axis: Optional[int] = None) -> torch.Tensor:
    """Compute linear SNR ratio ||truth||_2^2 / ||predict - truth||_2^2 (Eq. 27)."""
    if complex_axis is not None:
        assert not predict.is_complex() and not truth.is_complex(), (
            "'complex_axis' is given while dtype is already complex!"
        )
        if complex_axis >= 0:
            complex_axis += 1

        predict_split = torch.chunk(predict, 2, dim=complex_axis)
        truth_split = torch.chunk(truth, 2, dim=complex_axis)

        predict = predict_split[0] + 1j * predict_split[1]
        truth = truth_split[0] + 1j * truth_split[1]

    axis_list = [i for i in range(1, len(predict.shape))]
    ps = torch.sum(torch.abs(truth) ** 2, dim=axis_list)
    pn = torch.sum(torch.abs(predict - truth) ** 2, dim=axis_list)
    pn = torch.clamp(pn, min=1e-12)
    ratio = ps / pn
    return torch.nan_to_num(ratio, nan=1.0, posinf=1e12, neginf=1.0)


def pad_collate_fn(img: torch.Tensor, label: Optional[torch.Tensor] = None):
    """Pad trailing spatial dimensions (H, W) of (N, C, H, W) tensor to powers of two."""
    h, w = img.shape[-2], img.shape[-1]
    target_h = _power2ceil(h)
    target_w = _power2ceil(w)
    pad_h = target_h - h
    pad_w = target_w - w

    original_shape = torch.tensor(img.shape[1:], dtype=torch.long, device=img.device)
    original_shape = original_shape.unsqueeze(0).expand(img.shape[0], -1)

    if pad_h > 0 or pad_w > 0:
        pad_width = (0, pad_w, 0, pad_h)
        img = F.pad(img, pad_width, mode='constant', value=0)
        if label is not None and img.shape == label.shape:
            label = F.pad(label, pad_width, mode='constant', value=0)

    return img, label, original_shape


def _load_adjscc_config(config_path_or_dict: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Load an ADJSCC JSON/YAML configuration file or return a copy of the given dict."""
    if isinstance(config_path_or_dict, dict):
        return dict(config_path_or_dict)

    path = Path(config_path_or_dict)
    if not path.exists():
        raise FileNotFoundError(f"ADJSCC config file not found: {path}")

    ext = path.suffix.lower()
    if ext == '.json':
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    elif ext in ('.yaml', '.yml'):
        try:
            import yaml
            with open(path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except ImportError:
            raise ImportError("PyYAML is required to parse YAML config files. Install via 'pip install pyyaml'.")
    else:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            import yaml
            with open(path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}


def find_adjscc_checkpoint(
    adjscc_config: Dict[str, Any],
    explicit_path: Optional[Union[str, Path]] = None,
    config_file_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Resolve the ADJSCC checkpoint (.pt) path from explicit path, config, or model_dir."""
    if explicit_path is not None and str(explicit_path).strip() not in ('', 'None', 'null'):
        cand = Path(explicit_path)
        if cand.exists():
            return cand.resolve()
        cand_cwd = (Path.cwd() / explicit_path).resolve()
        if cand_cwd.exists():
            return cand_cwd

    cfg_model_path = adjscc_config.get('load_model_path', adjscc_config.get('model_path', None))
    if cfg_model_path is not None and str(cfg_model_path).strip() not in ('', 'None', 'null'):
        cand = Path(cfg_model_path)
        if cand.exists():
            return cand.resolve()
        cand_cwd = (Path.cwd() / cfg_model_path).resolve()
        if cand_cwd.exists():
            return cand_cwd
        if config_file_path is not None:
            cand_cfg = (Path(config_file_path).resolve().parent / cfg_model_path).resolve()
            if cand_cfg.exists():
                return cand_cfg

    model_dir_str = adjscc_config.get('model_dir', 'misc/ADJSCC/model/')
    dir_candidates = [
        Path(model_dir_str),
        Path.cwd() / model_dir_str,
    ]
    if config_file_path is not None:
        cfg_dir = Path(config_file_path).resolve().parent
        dir_candidates.append(cfg_dir / model_dir_str)
        dir_candidates.append(cfg_dir / "model")

    valid_dir = None
    for d in dir_candidates:
        if d.is_dir():
            valid_dir = d.resolve()
            break

    if valid_dir is None:
        return None

    channel_type = str(adjscc_config.get('channel_type', '*')).lower().strip()
    tcn = adjscc_config.get('transmit_channel_num', adjscc_config.get('tcn', '*'))
    snr_low_train = adjscc_config.get('snr_low_train', None)
    snr_up_train = adjscc_config.get('snr_up_train', None)
    snr_low_eval = adjscc_config.get('snr_low_eval', None)
    snr_up_eval = adjscc_config.get('snr_up_eval', None)
    bs = adjscc_config.get('batch_size', None)
    lr = adjscc_config.get('learning_rate', None)

    glob_patterns = []
    if snr_low_train is not None and snr_up_train is not None and bs is not None and lr is not None:
        glob_patterns.append(f"*_{channel_type}_tcn{tcn}_snrdb{snr_low_train}to{snr_up_train}_bs{bs}_lr{lr}.pt")
        glob_patterns.append(f"*_tcn{tcn}_snrdb{snr_low_train}to{snr_up_train}_bs{bs}_lr{lr}.pt")
    if snr_low_eval is not None and snr_up_eval is not None and bs is not None and lr is not None:
        glob_patterns.append(f"*_{channel_type}_tcn{tcn}_snrdb{snr_low_eval}to{snr_up_eval}_bs{bs}_lr{lr}.pt")
    glob_patterns.append(f"*_{channel_type}_tcn{tcn}*.pt")
    glob_patterns.append(f"*tcn{tcn}*.pt")
    glob_patterns.append("*.pt")

    for pat in glob_patterns:
        matched = sorted(list(valid_dir.glob(pat)))
        if matched:
            return matched[0].resolve()

    return None


def load_adjscc_models(
    adjscc_config_path: str,
    explicit_model_path: Optional[str] = None,
    device: torch.device = torch.device('cuda'),
) -> Tuple[torch.nn.Module, torch.nn.Module, Dict[str, Any], int, bool]:
    """Load ADJSCC config and pretrained Encoder / Decoder checkpoints (Section 7.1.1)."""
    cfg = _load_adjscc_config(adjscc_config_path)
    tcn = int(cfg.get('transmit_channel_num', cfg.get('tcn', 16)))
    in_channels = int(cfg.get('in_channels', 3))

    resolved_model_path = find_adjscc_checkpoint(
        adjscc_config=cfg,
        explicit_path=explicit_model_path,
        config_file_path=Path(adjscc_config_path) if adjscc_config_path else None,
    )
    if resolved_model_path is None or not Path(resolved_model_path).exists():
        raise FileNotFoundError(f"Cannot find ADJSCC model checkpoint for config: {adjscc_config_path}")

    dist.print0(f'Loading ADJSCC model from "{resolved_model_path}" (tcn={tcn})...')
    ckpt = torch.load(resolved_model_path, map_location=device)

    is_h_module = False
    for k, v in ckpt.items():
        if 'af1.fc1.weight' in k and v.shape[1] == 259:
            is_h_module = True
            break

    if is_h_module:
        dist.print0('Detected Attention_Encoder_H / Decoder_H architecture (H-conditioned).')
        encoder = Attention_Encoder_H(tcn=tcn, in_channels=in_channels)
        decoder = Attention_Decoder_H(tcn=tcn, out_channels=in_channels)
    else:
        dist.print0('Detected standard Attention_Encoder / Decoder architecture.')
        encoder = Attention_Encoder(tcn=tcn, in_channels=in_channels)
        decoder = Attention_Decoder(tcn=tcn, out_channels=in_channels)

    enc_dict = {k.replace('encoder.', ''): v for k, v in ckpt.items() if k.startswith('encoder.')}
    if enc_dict:
        encoder.load_state_dict(enc_dict, strict=False)
    elif 'encoder' in ckpt:
        encoder.load_state_dict(ckpt['encoder'], strict=False)
    else:
        encoder.load_state_dict(ckpt, strict=False)

    dec_dict = {k.replace('decoder.', ''): v for k, v in ckpt.items() if k.startswith('decoder.')}
    if dec_dict:
        decoder.load_state_dict(dec_dict, strict=False)
    elif 'decoder' in ckpt:
        decoder.load_state_dict(ckpt['decoder'], strict=False)

    encoder.to(device).eval()
    decoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    for p in decoder.parameters():
        p.requires_grad = False

    return encoder, decoder, cfg, tcn, is_h_module


def get_cifar10_test_dataset(cifar_data_root: str, using_train_image=False) -> Dataset:
    """Load CIFAR-10 evaluation dataset (Section 7.1.1)."""
    transform = T.Compose([T.ToTensor()])
    split_dir_name = 'train' if using_train_image else 'test'
    cifar_candidates = [
        os.path.join(cifar_data_root, 'cifar10', split_dir_name),
        os.path.join(cifar_data_root, split_dir_name),
        os.path.join(str(_WORKSPACE_DIR), 'data', 'cifar10', split_dir_name),
        f'./data/cifar10/{split_dir_name}',
        os.path.join(str(_ADJSCC_DIR), 'data', 'cifar10', split_dir_name),
    ]
    for cand in cifar_candidates:
        if os.path.exists(cand) and os.path.isdir(cand):
            from torchvision.datasets import ImageFolder
            dist.print0(f'Using CIFAR-10 dataset from directory: {cand}')
            return ImageFolder(cand, transform=transform)

    dist.print0(f'Loading torchvision CIFAR-10 test set (root={cifar_data_root})...')
    try:
        from torchvision.datasets import CIFAR10
        return CIFAR10(root=cifar_data_root, train=False, download=False, transform=transform)
    except Exception:
        from torchvision.datasets import CIFAR10
        return CIFAR10(root=cifar_data_root, train=False, download=True, transform=transform)


def verify_symbol_capacity(num_symbols: int) -> int:
    """Verify required time frames T = ceil(num_symbols / 48) fit within 14 frames (672 symbols)."""
    required_frames = int(math.ceil(num_symbols / float(VALID_SUBCARRIERS)))
    if required_frames > DIFFUSION_TIME_SLOTS or num_symbols > MAX_DIFFUSION_SYMBOLS:
        raise ValueError(
            f"Error: Required time slots (T={required_frames}) exceeds the diffusion model capacity (14 slots, 672 symbols)."
        )
    return max(1, required_frames)


class PairedSCChannelDenoisingDataset(Dataset):
    """Deterministically pairs CIFAR-10 test images with 14-frame RENEW Argos CSI tensors."""

    def __init__(
        self,
        image_dataset: Dataset,
        renew_dataset: renewRfProcessedDataset,
        required_T: int,
        seed: int = 11454,
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        self.image_dataset = image_dataset
        self.renew_dataset = renew_dataset
        self.required_T = int(required_T)
        self.seed = int(seed)

        self.n_images = len(image_dataset)
        self.n_channels = len(renew_dataset)
        if self.n_channels == 0:
            raise ValueError("RENEW dataset is empty!")

        total = self.n_images
        if max_samples is not None:
            total = min(total, int(max_samples))
        self.length = total

    def __len__(self) -> int:
        return self.length

    def _extract_14_slots(self, raw_h: torch.Tensor, rng: np.random.RandomState) -> torch.Tensor:
        if raw_h.ndim != 3:
            raise ValueError(f"Expected 3D channel tensor (16, T_frames, 52), got shape {tuple(raw_h.shape)}")

        c_dim, t_frames, sub_dim = raw_h.shape
        if c_dim != DIFFUSION_ANTENNAS * 2 or sub_dim != DIFFUSION_SUBCARRIERS:
            raise ValueError(
                f"Expected channel tensor shape (16, >=14, 52), got {tuple(raw_h.shape)}. "
                f"Check that transpose=[1, 0], view_as_complex=False, complex_merge_axis=0."
            )

        if t_frames == DIFFUSION_TIME_SLOTS:
            return raw_h
        elif t_frames > DIFFUSION_TIME_SLOTS:
            f_start = int(rng.randint(0, t_frames - DIFFUSION_TIME_SLOTS + 1))
            return raw_h[:, f_start : f_start + DIFFUSION_TIME_SLOTS, :]
        else:
            pad_t = DIFFUSION_TIME_SLOTS - t_frames
            return F.pad(raw_h, (0, 0, 0, pad_t), mode='replicate')

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item_img = self.image_dataset[idx]
        if isinstance(item_img, (tuple, list)):
            img = item_img[0]
        elif isinstance(item_img, dict):
            img = item_img.get('image', item_img.get('img'))
        else:
            img = item_img

        if not isinstance(img, torch.Tensor):
            img = T.ToTensor()(img)

        rng = np.random.RandomState((self.seed + int(idx) * 10007) % (2**31 - 1))

        ch_idx = idx % self.n_channels
        ch_item = self.renew_dataset[ch_idx]
        raw_h = ch_item['image']
        if not isinstance(raw_h, torch.Tensor):
            raw_h = torch.from_numpy(raw_h)
        raw_h = raw_h.float()

        h_true_14 = self._extract_14_slots(raw_h, rng)  # (16, 14, 52)
        antenna_idx = int(rng.randint(0, DIFFUSION_ANTENNAS))
        max_t_start = DIFFUSION_TIME_SLOTS - self.required_T
        t_start = int(rng.randint(0, max_t_start + 1)) if max_t_start > 0 else 0
        sample_noise_seed = int(rng.randint(0, 2**31 - 1))

        return {
            'image': img.float(),
            'h_true': h_true_14,
            'antenna_idx': antenna_idx,
            't_start': t_start,
            'noise_seed': sample_noise_seed,
            'idx': idx,
        }


def generate_batch_gaussian_noise(
    shape: Tuple[int, ...],
    noise_seeds: torch.Tensor,
    seed_offset: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate deterministic standard normal noise per sample in the batch."""
    B = shape[0]
    sample_shape = shape[1:]
    noises = []
    for b in range(B):
        gen = torch.Generator(device='cpu').manual_seed((int(noise_seeds[b].item()) + seed_offset) % (2**31 - 1))
        noises.append(torch.randn(sample_shape, generator=gen, dtype=dtype))
    return torch.stack(noises, dim=0).to(device=device, dtype=dtype)


def real16_to_complex8(h_tensor: torch.Tensor) -> torch.Tensor:
    """Convert (B, 16, 14, 52) stacked real/imag CSI tensor into complex (B, 8, 14, 52)."""
    if h_tensor.ndim != 4 or h_tensor.shape[1] != DIFFUSION_ANTENNAS * 2:
        raise ValueError(f"Expected shape (B, 16, 14, 52), got {tuple(h_tensor.shape)}")
    h_real, h_imag = torch.chunk(h_tensor.float(), 2, dim=1)
    return torch.complex(h_real, h_imag)


def slice_channel_resources(
    h_complex: torch.Tensor,
    antenna_indices: torch.Tensor,
    t_starts: torch.Tensor,
    T: int,
    num_symbols: int,
    subcarrier_indices: torch.Tensor,
) -> torch.Tensor:
    """Select 1 antenna, 48 data subcarriers, and T time frames -> (B, num_symbols)."""
    B = h_complex.shape[0]
    batch_arange = torch.arange(B, device=h_complex.device)

    h_ant = h_complex[batch_arange, antenna_indices]
    h_sub48 = torch.index_select(h_ant, dim=-1, index=subcarrier_indices)

    t_offsets = torch.arange(T, device=h_complex.device).unsqueeze(0)
    time_idx = t_starts.unsqueeze(1) + t_offsets
    time_idx_expanded = time_idx.unsqueeze(-1).expand(B, T, VALID_SUBCARRIERS)
    h_slots = torch.gather(h_sub48, dim=1, index=time_idx_expanded)

    return h_slots.reshape(B, T * VALID_SUBCARRIERS)[:, :num_symbols]


# ----------------------------------------------------------------------------
# CLI Command Setup
# ----------------------------------------------------------------------------

@click.command()
@click.option('--network_pkl',              help='Pretrained RENEW CSI diffusion network pickle (.pkl)', metavar='PATH', type=str, required=True)
@click.option('--config_json',              help='Diffusion training_options.json path', metavar='PATH', type=str, default=None)
@click.option('--adjscc_config',            help='Path to ADJSCC config JSON/YAML file', type=str, default='misc/ADJSCC/config_example.json', show_default=True)
@click.option('--adjscc_model_path',        help='Explicit path to ADJSCC checkpoint .pt', type=str, default=None)
@click.option('--data',                     help='Path to RENEW Argos CSI dataset directory', metavar='DIR', type=str, required=True)
@click.option('--data_norm',                help='RENEW CSI normalization factor (default: auto from training_options.json)', type=float, default=None)
@click.option('--cifar_data',               help='Root path for CIFAR-10 dataset', type=str, default='./data', show_default=True)
@click.option('--using_train_image',        help='Use CIFAR-10 train set instead of test set', is_flag=True)
@click.option('--data_keep_ratio',          help='Data keep ratio for RENEW dataset', type=float, default=1.0, show_default=True)
@click.option('--must_contain',             help='Filter RENEW filenames to contain substring/pattern', type=str, default=None)
@click.option('--must_not_contain',         help='Filter RENEW filenames not to contain substring/pattern', type=str, default=None)
@click.option('--flip_dataset',             help='Use held-out split of RENEW data', is_flag=True)
@click.option('--test_SNR_range', 'test_SNR_range', help='SNR_obs range in dB (Section 7.1: "5,20")', type=str, default='0,20', show_default=True)
@click.option('--test_SNR_step', 'test_SNR_step',   help='SNR_obs step size in dB', type=float, default=2.0, show_default=True)
@click.option('--fixed_codec_snr',          help='Fixed SNR (dB) conditioned to ADJSCC Encoder/Decoder', type=float, default=None)
@click.option('--batch_size',               help='Batch size for evaluation', type=int, default=64, show_default=True)
@click.option('--max_samples',              help='Maximum test samples (default: full CIFAR-10 test set)', type=int, default=None)
@click.option('--steps', 'num_steps',      help='Number of reverse sampling steps N (Section 7.1: 5)', type=click.IntRange(min=1), default=18, show_default=True)
@click.option('--sigma_min',               help='Minimum noise SD sigma_min', type=float, default=None)
@click.option('--sigma_max',               help='Maximum noise SD override', type=float, default=None)
@click.option('--rho',                     help='Schedule warping exponent gamma', type=float, default=7.0, show_default=True)
@click.option('--solver',                  help='ODE solver (euler|heun)', metavar='heun|euler', type=click.Choice(['heun', 'euler']), default='heun', show_default=True)
@click.option('--S_churn', 'S_churn',     help='Stochasticity strength', type=float, default=0.0, show_default=True)
@click.option('--S_min', 'S_min',         help='Stoch. min noise level', type=float, default=0.0, show_default=True)
@click.option('--S_max', 'S_max',         help='Stoch. max noise level', type=float, default=float('inf'), show_default=True)
@click.option('--S_noise', 'S_noise',     help='Stoch. noise inflation', type=float, default=1.0, show_default=True)
@click.option('--stop_sigma',              help='Early stop threshold', type=float, default=0.0, show_default=True)
@click.option('--bf16',                    help='Enable bfloat16 precision for diffusion sampling', is_flag=True)
@click.option('--allow_tf32',              help='Allow TF32 matmul and cudnn', is_flag=True)
@click.option('--no_baselines',            help='Disable baseline evaluations (NoDiff, PerfectCSI, Clean)', is_flag=True)
@click.option('--save_images',             help='Save visual comparison image grids (.png) for each SNR', is_flag=True)
@click.option('--output',                   help='Output CSV filename or directory', type=str, default=None)
@click.option('--seed',                     help='Random seed for reproducibility', type=int, default=11454, show_default=True)
@click.option('--force_no_nn_scheduler',   help='Compatibility flag for Interp-Schedule', is_flag=True)
@click.option('--scheduler_mode',           help='Compatibility flag for Interp-Schedule', type=str, default=None)
@click.option('--padding_power2',          help='Pad spatial dimensions to power of 2 during diffusion sampling', is_flag=True)
@click.option('--normalize_power',         help='Enable symbol power re-normalization before ADJSCC decoder', is_flag=True)
def main(**kwargs):
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    dist.init()
    device = torch.device('cuda')
    opt = dnnlib.EasyDict(kwargs)

    if dist.get_rank() != 0:
        torch.distributed.barrier()

    torch.backends.cudnn.allow_tf32 = bool(opt.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(opt.allow_tf32)

    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)

    # 1. Load ADJSCC Encoder/Decoder & verify symbol capacity.
    encoder, decoder, adjscc_cfg, tcn, is_h_module = load_adjscc_models(
        adjscc_config_path=opt.adjscc_config,
        explicit_model_path=opt.adjscc_model_path,
        device=device,
    )

    img_size_cfg = adjscc_cfg.get('image_size', adjscc_cfg.get('img_size', [32, 32]))
    if isinstance(img_size_cfg, (int, float)):
        img_h, img_w = int(img_size_cfg), int(img_size_cfg)
    else:
        img_h, img_w = int(img_size_cfg[-2]), int(img_size_cfg[-1])
    in_channels = int(adjscc_cfg.get('in_channels', 3))

    with torch.inference_mode():
        dummy_x = torch.zeros((1, in_channels, img_h, img_w), device=device, dtype=torch.float32)
        dummy_snr = torch.zeros((1, 1), device=device, dtype=torch.float32)
        if is_h_module:
            dummy_h = torch.ones((1, 1), device=device, dtype=torch.float32)
            dummy_feat = encoder(dummy_x, dummy_snr, dummy_h, torch.zeros_like(dummy_h))
        else:
            dummy_feat = encoder(dummy_x, dummy_snr)
        expected_num_symbols = dummy_feat.numel() // 2

    required_T = verify_symbol_capacity(expected_num_symbols)
    dist.print0(
        f'ADJSCC Complex Symbols: num_symbols = {expected_num_symbols} -> '
        f'Required time slots T = {required_T} <= {DIFFUSION_TIME_SLOTS} (max {MAX_DIFFUSION_SYMBOLS} symbols)'
    )

    # 2. Load pretrained RENEW CSI diffusion denoiser D_theta.
    dist.print0(f'Loading RENEW channel diffusion network from "{opt.network_pkl}"...')
    pkl_data = save_utils.load_pkl(opt.network_pkl, verbose=(dist.get_rank() == 0))
    net = pkl_data['ema'].to(device)
    if opt.bf16:
        if hasattr(net, 'use_fp16'):
            net.use_fp16 = True
        if hasattr(getattr(net, 'module', None), 'use_fp16'):
            net.module.use_fp16 = True

    config_filepath = (
        opt.config_json
        if opt.config_json is not None
        else os.path.join(os.path.dirname(opt.network_pkl), 'training_options.json')
    )
    if os.path.isfile(config_filepath):
        dist.print0(f'Loading diffusion training options from "{config_filepath}"...')
        with open(config_filepath, 'r', encoding='utf-8') as f:
            train_opts = json.load(f)
    else:
        dist.print0('Warning: training_options.json not found. Using default RENEW dataset arguments.')
        train_opts = {}

    if hasattr(net, 'noise_scheduler'):
        net.scheduler_mode = 'no_nn_scheduler'
        net.noise_scheduler.scheduler_mode = 'no_nn_scheduler'
    elif hasattr(getattr(net, 'module', None), 'noise_scheduler'):
        net.module.scheduler_mode = 'no_nn_scheduler'
        net.module.noise_scheduler.scheduler_mode = 'no_nn_scheduler'

    if dist.get_rank() == 0:
        torch.distributed.barrier()

    # 3. Initialize RENEW CSI dataset & CIFAR-10 test dataset.
    saved_ds_kwargs = dict(train_opts.get('dataset_kwargs', {}))
    normalize_value = (
        float(opt.data_norm)
        if opt.data_norm is not None
        else float(saved_ds_kwargs.get('normalize_value', 1.0))
    )
    dist.print0(f'Initializing RENEW RF dataset from "{opt.data}" (normalize_value={normalize_value})...')

    renew_ds_kwargs = dnnlib.EasyDict(
        path=opt.data,
        use_labels=False,
        cache=False,
        sigma=0.0,
        corruption_probability_per_image=0.0,
        corruption_probability_per_pixel=1.0,
        only_positive=False,
        view_as_complex=False,
        complex_merge_axis=0,
        resolution=(DIFFUSION_TIME_SLOTS, DIFFUSION_ANTENNAS),
        transpose=[1, 0],
        normalize_value=normalize_value,
        must_contain=opt.must_contain,
        must_not_contain=opt.must_not_contain,
        dataset_keep_percentage=opt.data_keep_ratio,
        flip_keep_dataset=bool(opt.flip_dataset),
        multiply_noise_sigma=1.0,
        additive_noise_sigma=0.0,
        only_additive_noise=False,
        noise_mean_flag=False,
        snr_range=None,
    )
    renew_ds = renewRfProcessedDataset(**renew_ds_kwargs)

    dist.print0('Initializing CIFAR-10 dataset...')
    cifar_test_ds = get_cifar10_test_dataset(opt.cifar_data, using_train_image=opt.using_train_image)

    paired_test_ds = PairedSCChannelDenoisingDataset(
        image_dataset=cifar_test_ds,
        renew_dataset=renew_ds,
        required_T=required_T,
        seed=opt.seed,
        max_samples=opt.max_samples,
    )
    dist.print0(f'Total paired test samples to evaluate: {len(paired_test_ds)}')
    dist.print0(f'Normalize symbol power before decoder: {opt.normalize_power}')

    dist_sampler = torch.utils.data.distributed.DistributedSampler(
        paired_test_ds, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False
    )
    dataloader = DataLoader(
        dataset=paired_test_ds,
        sampler=dist_sampler,
        batch_size=opt.batch_size,
        num_workers=4,
        pin_memory=True,
        drop_last=False,
    )

    # 4. Setup PSNR and MSSSIM metrics (Section 7.1.2).
    psnr_diff_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    msssim_diff_metric = MultiScaleStructuralSimilarityIndexMeasure(
        data_range=1.0, kernel_size=3, betas=(0.0448, 0.2856, 0.3001), normalize='relu'
    ).to(device)

    eval_baselines = not opt.no_baselines
    if eval_baselines:
        psnr_nodiff_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
        msssim_nodiff_metric = MultiScaleStructuralSimilarityIndexMeasure(
            data_range=1.0, kernel_size=3, betas=(0.0448, 0.2856, 0.3001), normalize='relu'
        ).to(device)
        psnr_trueh_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
        msssim_trueh_metric = MultiScaleStructuralSimilarityIndexMeasure(
            data_range=1.0, kernel_size=3, betas=(0.0448, 0.2856, 0.3001), normalize='relu'
        ).to(device)
        psnr_clean_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
        msssim_clean_metric = MultiScaleStructuralSimilarityIndexMeasure(
            data_range=1.0, kernel_size=3, betas=(0.0448, 0.2856, 0.3001), normalize='relu'
        ).to(device)

    # 5. Parse SNR_obs sweep and sampler kwargs.
    snr_range = [float(x) for x in opt.test_SNR_range.split(',')]
    snr_obs_steps = np.arange(snr_range[0], snr_range[1] + 1e-5, opt.test_SNR_step)
    dist.print0(f'Target SNR range: {snr_obs_steps.tolist()} dB')

    sampler_kwargs = {
        'num_steps': opt.num_steps,
        'sigma_min': opt.sigma_min,
        'rho': opt.rho,
        'solver': opt.solver,
        'S_churn': opt.S_churn,
        'S_min': opt.S_min,
        'S_max': opt.S_max,
        'S_noise': opt.S_noise,
        'stop_sigma': opt.stop_sigma,
    }
    sampler_kwargs = {k: v for k, v in sampler_kwargs.items() if v is not None}

    subcarrier_idx_tensor = torch.tensor(DATA_SUBCARRIER_INDICES_48, dtype=torch.long, device=device)

    if opt.output is not None:
        out_csv = opt.output if opt.output.endswith('.csv') else os.path.join(opt.output, 'eval_sc_channel_denoising.csv')
    else:
        out_dir = os.path.dirname(opt.network_pkl)
        out_csv = os.path.join(out_dir, 'eval_sc_channel_denoising.csv')
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    out_json = out_csv.replace('.csv', '.json')

    results_table: List[Dict[str, Any]] = []
    headers = ['SNR_dB', 'Ch_SNR_Diff', 'Sig_SNR_Diff', 'PSNR_Diff', 'MSSSIM_Diff']
    if eval_baselines:
        headers.extend([
            'Ch_SNR_NoDiff', 'Sig_SNR_NoDiff', 'PSNR_NoDiff', 'MSSSIM_NoDiff',
            'Sig_SNR_PerfectCSI', 'PSNR_PerfectCSI', 'MSSSIM_PerfectCSI',
            'PSNR_Clean', 'MSSSIM_Clean',
        ])

    dist.print0('\n' + '=' * 155)
    if eval_baselines:
        dist.print0(
            f'{"SNR(dB)":>7} | '
            f'{"ChSNR(Diff)":>11} | {"SigSNR(Diff)":>12} | {"PSNR(Diff)":>10} | {"MSSSIM(Diff)":>12} | '
            f'{"ChSNR(NoDf)":>11} | {"PSNR(NoDf)":>10} | {"MSSSIM(NoDf)":>12} | '
            f'{"PSNR(TrueH)":>11} | {"MSSSIM(TrueH)":>13} | '
            f'{"PSNR(Clean)":>11} | {"MSSSIM(Clean)":>13}'
        )
        dist.print0('-' * 155)
    else:
        dist.print0(
            f'{"SNR(dB)":>7} | '
            f'{"ChSNR(Diff)":>11} | {"SigSNR(Diff)":>12} | {"PSNR(Diff)":>10} | {"MSSSIM(Diff)":>12}'
        )
        dist.print0('-' * 65)

    # 6. Main Evaluation Loop over SNR_obs Steps.
    with torch.inference_mode(True):
        for snr_obs_db in snr_obs_steps:
            snr_obs_val = float(snr_obs_db)
            codec_snr_val = float(opt.fixed_codec_snr) if opt.fixed_codec_snr is not None else snr_obs_val

            psnr_diff_metric.reset()
            msssim_diff_metric.reset()
            if eval_baselines:
                psnr_nodiff_metric.reset()
                msssim_nodiff_metric.reset()
                psnr_trueh_metric.reset()
                msssim_trueh_metric.reset()
                psnr_clean_metric.reset()
                msssim_clean_metric.reset()

            ch_snr_diff_ratio_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
            sig_snr_diff_ratio_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
            ch_snr_nodiff_ratio_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
            sig_snr_nodiff_ratio_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
            sig_snr_trueh_ratio_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
            total_eval_samples = torch.tensor(0, device=device, dtype=torch.long)

            saved_grid_images = None
            ratio_snr_obs = dB_to_ratio(snr_obs_val)

            tqdm_bar = tqdm.tqdm(
                dataloader,
                desc=f'Evaluating SNR {snr_obs_val:4.1f} dB',
                unit='batch',
                disable=(dist.get_rank() != 0),
                file=sys.stdout,
                dynamic_ncols=True,
                mininterval=0.2,
            )

            for batch in tqdm_bar:
                x_clean = batch['image'].to(device)               # (B, 3, 32, 32)
                h_true = batch['h_true'].to(device).float()       # (B, 16, 14, 52)
                antenna_idx = batch['antenna_idx'].to(device, dtype=torch.long)
                t_start = batch['t_start'].to(device, dtype=torch.long)
                noise_seeds = batch['noise_seed']
                B = x_clean.shape[0]

                # Step 1: Corrupt CSI to form initial noisy CSI estimate h_hat and denoise via DMF.
                h_true_complex = real16_to_complex8(h_true)
                h_true_sub = slice_channel_resources(
                    h_true_complex, antenna_idx, t_start, required_T, expected_num_symbols, subcarrier_idx_tensor
                )

                sig_pow_h = torch.mean(torch.abs(h_true_sub) ** 2, dim=1)
                sigma_per_real_imag = torch.sqrt(sig_pow_h / (ratio_snr_obs * 2.0)).float()

                ch_unit_noise = generate_batch_gaussian_noise(
                    shape=tuple(h_true.shape),
                    noise_seeds=noise_seeds,
                    seed_offset=1001,
                    device=device,
                    dtype=torch.float32,
                )
                h_noisy = h_true + ch_unit_noise * sigma_per_real_imag.view(B, 1, 1, 1)

                sigma_eval = (
                    torch.full((B,), float(opt.sigma_max), device=device, dtype=torch.float32)
                    if opt.sigma_max is not None
                    else sigma_per_real_imag
                )

                orig_h, orig_w = h_noisy.shape[-2], h_noisy.shape[-1]
                if opt.padding_power2:
                    padded_h_noisy, _, orig_shape = pad_collate_fn(h_noisy)
                    target_shape = (1,) + tuple(padded_h_noisy.shape[1:])
                    in_orig_shape = torch.tensor(tuple(orig_shape[0])).unsqueeze(0)
                    padding_mask = padding_mask_from_original_shape(in_orig_shape, target_shape)
                else:
                    padded_h_noisy = h_noisy
                    padding_mask = 1

                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=opt.bf16):
                    h_tilde_padded, _ = edm_sampler(
                        net,
                        latents=padded_h_noisy,
                        sigma_max=sigma_eval,
                        padding_mask=padding_mask,
                        latents_already_noisy=True,
                        **sampler_kwargs,
                    )

                h_tilde = h_tilde_padded[:, :, :orig_h, :orig_w].float() if opt.padding_power2 else h_tilde_padded.float()

                # Step 2: ADJSCC encoding & slicing per-symbol fading channels (h_i, h_hat_i, h_tilde_i).
                h_tilde_complex = real16_to_complex8(h_tilde)
                h_noisy_complex = real16_to_complex8(h_noisy)

                snr_tensor = torch.full((B, 1), codec_snr_val, device=device, dtype=torch.float32)
                if is_h_module:
                    h_tilde_sub_pre = slice_channel_resources(
                        h_tilde_complex, antenna_idx, t_start, required_T, expected_num_symbols, subcarrier_idx_tensor
                    )
                    h_mean_real = torch.mean(h_tilde_sub_pre.real, dim=-1, keepdim=True)
                    h_mean_imag = torch.mean(h_tilde_sub_pre.imag, dim=-1, keepdim=True)
                    features = encoder(x_clean, snr_tensor, h_mean_real, h_mean_imag)
                else:
                    features = encoder(x_clean, snr_tensor)

                _, tcn_feat, h_feat, w_feat = features.shape
                flat_feat = features.reshape(B, -1)
                num_symbols = flat_feat.shape[1] // 2
                T_slots = verify_symbol_capacity(num_symbols)

                if num_symbols != expected_num_symbols or T_slots != required_T:
                    h_true_sub = slice_channel_resources(
                        h_true_complex, antenna_idx, t_start, T_slots, num_symbols, subcarrier_idx_tensor
                    )
                h_tilde_sub = slice_channel_resources(
                    h_tilde_complex, antenna_idx, t_start, T_slots, num_symbols, subcarrier_idx_tensor
                )
                if eval_baselines:
                    h_noisy_sub = slice_channel_resources(
                        h_noisy_complex, antenna_idx, t_start, T_slots, num_symbols, subcarrier_idx_tensor
                    )

                # Step 3: Wireless fading channel transmission r_i = h_i * z_i + sigma * n_i (Eq. 31)
                # & ZF channel equalization r_eq_i = r_i / h_tilde_i.
                z_raw = torch.complex(flat_feat[:, :num_symbols], flat_feat[:, num_symbols:])
                power_z = torch.mean(torch.abs(z_raw) ** 2, dim=1, keepdim=True)
                z_tx = z_raw / torch.sqrt(torch.clamp(power_z, min=1e-12))

                tx_noise_r = generate_batch_gaussian_noise(
                    shape=(B, num_symbols),
                    noise_seeds=noise_seeds,
                    seed_offset=2002,
                    device=device,
                    dtype=torch.float32,
                ) * sigma_per_real_imag.view(B, 1)
                tx_noise_i = generate_batch_gaussian_noise(
                    shape=(B, num_symbols),
                    noise_seeds=noise_seeds,
                    seed_offset=3003,
                    device=device,
                    dtype=torch.float32,
                ) * sigma_per_real_imag.view(B, 1)
                tx_noise = torch.complex(tx_noise_r, tx_noise_i)

                r_rx = z_tx * h_true_sub + tx_noise
                r_eq_diff = r_rx / (h_tilde_sub + 1e-8)

                ch_snr_diff = cal_SNR(h_tilde_sub, h_true_sub)
                sig_snr_diff = cal_SNR(r_eq_diff, z_tx)
                ch_snr_diff_ratio_sum += torch.sum(ch_snr_diff).to(torch.float64)
                sig_snr_diff_ratio_sum += torch.sum(sig_snr_diff).to(torch.float64)
                total_eval_samples += B

                def _decode_symbols(
                    z_sym: torch.Tensor,
                    ch_ref: Optional[torch.Tensor] = None,
                    dec_snr: torch.Tensor = snr_tensor,
                ) -> torch.Tensor:
                    r_part = torch.nan_to_num(z_sym.real, nan=0.0, posinf=10.0, neginf=-10.0)
                    i_part = torch.nan_to_num(z_sym.imag, nan=0.0, posinf=10.0, neginf=-10.0)

                    if opt.normalize_power:
                        cur_pow = torch.mean(r_part ** 2 + i_part ** 2, dim=1, keepdim=True)
                        expected_pow = 1.0 + 10.0 ** (-dec_snr / 10.0)
                        scale = torch.sqrt(expected_pow / torch.clamp(cur_pow, min=1e-8))
                        r_part = r_part * scale
                        i_part = i_part * scale

                    f_dec = torch.cat([r_part, i_part], dim=1).reshape(B, tcn_feat, h_feat, w_feat)
                    f_dec = torch.clamp(f_dec, min=-10.0, max=10.0)

                    if is_h_module:
                        ref = ch_ref if ch_ref is not None else h_tilde_sub
                        hr_mean = torch.mean(ref.real, dim=-1, keepdim=True)
                        hi_mean = torch.mean(ref.imag, dim=-1, keepdim=True)
                        out_img = decoder(f_dec, dec_snr, hr_mean, hi_mean)
                    else:
                        out_img = decoder(f_dec, dec_snr)

                    out_img = torch.nan_to_num(out_img, nan=0.0, posinf=1.0, neginf=0.0)
                    return torch.clamp(out_img, 0.0, 1.0)

                x_hat_diff = _decode_symbols(r_eq_diff, ch_ref=h_tilde_sub)
                psnr_diff_metric.update(x_hat_diff, x_clean)
                msssim_diff_metric.update(x_hat_diff, x_clean)

                # Step 4: Baselines (Noisy H, Perfect CSI, Clean Latent).
                if eval_baselines:
                    r_eq_nodiff = r_rx / (h_noisy_sub + 1e-8)
                    ch_snr_nodiff = cal_SNR(h_noisy_sub, h_true_sub)
                    sig_snr_nodiff = cal_SNR(r_eq_nodiff, z_tx)
                    ch_snr_nodiff_ratio_sum += torch.sum(ch_snr_nodiff).to(torch.float64)
                    sig_snr_nodiff_ratio_sum += torch.sum(sig_snr_nodiff).to(torch.float64)

                    x_hat_nodiff = _decode_symbols(r_eq_nodiff, ch_ref=h_noisy_sub)
                    psnr_nodiff_metric.update(x_hat_nodiff, x_clean)
                    msssim_nodiff_metric.update(x_hat_nodiff, x_clean)

                    r_eq_trueh = r_rx / (h_true_sub + 1e-8)
                    sig_snr_trueh = cal_SNR(r_eq_trueh, z_tx)
                    sig_snr_trueh_ratio_sum += torch.sum(sig_snr_trueh).to(torch.float64)

                    x_hat_trueh = _decode_symbols(r_eq_trueh, ch_ref=h_true_sub)
                    psnr_trueh_metric.update(x_hat_trueh, x_clean)
                    msssim_trueh_metric.update(x_hat_trueh, x_clean)

                    x_hat_clean = _decode_symbols(z_tx, ch_ref=h_true_sub)
                    psnr_clean_metric.update(x_hat_clean, x_clean)
                    msssim_clean_metric.update(x_hat_clean, x_clean)

                if opt.save_images and saved_grid_images is None:
                    n_vis = min(8, B)
                    vis_orig = x_clean[:n_vis].cpu()
                    vis_diff = x_hat_diff[:n_vis].cpu()
                    if eval_baselines:
                        vis_clean = x_hat_clean[:n_vis].cpu()
                        vis_trueh = x_hat_trueh[:n_vis].cpu()
                        vis_nodiff = x_hat_nodiff[:n_vis].cpu()
                        saved_grid_images = torch.cat([vis_orig, vis_clean, vis_trueh, vis_nodiff, vis_diff], dim=0)
                    else:
                        saved_grid_images = torch.cat([vis_orig, vis_diff], dim=0)

                if dist.get_rank() == 0:
                    sys.stdout.flush()

            if dist.get_rank() == 0:
                tqdm_bar.close()
                sys.stdout.flush()

            if dist.get_world_size() > 1:
                torch.distributed.all_reduce(ch_snr_diff_ratio_sum, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(sig_snr_diff_ratio_sum, op=torch.distributed.ReduceOp.SUM)
                if eval_baselines:
                    torch.distributed.all_reduce(ch_snr_nodiff_ratio_sum, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(sig_snr_nodiff_ratio_sum, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(sig_snr_trueh_ratio_sum, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(total_eval_samples, op=torch.distributed.ReduceOp.SUM)

            denom = total_eval_samples.clamp(min=1)
            score_ch_snr_diff = ratio_to_dB((ch_snr_diff_ratio_sum / denom).item())
            score_sig_snr_diff = ratio_to_dB((sig_snr_diff_ratio_sum / denom).item())
            score_psnr_diff = float(psnr_diff_metric.compute().item())
            score_msssim_diff = float(msssim_diff_metric.compute().item())

            row_data: Dict[str, Any] = {
                'SNR_dB': snr_obs_val,
                'Ch_SNR_Diff': score_ch_snr_diff,
                'Sig_SNR_Diff': score_sig_snr_diff,
                'PSNR_Diff': score_psnr_diff,
                'MSSSIM_Diff': score_msssim_diff,
            }

            if eval_baselines:
                score_ch_snr_nodiff = ratio_to_dB((ch_snr_nodiff_ratio_sum / denom).item())
                score_sig_snr_nodiff = ratio_to_dB((sig_snr_nodiff_ratio_sum / denom).item())
                score_psnr_nodiff = float(psnr_nodiff_metric.compute().item())
                score_msssim_nodiff = float(msssim_nodiff_metric.compute().item())

                score_sig_snr_trueh = ratio_to_dB((sig_snr_trueh_ratio_sum / denom).item())
                score_psnr_trueh = float(psnr_trueh_metric.compute().item())
                score_msssim_trueh = float(msssim_trueh_metric.compute().item())

                score_psnr_clean = float(psnr_clean_metric.compute().item())
                score_msssim_clean = float(msssim_clean_metric.compute().item())

                row_data.update({
                    'Ch_SNR_NoDiff': score_ch_snr_nodiff,
                    'Sig_SNR_NoDiff': score_sig_snr_nodiff,
                    'PSNR_NoDiff': score_psnr_nodiff,
                    'MSSSIM_NoDiff': score_msssim_nodiff,
                    'Sig_SNR_PerfectCSI': score_sig_snr_trueh,
                    'PSNR_PerfectCSI': score_psnr_trueh,
                    'MSSSIM_PerfectCSI': score_msssim_trueh,
                    'PSNR_Clean': score_psnr_clean,
                    'MSSSIM_Clean': score_msssim_clean,
                })

                dist.print0(
                    f'{snr_obs_val:7.1f} | '
                    f'{score_ch_snr_diff:11.4f} | {score_sig_snr_diff:12.4f} | '
                    f'{score_psnr_diff:10.4f} | {score_msssim_diff:12.4f} | '
                    f'{score_ch_snr_nodiff:11.4f} | {score_psnr_nodiff:10.4f} | {score_msssim_nodiff:12.4f} | '
                    f'{score_psnr_trueh:11.4f} | {score_msssim_trueh:13.4f} | '
                    f'{score_psnr_clean:11.4f} | {score_msssim_clean:13.4f}'
                )
            else:
                dist.print0(
                    f'{snr_obs_val:7.1f} | '
                    f'{score_ch_snr_diff:11.4f} | {score_sig_snr_diff:12.4f} | '
                    f'{score_psnr_diff:10.4f} | {score_msssim_diff:12.4f}'
                )

            results_table.append(row_data)

            if opt.save_images and saved_grid_images is not None and dist.get_rank() == 0:
                img_dir = os.path.join(os.path.dirname(out_csv), 'sample_images_ch_denoise')
                os.makedirs(img_dir, exist_ok=True)
                grid_path = os.path.join(img_dir, f'comparison_snr_{snr_obs_val:04.1f}dB.png')
                n_vis = min(8, opt.batch_size)
                torchvision.utils.save_image(saved_grid_images, grid_path, nrow=n_vis, normalize=False)
                dist.print0(f'Saved sample comparison grid to: {grid_path}')

    # 7. Save CSV and JSON Results.
    if dist.get_rank() == 0:
        dist.print0('=' * 90)
        dist.print0(f'Saving evaluation results to:\n- CSV:  {out_csv}\n- JSON: {out_json}')

        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for r in results_table:
                writer.writerow(r)

        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(results_table, f, indent=2)

        dist.print0('Evaluation successfully finished!')

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
