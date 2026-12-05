"""CSI Denoising Evaluation for A2SM / Iso ASM / EDM (Section 6.1 & Appendix E.1).

Evaluates pretrained diffusion denoisers on RENEW Argos CSI corrupted with either:
- Anisotropic Gaussian noise following empirical LTS variance patterns (`--noise_type=boosted`, Eq. 25, Section 6.1)
- Isotropic complex Gaussian noise / AWGN (`--noise_type=static`, Appendix E.1)
across Observation SNR (SNR_obs) levels, reporting Reconstruction SNR (SNR_rec, Eq. 27).
"""

import json
import os
import re

import click
import dnnlib
import numpy as np
import torch
import tqdm

from torch_utils import distributed as dist
from torch_utils import save_utils
from training.dataset import renewRfProcessedDataset
from training.sampler import inference_edm_sampler as edm_sampler
from training.sampler import padding_mask_from_original_shape


def _power2ceil(original):
    return int(2 ** np.ceil(np.log2(original)))


def pad_collate_fn(img, label=None):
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
        if label is not None and img.shape == label.shape:
            label = torch.nn.functional.pad(label, pad_width, mode='constant', value=0)
        img = torch.nn.functional.pad(img, pad_width, mode='constant', value=0)

    return img, label, original_shape


def dB_to_ratio(dB):
    return 10 ** (dB / 10)


def ratio_to_dB(ratio):
    return 10 * np.log10(ratio)


def _match_axis(source: torch.Tensor, target: torch.Tensor):
    if source.ndim >= target.ndim:
        return source
    out = source
    for _ in range(target.ndim - source.ndim):
        out = out.unsqueeze(-1)
    return out


def cal_SNR(predict: torch.Tensor, truth: torch.Tensor, complex_axis=None):
    """Compute linear Reconstruction SNR ratio ||y||_2^2 / ||y - y_hat||_2^2 (Eq. 27)."""
    if complex_axis is not None:
        assert predict.dtype != torch.complex and truth.dtype != torch.complex, (
            "'complex_axis' is given while dtype is already complex!"
        )
        if complex_axis >= 0:
            complex_axis += 1

        predict_split = torch.chunk(predict, 2, dim=complex_axis)
        truth_split = torch.chunk(truth, 2, dim=complex_axis)

        predict = predict_split[0] + 1j * predict_split[1]
        truth = truth_split[0] + 1j * truth_split[1]
    axis_list = [i for i in range(1, len(predict.shape))]
    signal_power = torch.sum(torch.abs(truth) ** 2, dim=axis_list)
    error_power = torch.sum(torch.abs(predict - truth) ** 2, dim=axis_list)
    return signal_power / error_power


def static_noise_generator(y_ref: torch.Tensor, sigma_orig, target_sigma: torch.Tensor):
    """Add isotropic Gaussian noise (AWGN) at target noise SD (Appendix E.1)."""
    device = y_ref.device
    dtype = y_ref.dtype

    target_sigma = _match_axis(target_sigma, y_ref)
    sigma_eval = target_sigma.to(dtype).to(device)
    eps = torch.randn_like(y_ref)
    added_noise = eps * sigma_eval
    return y_ref + added_noise, added_noise, sigma_eval


def boosted_noise_generator(y_ref: torch.Tensor, sigma_orig: torch.Tensor, target_sigma: torch.Tensor):
    """Add anisotropic Gaussian noise scaled from empirical LTS noise pattern (Eq. 25, Section 6.1)."""
    device = y_ref.device
    dtype = y_ref.dtype

    target_sigma = _match_axis(target_sigma, y_ref)
    sigma_orig = _match_axis(sigma_orig, y_ref)

    sigma_orig_rms = torch.sqrt(torch.mean(sigma_orig ** 2, dim=tuple(range(1, sigma_orig.ndim)), keepdim=True))
    normalized_sigma_orig = sigma_orig / sigma_orig_rms
    sigma_eval = (normalized_sigma_orig * target_sigma).to(dtype).to(device)

    eps = torch.randn_like(y_ref)
    added_noise = eps * sigma_eval
    return y_ref + added_noise, added_noise, sigma_eval


def parse_int_list(s):
    if isinstance(s, list):
        return s
    ranges = []
    range_re = re.compile(r'^(\d+)-(\d+)$')
    for p in s.split(','):
        m = range_re.match(p)
        if m:
            ranges.extend(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            ranges.append(int(p))
    return ranges


@click.command()
@click.option('--batch_size', default=64, help='Batch size for testing the sampler.')
@click.option('--network_pkl', help='Network pickle filename', metavar='PATH|URL', type=str, required=True)
@click.option('--config_json', help='Network config json filename', metavar='PATH|URL', type=str, default=None, show_default=True)
@click.option('--seed', help='Random seed', metavar='INT', type=int, default=11454, show_default=True)
@click.option('--subdirs', help='Create subdirectory for every 1000 seeds', is_flag=True)
@click.option('--output', help='Output directory or file path for saving CSV results.', type=str, default=None)

@click.option('--data', help='Path to the RENEW test dataset', metavar='DIR', type=str, required=True)
@click.option('--data_keep_ratio', help='Dataset keep ratio', metavar='FLOAT', type=float, default=1.0, show_default=True)
@click.option('--must_contain', help='Dataset filename filter (must contain)', metavar='STR', type=str, default=None, show_default=True)
@click.option('--must_not_contain', help='Dataset filename filter (must not contain)', metavar='STR', type=str, default=None, show_default=True)
@click.option('--flip_dataset', help='Use held-out split from dataset_keep_ratio', is_flag=True)
@click.option('--test_SNR_range', 'test_SNR_range', help='Observation SNR_obs range in dB (e.g. "0,20")', metavar='STR', type=str, default='5,20', show_default=True)
@click.option('--test_SNR_step', 'test_SNR_step', help='Observation SNR_obs step size in dB', type=float, default=1.0, show_default=True)
@click.option('--padding_power2', is_flag=True)

@click.option('--noise_type', help='Test noise type: static (AWGN, App. E.1) or boosted (Anisotropic Eq. 25, Sec. 6.1)', metavar='static|boosted', type=click.Choice(['static', 'boosted']), default='static', show_default=True)

@click.option('--force_no_nn_scheduler', help='Compatibility flag (Interp-Schedule always uses deterministic no_nn_scheduler)', is_flag=True)
@click.option('--scheduler_mode', help='Compatibility flag for Interp-Schedule mode', metavar='STR', type=str, default=None, show_default=True)
@click.option('--steps', 'num_steps', help='Number of reverse sampling steps N (Section 6.1.1: 5)', metavar='INT', type=click.IntRange(min=1), default=18, show_default=True)
@click.option('--sigma_min', help='Minimum noise SD sigma_min', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True))
@click.option('--sigma_max', help='Maximum noise SD override', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True))
@click.option('--rho', help='Schedule warping exponent gamma (Eq. 28)', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=7, show_default=True)
@click.option('--solver', help='ODE solver (Section 2.3: euler)', metavar='heun|euler', type=click.Choice(['heun', 'euler']), default='heun', show_default=True)
@click.option('--S_churn', 'S_churn', help='Stochasticity strength', metavar='FLOAT', type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--S_min', 'S_min', help='Stoch. min noise level', metavar='FLOAT', type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--S_max', 'S_max', help='Stoch. max noise level', metavar='FLOAT', type=click.FloatRange(min=0), default='inf', show_default=True)
@click.option('--S_noise', 'S_noise', help='Stoch. noise inflation', metavar='FLOAT', type=float, default=1, show_default=True)
@click.option('--stop_sigma', help='Early stop threshold', type=float, default=0.0, show_default=True)
@click.option('--data_norm', help='Additional normalization factor (if not already applied in dataset)', type=float, default=1.0, show_default=True)
@click.option('--allow_tf32', is_flag=True)
@click.option('--bf16', help='Enable bfloat16 mixed precision for model computation', is_flag=True)
def main(**kwargs):
    dist.init()

    device = torch.device('cuda')
    opt = dnnlib.EasyDict(kwargs)

    if dist.get_rank() != 0:
        torch.distributed.barrier()

    torch.backends.cudnn.allow_tf32 = bool(opt.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(opt.allow_tf32)

    if opt.noise_type == 'static':
        noise_generator = static_noise_generator
    elif opt.noise_type == 'boosted':
        noise_generator = boosted_noise_generator
    else:
        raise ValueError(f"Unsupported noise type: {opt.noise_type}")

    data_norm = opt.data_norm

    # Load pretrained denoiser D_theta.
    dist.print0(f'Loading network from "{opt.network_pkl}"...')
    if "pkl" in opt.network_pkl:
        data = save_utils.load_pkl(opt.network_pkl, verbose=(dist.get_rank() == 0))
        net = data['ema'].to(device)
        if opt.config_json is not None:
            with open(opt.config_json, "r", encoding="utf-8") as f:
                train_opts = json.load(f)
        else:
            config_filepath = os.path.join(os.path.dirname(opt.network_pkl), 'training_options.json')
            assert os.path.isfile(config_filepath), f'Cannot find config file at {config_filepath}'
            dist.print0(f'Loading config from "{config_filepath}"...')
            with open(config_filepath, "r", encoding="utf-8") as f:
                train_opts = json.load(f)

        if hasattr(net, 'noise_scheduler'):
            net.scheduler_mode = 'no_nn_scheduler'
            net.noise_scheduler.scheduler_mode = 'no_nn_scheduler'
        elif hasattr(getattr(net, 'module', None), 'noise_scheduler'):
            net.module.scheduler_mode = 'no_nn_scheduler'
            net.module.noise_scheduler.scheduler_mode = 'no_nn_scheduler'
    else:
        print("non pkl file is not supported yet.")
        exit(1)

    if dist.get_rank() == 0:
        torch.distributed.barrier()

    dataset_kwargs = dnnlib.EasyDict(**train_opts['dataset_kwargs'])
    dataset_kwargs.path = opt.data
    dataset_kwargs.corruption_probability_per_image = 0.0  # Test noise is injected per SNR_obs below.
    dataset_kwargs.dataset_keep_percentage = opt.data_keep_ratio
    dataset_kwargs.must_contain = opt.must_contain
    dataset_kwargs.must_not_contain = opt.must_not_contain
    if opt.flip_dataset:
        dataset_kwargs.flip_keep_dataset = True

    dataset_kwargs.additive_noise_sigma = 0.0
    dataset_kwargs.multiply_noise_sigma = 1.0
    dataset_kwargs.only_additive_noise = False  # Preserve empirical Sigma_orig for boosted_noise_generator.
    dataset_kwargs.noise_mean_flag = False
    dataset_kwargs.snr_range = None
    dataset_kwargs.sigma_est_samples = None

    data_loader_kwargs = dnnlib.EasyDict(pin_memory=True, num_workers=8, prefetch_factor=4)
    data_loader_kwargs.collate_fn = torch.utils.data.default_collate

    dist.print0('Loading dataset...')
    dataset_obj = renewRfProcessedDataset(**dataset_kwargs)
    test_dataset_size = len(dataset_obj)
    dist_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset_obj, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False
    )
    dataloader_obj = torch.utils.data.DataLoader(
        dataset=dataset_obj, sampler=dist_sampler, batch_size=opt.batch_size, **data_loader_kwargs
    )

    test_snr_bounds = [float(x) for x in opt.test_SNR_range.split(',')]
    snr_obs_steps = np.arange(test_snr_bounds[0], test_snr_bounds[1] + opt.test_SNR_step, opt.test_SNR_step)
    snr_obs_ratios = dB_to_ratio(snr_obs_steps)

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

    with torch.inference_mode(True):
        snr_rec_sum_dist = torch.zeros(snr_obs_ratios.shape[0], device=device)
        for dataset_item in tqdm.tqdm(dataloader_obj, unit='iter', disable=(dist.get_rank() != 0)):
            y_ref = dataset_item["image"].to(device)
            sigma_orig = dataset_item["sigma"].to(device)

            y_ref_norm = y_ref / data_norm
            sigma_orig_norm = sigma_orig / data_norm

            complex_axis = None
            if 'axis_name' in dataset_item:
                for axis_idx, axis_name in enumerate(dataset_item['axis_name']):
                    axis_str = axis_name[0] if isinstance(axis_name, (list, tuple)) else axis_name
                    if isinstance(axis_str, str) and ('complex' in axis_str):
                        complex_axis = axis_idx
                        break

            if complex_axis is not None:
                batched_complex_axis = complex_axis + 1
                real_part, imag_part = torch.chunk(y_ref_norm, 2, dim=batched_complex_axis)
                y_complex = torch.complex(real_part, imag_part)
            else:
                y_complex = y_ref_norm

            signal_power = torch.mean(
                torch.real(y_complex * torch.conj(y_complex)),
                dim=tuple(range(1, y_complex.ndim)),
            )

            for idx, snr_obs_ratio in enumerate(snr_obs_ratios):
                if complex_axis is not None:
                    target_sigma = (1 / (snr_obs_ratio * 2) * signal_power) ** 0.5
                else:
                    target_sigma = (1 / snr_obs_ratio * signal_power) ** 0.5

                x_noisy, _, sigma_eval = noise_generator(y_ref_norm, sigma_orig_norm, target_sigma)

                if opt.padding_power2:
                    padded_x, _, original_shape = pad_collate_fn(x_noisy)
                    target_shape = (1,) + tuple(padded_x.shape[1:])
                    input_original_shape = torch.tensor(tuple(original_shape[0])).unsqueeze(0)
                    padding_mask = padding_mask_from_original_shape(input_original_shape, target_shape)
                else:
                    padded_x = x_noisy
                    original_shape = [x_noisy.shape[1:] for _ in range(x_noisy.shape[0])]
                    padding_mask = 1

                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=opt.bf16):
                    y_hat, _ = edm_sampler(
                        net,
                        latents=padded_x,
                        sigma_max=sigma_eval,
                        padding_mask=padding_mask,
                        latents_already_noisy=True,
                        **sampler_kwargs,
                    )

                mask_slice = (slice(0, y_hat.shape[0]),) + tuple(slice(0, dim) for dim in original_shape[0])
                y_hat = y_hat[mask_slice].to(y_ref.dtype) * data_norm

                snr_rec_ratio = cal_SNR(y_hat, y_ref, complex_axis=complex_axis)
                snr_rec_sum_dist[idx] += torch.sum(snr_rec_ratio)

        if dist.get_rank() == 0:
            gathered_snr_sums = [torch.zeros_like(snr_rec_sum_dist, dtype=torch.float32, device=device) for _ in range(dist.get_world_size())]
        else:
            gathered_snr_sums = None

        torch.distributed.gather(snr_rec_sum_dist, gather_list=gathered_snr_sums, dst=0)

        results_rows = []
        if dist.get_rank() == 0:
            total_snr_rec_sum = sum(gathered_snr_sums)

            dist.print0("\n=== Denoising Test Results ===")
            for idx, snr_obs_db in enumerate(snr_obs_steps):
                mean_snr_rec_ratio = total_snr_rec_sum[idx] / test_dataset_size
                snr_rec_db = ratio_to_dB(mean_snr_rec_ratio.item())

                results_rows.append({
                    "Input SNR": snr_obs_db,
                    "Output SNR": snr_rec_db,
                })
                dist.print0(
                    f"Input SNR: {snr_obs_db:>5.1f} dB  ->  Mean Output SNR (Ratio): "
                    f"{dB_to_ratio(snr_rec_db):>8.4f} ({snr_rec_db:>7.4f} dB)"
                )

            if opt.output:
                import pandas as pd

                out_path = opt.output
                if out_path.endswith('.csv'):
                    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
                else:
                    os.makedirs(out_path, exist_ok=True)
                    out_path = os.path.join(out_path, 'predict_SNR_result.csv')

                pd.DataFrame(results_rows).to_csv(out_path, index=False)
                dist.print0(f"Saved SNR results to {out_path}")

                opt_out_path = out_path.replace('.csv', '_opt.json')
                with open(opt_out_path, 'w', encoding='utf-8') as f:
                    json.dump(dict(opt), f, indent=4)
                dist.print0(f"Saved options to {opt_out_path}")

        dist.destroy_process_group()


if __name__ == "__main__":
    main()
