"""Simulated FDD Downlink CSI Prediction Evaluation (Section 7.2).

Evaluates conditional diffusion models D_theta(x_{DL,t}; Sigma_t, y_UL) predicting
downlink CSI y_DL (26 subcarriers) conditioned on clean uplink CSI y_UL (26 subcarriers)
over all frames of the RENEW Argos test dataset using N-step reverse sampling (Eq. 7-8).
"""

import json
import os

import click
import dnnlib
import numpy as np
import torch
import tqdm

from denoising_tester import (
    boosted_noise_generator,
    cal_SNR,
    dB_to_ratio,
    pad_collate_fn,
    ratio_to_dB,
    static_noise_generator,
)
from torch_utils import distributed as dist
from torch_utils import save_utils
from training.dataset import renewRfProcessedDataset
from training.sampler import inference_edm_sampler as edm_sampler
from training.sampler import padding_mask_from_original_shape


@click.command()
@click.option('--batch', '--batch_size', 'batch_size', default=64, type=click.IntRange(min=1), show_default=True, help='Batch size for testing the sampler.')
@click.option('--network', '--network_pkl', 'network_pkl', help='Network pickle filename', metavar='PATH|URL', type=str, required=True)
@click.option('--config_json', help='Network config json filename', metavar='PATH|URL', type=str, default=None, show_default=True)
@click.option('--seed', help='Random seed', metavar='INT', type=int, default=11454, show_default=True)
@click.option('--subdirs', help='Create subdirectory for every 1000 seeds', is_flag=True)
@click.option('--output', help='Output directory or file path for saving CSV/CDF results.', type=str, default=None)

@click.option('--data', help='Path to the RENEW test dataset', metavar='DIR', type=str, required=True)
@click.option('--data_keep_ratio', help='Dataset keep ratio', metavar='FLOAT', type=float, default=1.0, show_default=True)
@click.option('--must_contain', help='Dataset filename filter (must contain)', metavar='STR', type=str, default=None, show_default=True)
@click.option('--must_not_contain', help='Dataset filename filter (must not contain)', metavar='STR', type=str, default=None, show_default=True)
@click.option('--flip_dataset', help='Use held-out split from dataset_keep_ratio', is_flag=True)
@click.option('--padding_power2', is_flag=True)

@click.option('--noise_type', help='Noise distribution type for optional uplink condition noise', metavar='static|boosted', type=click.Choice(['static', 'boosted']), default='static', show_default=True)
@click.option('--cond_SNR_dB', 'cond_snr_db', help='Optional SNR (dB) to add noise to conditioning uplink CSI (y_UL). None = clean y_UL (Section 7.2).', type=float, default=None, show_default=True)
@click.option('--additive_noise_sigma', help='Optional additive noise sigma on conditioning uplink CSI (y_UL).', type=float, default=None, show_default=True)
@click.option('--multiply_noise_sigma', help='Legacy multiplier option (unused)', type=float, default=None, show_default=True)
@click.option('--only_additive_noise', help='Legacy compatibility flag', is_flag=True)

@click.option('--force_no_nn_scheduler', help='Compatibility flag for Interp-Schedule', is_flag=True)
@click.option('--scheduler_mode', help='Compatibility flag for Interp-Schedule', metavar='STR', type=str, default=None, show_default=True)
@click.option('--steps', 'num_steps', help='Number of reverse sampling steps N (Section 7.2: 5)', metavar='INT', type=click.IntRange(min=1), default=18, show_default=True)
@click.option('--sigma_min', help='Minimum noise SD sigma_min', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True))
@click.option('--sigma_max', help='Maximum noise SD sigma_max', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True))
@click.option('--rho', help='Schedule warping exponent gamma (Eq. 7)', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=7, show_default=True)
@click.option('--solver', help='ODE solver (Section 7.2: euler)', metavar='heun|euler', type=click.Choice(['heun', 'euler']), default='heun', show_default=True)
@click.option('--S_churn', 'S_churn', help='Stochasticity strength', metavar='FLOAT', type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--S_min', 'S_min', help='Stoch. min noise level', metavar='FLOAT', type=click.FloatRange(min=0), default=0, show_default=True)
@click.option('--S_max', 'S_max', help='Stoch. max noise level', metavar='FLOAT', type=click.FloatRange(min=0), default='inf', show_default=True)
@click.option('--S_noise', 'S_noise', help='Stoch. noise inflation', metavar='FLOAT', type=float, default=1, show_default=True)
@click.option('--stop_sigma', help='Early stop threshold', type=float, default=0.0, show_default=True)
@click.option('--cdf_points', help='Number of quantile points to save in CDF CSV (0 = all samples).', type=click.IntRange(min=0), default=1001, show_default=True)
@click.option('--data_norm', help='Additional normalization factor', type=float, default=1.0, show_default=True)
@click.option('--allow_tf32', is_flag=True)
@click.option('--bf16', help='Enable bfloat16 mixed precision for model computation', is_flag=True)
def main(**kwargs):
    dist.init()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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

    # Load pretrained conditional denoiser D_theta(x_{DL,t}; Sigma_t, y_UL).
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
    dataset_kwargs.dataset_keep_percentage = opt.data_keep_ratio
    dataset_kwargs.must_contain = opt.must_contain
    dataset_kwargs.must_not_contain = opt.must_not_contain
    if opt.flip_dataset:
        dataset_kwargs.flip_keep_dataset = True

    # Load reference target downlink (y_DL) and conditioning uplink (y_UL) cleanly.
    dataset_kwargs.corruption_probability_per_image = 0.0
    dataset_kwargs.additive_noise_sigma = 0.0
    dataset_kwargs.multiply_noise_sigma = 1.0
    dataset_kwargs.only_additive_noise = False
    dataset_kwargs.noise_mean_flag = False
    dataset_kwargs.snr_range = None
    dataset_kwargs.sigma_est_samples = None
    dataset_kwargs.expand_all_frames = True  # Evaluate all F frames across every test file.

    data_loader_kwargs = dnnlib.EasyDict(pin_memory=True, num_workers=4, prefetch_factor=2)
    data_loader_kwargs.collate_fn = torch.utils.data.default_collate
    rnd_gen = torch.Generator(device=device).manual_seed(opt.seed)

    dist.print0('Loading dataset...')
    dataset_obj = renewRfProcessedDataset(**dataset_kwargs)
    test_dataset_size = len(dataset_obj)
    dist.print0(f'Total evaluation frames (N_files * F): {test_dataset_size}')

    dist_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset_obj, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False
    )
    dataloader_obj = torch.utils.data.DataLoader(
        dataset=dataset_obj, sampler=dist_sampler, batch_size=opt.batch_size, **data_loader_kwargs
    )

    sampler_kwargs = {
        'num_steps': opt.num_steps,
        'sigma_min': opt.sigma_min,
        'sigma_max': opt.sigma_max,
        'rho': opt.rho,
        'solver': opt.solver,
        'S_churn': opt.S_churn,
        'S_min': opt.S_min,
        'S_max': opt.S_max,
        'S_noise': opt.S_noise,
        'stop_sigma': opt.stop_sigma,
    }
    sampler_kwargs = {k: v for k, v in sampler_kwargs.items() if v is not None}

    num_step_evals = opt.num_steps if opt.solver == 'euler' else max(1, opt.num_steps * 2 - 1)
    snr_rec_sum_dist = torch.tensor(0.0, dtype=torch.float64, device=device)
    snr_rec_step_sum_dist = torch.zeros(num_step_evals, dtype=torch.float64, device=device)
    local_snr_ratios = []
    local_step_snr_ratios = [[] for _ in range(num_step_evals)]
    local_sample_count = 0

    with torch.inference_mode(True):
        pbar = tqdm.tqdm(
            dataloader_obj,
            total=len(dataloader_obj),
            desc="Downlink CSI Prediction Eval",
            unit="batch",
            dynamic_ncols=True,
            disable=(dist.get_rank() != 0),
        )
        for dataset_item in pbar:
            y_dl = dataset_item["image"].to(device)
            y_ul = dataset_item["label"].to(device)
            sigma_orig = dataset_item["sigma"].to(device)

            y_dl_norm = y_dl / data_norm
            y_ul_norm = y_ul / data_norm
            sigma_orig_norm = sigma_orig / data_norm

            complex_axis = None
            if 'axis_name' in dataset_item:
                for idx, axis_name in enumerate(dataset_item['axis_name']):
                    axis_str = axis_name[0] if isinstance(axis_name, (list, tuple)) else axis_name
                    if isinstance(axis_str, str) and ('complex' in axis_str):
                        complex_axis = idx
                        break
            if complex_axis is None and dataset_kwargs.get('complex_merge_axis') is not None:
                complex_axis = int(dataset_kwargs.complex_merge_axis)

            # Conditioning uplink CSI y_UL (kept clean in Section 7.2 unless optional noise flags are set).
            cond_y_ul = y_ul_norm
            if opt.cond_snr_db is not None:
                if complex_axis is not None:
                    batched_complex_axis = complex_axis + 1
                    real_part, imag_part = torch.chunk(y_ul_norm, 2, dim=batched_complex_axis)
                    complex_cond = torch.complex(real_part, imag_part)
                else:
                    complex_cond = y_ul_norm
                cond_power = torch.mean(
                    torch.real(complex_cond * torch.conj(complex_cond)),
                    dim=tuple(range(1, complex_cond.ndim)),
                )
                ratio_snr = dB_to_ratio(opt.cond_snr_db)
                if complex_axis is not None:
                    sigma_cond = (1.0 / (ratio_snr * 2.0) * cond_power) ** 0.5
                else:
                    sigma_cond = (1.0 / ratio_snr * cond_power) ** 0.5
                cond_y_ul, _, _ = noise_generator(y_ul_norm, sigma_orig_norm, sigma_cond)
            elif opt.additive_noise_sigma is not None and opt.additive_noise_sigma > 0.0:
                sigma_cond = torch.full(
                    (y_ul_norm.shape[0],),
                    float(opt.additive_noise_sigma) / data_norm,
                    device=device,
                    dtype=y_ul_norm.dtype,
                )
                cond_y_ul, _, _ = noise_generator(y_ul_norm, sigma_orig_norm, sigma_cond)

            latents = torch.randn(
                y_dl_norm.shape,
                generator=rnd_gen,
                device=device,
                dtype=y_dl_norm.dtype,
            )

            if opt.padding_power2:
                padded_latents, padded_cond, original_shape = pad_collate_fn(latents, cond_y_ul)
                target_shape = (1,) + tuple(padded_latents.shape[1:])
                input_original_shape = original_shape[0:1]
                padding_mask = padding_mask_from_original_shape(input_original_shape, target_shape)
            else:
                padded_latents = latents
                padded_cond = cond_y_ul
                original_shape = [latents.shape[1:] for _ in range(latents.shape[0])]
                padding_mask = 1

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=opt.bf16):
                y_dl_hat, y_dl_hat_steps = edm_sampler(
                    net,
                    latents=padded_latents,
                    class_labels=padded_cond,
                    padding_mask=padding_mask,
                    **sampler_kwargs,
                )

            mask_slice = (slice(0, y_dl_hat.shape[0]),) + tuple(slice(0, int(dim)) for dim in original_shape[0])
            y_dl_hat = y_dl_hat[mask_slice].to(y_dl.dtype) * data_norm

            snr_rec_ratio = cal_SNR(y_dl_hat, y_dl, complex_axis=complex_axis)
            snr_rec_f64 = snr_rec_ratio.detach().to(torch.float64)
            batch_snr_sum = torch.sum(snr_rec_f64)
            snr_rec_sum_dist += batch_snr_sum
            local_snr_ratios.append(snr_rec_f64.cpu())
            local_sample_count += int(y_dl.shape[0])

            for i, y_dl_step in enumerate(y_dl_hat_steps):
                if i >= num_step_evals:
                    break
                y_dl_step = y_dl_step[mask_slice].to(y_dl.dtype) * data_norm
                snr_step_ratio = cal_SNR(y_dl_step, y_dl, complex_axis=complex_axis)
                snr_step_f64 = snr_step_ratio.detach().to(torch.float64)
                snr_rec_step_sum_dist[i] += torch.sum(snr_step_f64)
                local_step_snr_ratios[i].append(snr_step_f64.cpu())

            if dist.get_rank() == 0 and local_sample_count > 0:
                batch_snr_db = float(ratio_to_dB(max((batch_snr_sum / y_dl.shape[0]).item(), 1e-12)))
                running_snr_db = float(ratio_to_dB(max((snr_rec_sum_dist / local_sample_count).item(), 1e-12)))
                pbar.set_postfix(
                    samples=local_sample_count,
                    batch_SNR=f"{batch_snr_db:.2f}dB",
                    avg_SNR=f"{running_snr_db:.2f}dB",
                )

        # Gather per-sample SNR_rec across ranks for exact average and ECDF computation.
        local_snr_tensor = torch.cat(local_snr_ratios, dim=0).to(device) if local_snr_ratios else torch.empty(0, dtype=torch.float64, device=device)
        active_step_lists = [step_list for step_list in local_step_snr_ratios if len(step_list) > 0]
        actual_num_steps = len(active_step_lists)
        if actual_num_steps > 0:
            local_step_tensor = torch.stack([torch.cat(step_list, dim=0) for step_list in active_step_lists], dim=0).to(device)
        else:
            local_step_tensor = torch.empty((0, local_snr_tensor.shape[0]), dtype=torch.float64, device=device)

        if dist.get_world_size() > 1:
            gathered_snr = [torch.zeros_like(local_snr_tensor) for _ in range(dist.get_world_size())]
            torch.distributed.all_gather(gathered_snr, local_snr_tensor)
            all_snr_ratios_tensor = torch.stack(gathered_snr, dim=1).reshape(-1)[:test_dataset_size]

            if actual_num_steps > 0:
                gathered_steps = [torch.zeros_like(local_step_tensor) for _ in range(dist.get_world_size())]
                torch.distributed.all_gather(gathered_steps, local_step_tensor)
                all_step_snr_ratios_tensor = torch.stack(gathered_steps, dim=2).reshape(actual_num_steps, -1)[:, :test_dataset_size]
            else:
                all_step_snr_ratios_tensor = torch.empty((0, test_dataset_size), dtype=torch.float64, device=device)
        else:
            all_snr_ratios_tensor = local_snr_tensor[:test_dataset_size]
            all_step_snr_ratios_tensor = local_step_tensor[:, :test_dataset_size]

        if dist.get_rank() == 0:
            all_snr_ratios_np = all_snr_ratios_tensor.cpu().numpy()
            all_snr_db_np = ratio_to_dB(np.maximum(all_snr_ratios_np, 1e-12))

            mean_snr_ratio = float(np.mean(all_snr_ratios_np))
            out_snr_db = float(ratio_to_dB(max(mean_snr_ratio, 1e-12)))

            all_step_snr_ratios_np = all_step_snr_ratios_tensor.cpu().numpy()
            all_step_snr_db_np = ratio_to_dB(np.maximum(all_step_snr_ratios_np, 1e-12))
            mean_step_snr_ratio = np.mean(all_step_snr_ratios_np, axis=1) if actual_num_steps > 0 else np.array([])
            out_step_snr_db = ratio_to_dB(np.maximum(mean_step_snr_ratio, 1e-12)) if actual_num_steps > 0 else np.array([])

            num_total = len(all_snr_db_np)
            sorted_snr_db = np.sort(all_snr_db_np)
            sorted_snr_ratio = np.sort(all_snr_ratios_np)
            sorted_step_snr_db = np.sort(all_step_snr_db_np, axis=1) if actual_num_steps > 0 else np.empty((0, num_total))
            ecdf_prob = np.arange(1, num_total + 1, dtype=np.float64) / float(max(num_total, 1))

            percentiles_keys = [1, 5, 10, 25, 50, 75, 90, 95, 99]
            pct_vals = np.percentile(all_snr_db_np, percentiles_keys)
            pct_dict = {p: float(v) for p, v in zip(percentiles_keys, pct_vals)}
            sample_db_mean = float(np.mean(all_snr_db_np))
            sample_db_std = float(np.std(all_snr_db_np))
            sample_db_min = float(sorted_snr_db[0])
            sample_db_max = float(sorted_snr_db[-1])

            dist.print0("\n=== Downlink CSI Prediction Test Results ===")
            dist.print0(f"Total evaluated samples : {num_total}")
            dist.print0(f"Final SNR average (Ratio): {mean_snr_ratio:>8.4f} ({out_snr_db:>7.4f} dB)")
            dist.print0(
                f"Sample SNR (dB) stats    : Mean={sample_db_mean:.2f} dB, Std={sample_db_std:.2f} dB, "
                f"Median(P50)={pct_dict[50]:.2f} dB, IQR(P25~P75)=[{pct_dict[25]:.2f}, {pct_dict[75]:.2f}] dB, "
                f"P5~P95=[{pct_dict[5]:.2f}, {pct_dict[95]:.2f}] dB"
            )
            dist.print0(f"Final SNR step average (dB): {out_step_snr_db}")

            if opt.output:
                import pandas as pd

                out_path = opt.output
                if out_path.endswith('.csv'):
                    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
                else:
                    os.makedirs(out_path, exist_ok=True)
                    out_path = os.path.join(out_path, 'updownlink_SNR_result.csv')

                res_row = {
                    "Cond_SNR_dB": opt.cond_snr_db if opt.cond_snr_db is not None else "Clean",
                    "Output_SNR_Ratio": mean_snr_ratio,
                    "Output_SNR_dB": out_snr_db,
                    "Sample_SNR_dB_Mean": sample_db_mean,
                    "Sample_SNR_dB_Std": sample_db_std,
                    "Min_SNR_dB": sample_db_min,
                    "P1_SNR_dB": pct_dict[1],
                    "P5_SNR_dB": pct_dict[5],
                    "P10_SNR_dB": pct_dict[10],
                    "P25_SNR_dB": pct_dict[25],
                    "P50_Median_SNR_dB": pct_dict[50],
                    "P75_SNR_dB": pct_dict[75],
                    "P90_SNR_dB": pct_dict[90],
                    "P95_SNR_dB": pct_dict[95],
                    "P99_SNR_dB": pct_dict[99],
                    "Max_SNR_dB": sample_db_max,
                }
                for step_idx, step_db in enumerate(out_step_snr_db):
                    res_row[f"Step_{step_idx}_SNR_dB"] = float(step_db)

                pd.DataFrame([res_row]).to_csv(out_path, index=False)
                dist.print0(f"Saved SNR summary results to {out_path}")

                if opt.cdf_points == 0 or num_total <= opt.cdf_points:
                    cdf_prob = ecdf_prob
                    cdf_pct = ecdf_prob * 100.0
                    cdf_snr_db = sorted_snr_db
                    cdf_snr_ratio = sorted_snr_ratio
                    cdf_step_snr_db = sorted_step_snr_db
                else:
                    cdf_prob = np.linspace(0.0, 1.0, opt.cdf_points, dtype=np.float64)
                    cdf_pct = cdf_prob * 100.0
                    cdf_snr_db = np.quantile(sorted_snr_db, cdf_prob)
                    cdf_snr_ratio = np.quantile(sorted_snr_ratio, cdf_prob)
                    cdf_step_snr_db = (
                        np.quantile(sorted_step_snr_db, cdf_prob, axis=1).T
                        if actual_num_steps > 0
                        else np.empty((0, opt.cdf_points))
                    )

                cdf_dict = {
                    "Cumulative_Probability": cdf_prob,
                    "Percentile": cdf_pct,
                    "Output_SNR_dB": cdf_snr_db,
                    "Output_SNR_Ratio": cdf_snr_ratio,
                }
                for step_idx in range(actual_num_steps):
                    cdf_dict[f"Step_{step_idx}_SNR_dB"] = cdf_step_snr_db[step_idx]

                cdf_csv_path = out_path.replace('.csv', '_cdf.csv')
                pd.DataFrame(cdf_dict).to_csv(cdf_csv_path, index=False)
                dist.print0(f"Saved CDF curve data ({len(cdf_prob)} points) to {cdf_csv_path}")

                cdf_npz_path = out_path.replace('.csv', '_cdf.npz')
                np.savez_compressed(
                    cdf_npz_path,
                    snr_db=all_snr_db_np,
                    snr_ratio=all_snr_ratios_np,
                    step_snr_db=all_step_snr_db_np,
                    sorted_snr_db=sorted_snr_db,
                    sorted_snr_ratio=sorted_snr_ratio,
                    sorted_step_snr_db=sorted_step_snr_db,
                    ecdf_prob=ecdf_prob,
                    cdf_grid_prob=cdf_prob,
                    cdf_grid_snr_db=cdf_snr_db,
                    cdf_grid_step_snr_db=cdf_step_snr_db,
                )
                dist.print0(f"Saved full per-sample & ECDF arrays (N={num_total}) to {cdf_npz_path}")

                opt_out_path = out_path.replace('.csv', '_opt.json')
                with open(opt_out_path, 'w', encoding='utf-8') as f:
                    json.dump(dict(opt), f, indent=4)
                dist.print0(f"Saved options to {opt_out_path}")

        if torch.distributed.is_initialized():
            torch.distributed.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
