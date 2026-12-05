# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Train diffusion models from noisy wireless CSI via Anisotropic Ambient Score Matching (A2SM)."""

import copy
import gc
import json
import os
import random
import re
import string
import warnings

import click
import dnnlib
import torch
import wandb

from torch_utils import distributed as dist
from training import training_loop
from training.dataset import (
    DEFAULT_SIGMA_ERROR_SEED,
    renewRfProcessedDataset,
    rf_augmentation_collate_fn,
)

warnings.filterwarnings('ignore', 'Grad strides do not match bucket view strides')

#----------------------------------------------------------------------------

DEFAULT_SIGMA_EST_SAMPLES = 52

ABLATION_MODES = {
    'a2sm': dict(dynamic_noise_sigma=True, no_asm=False, no_asm2=False, iso_asm_loss_only=False, max_sigma_clip=False, sigma_est_samples=None),
    'a2sm_maxclip': dict(dynamic_noise_sigma=True, no_asm=False, no_asm2=False, iso_asm_loss_only=False, max_sigma_clip=True, sigma_est_samples=None),
    'a2sm_inaccurate_sigma': dict(dynamic_noise_sigma=True, no_asm=False, no_asm2=False, iso_asm_loss_only=False, max_sigma_clip=False, sigma_est_samples=DEFAULT_SIGMA_EST_SAMPLES),
    'no_asm': dict(dynamic_noise_sigma=True, no_asm=True, no_asm2=False, iso_asm_loss_only=False, max_sigma_clip=False, sigma_est_samples=None),
    'no_asm_loss_only': dict(dynamic_noise_sigma=True, no_asm=False, no_asm2=True, iso_asm_loss_only=False, max_sigma_clip=False, sigma_est_samples=None),
    'iso_asm': dict(dynamic_noise_sigma=False, no_asm=False, no_asm2=False, iso_asm_loss_only=False, max_sigma_clip=False, sigma_est_samples=None),
    'iso_asm_inaccurate_sigma': dict(dynamic_noise_sigma=False, no_asm=False, no_asm2=False, iso_asm_loss_only=False, max_sigma_clip=False, sigma_est_samples=DEFAULT_SIGMA_EST_SAMPLES),
    'iso_asm_loss_only': dict(dynamic_noise_sigma=True, no_asm=False, no_asm2=False, iso_asm_loss_only=True, max_sigma_clip=False, sigma_est_samples=None),
}


def resolve_ablation_options(opts, cli_sources=None):
    """Apply --ablation preset overrides to opts and return conflict warnings."""
    ablation = (opts.get('ablation') or 'default').lower()
    if ablation != 'default' and ablation not in ABLATION_MODES:
        raise ValueError(f'Unknown ablation mode: {ablation}')
    opts.ablation = ablation
    if ablation == 'default':
        opts.iso_asm_loss_only = False
        opts.max_sigma_clip = False
        opts.sigma_est_samples = opts.get('sigma_est_samples', None)
        return []

    target = ABLATION_MODES[ablation]
    warnings_list = []
    for key in ('dynamic_noise_sigma', 'no_asm', 'no_asm2'):
        was_explicit = bool(cli_sources.get(key, False)) if cli_sources is not None else bool(opts.get(key, False))
        cur_val = bool(opts.get(key, False))
        if was_explicit and cur_val != target[key]:
            warnings_list.append(
                f"Warning: --ablation={ablation} overrides --{key}={cur_val} -> {target[key]}"
            )
        opts[key] = target[key]
    opts.iso_asm_loss_only = target['iso_asm_loss_only']
    opts.max_sigma_clip = target['max_sigma_clip']

    sigma_was_explicit = (
        bool(cli_sources.get('sigma_est_samples', False))
        if cli_sources is not None
        else (opts.get('sigma_est_samples', None) is not None)
    )
    if not sigma_was_explicit:
        opts.sigma_est_samples = target['sigma_est_samples']
    return warnings_list


#----------------------------------------------------------------------------
# Parse a comma separated list of numbers or ranges and return a list of ints.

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


#----------------------------------------------------------------------------

@click.command()

# Main options.
@click.option('--task',          help='Current task (RENEW)', metavar='STR', type=click.Choice(['RENEW']), default='RENEW', show_default=True)
@click.option('--outdir',        help='Where to save the results', metavar='DIR', type=str, required=True)
@click.option('--data',          help='Path to the RENEW Argos CSI dataset', metavar='DIR', type=str, required=True)
@click.option('--cond',          help='Enable uplink-conditioned FDD downlink CSI prediction (Section 7.2)', metavar='BOOL', type=bool, default=False, show_default=True)
@click.option('--arch',          help='U-Net architecture preset', metavar='ddpmpp|ddpmpp_256|ddpmpp_192|ddpmpp_64|ddpmpp_32', type=click.Choice(['ddpmpp', 'ddpmpp_256', 'ddpmpp_192', 'ddpmpp_64', 'ddpmpp_32']), default='ddpmpp', show_default=True)
@click.option('--precond',       help='Training loss / schedule type', metavar='edm|edm_with_scheduler', type=click.Choice(['edm', 'edm_with_scheduler']), default='edm', show_default=True)
@click.option('--real_precond',  help='Preconditioning wrapper', metavar='edm|edm_with_scheduler', type=click.Choice(['edm', 'edm_with_scheduler']), default='edm', show_default=True)
@click.option('--no_asm',        help='EDM baseline: ignore observed noise (Sigma_nu = 0)', is_flag=True)
@click.option('--no_asm2',       help='EDM (A2SM Fwd) ablation: A2SM forward process with standard EDM loss', is_flag=True)
@click.option('--ablation',      help='Ablation preset: default, a2sm, a2sm_maxclip, a2sm_inaccurate_sigma, no_asm, no_asm_loss_only, iso_asm, iso_asm_inaccurate_sigma, iso_asm_loss_only', type=click.Choice(['default', 'a2sm', 'a2sm_maxclip', 'a2sm_inaccurate_sigma', 'no_asm', 'no_asm_loss_only', 'iso_asm', 'iso_asm_inaccurate_sigma', 'iso_asm_loss_only'], case_sensitive=False), default='default', show_default=True)
@click.option('--sigma_est_samples', help='Number of active subcarriers C for Scaled Chi(df=2C) Sigma_nu estimation error (Appendix E.3; defaults to 52 in *_inaccurate_sigma ablations).', metavar='INT', type=click.IntRange(min=1), default=None, show_default=True)
@click.option('--sigma_error_seed',  help='Deterministic seed for Scaled Chi Sigma_nu estimation error.', metavar='INT', type=int, default=DEFAULT_SIGMA_ERROR_SEED, show_default=True)
@click.option('--must_contain',      help='Dataset filename filter (must contain)', metavar='STR', type=str, default=None, show_default=True)
@click.option('--must_not_contain',  help='Dataset filename filter (must not contain)', metavar='STR', type=str, default=None, show_default=True)

# Hyperparameters (Table 2).
@click.option('--duration',      help='Training duration in millions of seen samples', metavar='MIMG', type=click.FloatRange(min=0, min_open=True), default=150, show_default=True)
@click.option('--batch',         help='Total batch size', metavar='INT', type=click.IntRange(min=1), default=256, show_default=True)
@click.option('--batch-gpu',     help='Limit batch size per GPU', metavar='INT', type=click.IntRange(min=1))
@click.option('--cbase',         help='Base channel multiplier override', metavar='INT', type=int)
@click.option('--cres',          help='Channels per resolution override', metavar='LIST', type=parse_int_list)
@click.option('--lr',            help='Learning rate', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=2e-4, show_default=True)
@click.option('--weight_decay',  help='Weight decay', metavar='FLOAT', type=click.FloatRange(min=0, min_open=False), default=0.0, show_default=True)
@click.option('--ema',           help='EMA half-life', metavar='MIMG', type=click.FloatRange(min=0), default=0.5, show_default=True)
@click.option('--dropout',       help='Dropout probability', metavar='FLOAT', type=click.FloatRange(min=0, max=1), default=0.05, show_default=True)
@click.option('--label_dropout', help='Conditioning dropout probability', metavar='FLOAT', type=click.FloatRange(min=0, max=1), default=0.0, show_default=True)
@click.option('--attn_scale',    help='Attention scale (temperature scaling factor)', metavar='FLOAT', type=float, default=1.0, show_default=True)
@click.option('--grad_clip',     help='Gradient clipping threshold', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=1e8, show_default=True)
@click.option('--lr_rampup_kimg', help='LR rampup in kimg', metavar='INT', type=click.IntRange(min=0, min_open=True), default=10000, show_default=True)

# Performance-related.
@click.option('--fp16',          help='Enable bfloat16 mixed-precision training', metavar='BOOL', type=bool, default=False, show_default=True)
@click.option('--allow_tf32',    help='Enable TF32 Tensor Core precision', is_flag=True)
@click.option('--ls',            help='Loss scaling', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=1, show_default=True)
@click.option('--bench',         help='Enable cuDNN benchmarking', metavar='BOOL', type=bool, default=True, show_default=True)
@click.option('--cache',         help='Cache dataset in CPU memory', metavar='BOOL', type=bool, default=True, show_default=True)
@click.option('--workers',       help='DataLoader worker processes', metavar='INT', type=click.IntRange(min=1), default=1, show_default=True)
@click.option('--compile', 'compile_network', help='Enable torch.compile for the training network', is_flag=True, default=False)
@click.option('--compile_mode',  help='torch.compile mode', metavar='default|reduce-overhead|max-autotune', type=click.Choice(['default', 'reduce-overhead', 'max-autotune']), default='default', show_default=True)

# I/O-related.
@click.option("--expr_id",       help="Experiment ID", type=str, default="test")
@click.option('--desc',          help='String to include in result dir name', metavar='STR', type=str)
@click.option('--nosubdir',      help='Do not create a subdirectory for results', is_flag=True)
@click.option('--tick',          help='How often to print progress (kimg)', metavar='KIMG', type=click.IntRange(min=1), default=50, show_default=True)
@click.option('--snap',          help='How often to save snapshots (ticks)', metavar='TICKS', type=click.IntRange(min=1), default=50, show_default=True)
@click.option('--dump',          help='How often to dump training state (ticks)', metavar='TICKS', type=click.IntRange(min=1), default=500, show_default=True)
@click.option('--seed',          help='Random seed [default: random]', metavar='INT', type=int)
@click.option('--transfer',      help='Transfer learning from network pickle', metavar='PKL|URL', type=str)
@click.option('--resume',        help='Resume from previous training state', metavar='PT', type=str)
@click.option('--resume_options', help='Resume from previous training options JSON', metavar='JSON', type=str, default=None)
@click.option('-n', '--dry-run', help='Print training options and exit', is_flag=True)
@click.option('--temp_save',     help='Save intermediate checkpoints to a temporary directory', is_flag=True)

# RENEW CSI dataset & augmentation options (Section 5 & Appendix D).
@click.option('--view_as_complex', help='View CSI as complex tensor instead of stacked real/imag', type=bool, default=False, show_default=True)
@click.option('--complex_merge_axis', help='Axis to stack real/imag parts when view_as_complex=False (or "None")', type=str, default='0', show_default=True)
@click.option('--transpose',     help='Axis transpose order for (frame, antenna), e.g. "1,0" or "0,1"', type=str, default="0,1", show_default=True)
@click.option('--frame_res',     help='Number of time frames F per CSI window', type=int, default=14, show_default=True)
@click.option('--ant_res',       help='Number of antennas A per CSI window', type=int, default=8, show_default=True)
@click.option('--data_norm',     help='Fixed dataset normalization factor (Table 2: 1.888281)', type=float, default=1.0, show_default=True)
@click.option('--flip_aug_ratio', help='Probability of random antenna permutation augmentation', type=float, default=0.0, show_default=True)
@click.option('--phase_shift_aug_ratio', help='Probability of random phase shift augmentation', type=float, default=0.0, show_default=True)

# Observed noise synthesis options (Section 5, Eq. 25).
@click.option("--corruption_probability", help="Probability of corrupting each training sample", type=float, default=0.0)
@click.option("--sigma",         help="Legacy minimum sigma argument (unused; kept for CLI compatibility)", type=float, default=0.0)
@click.option('--dataset_keep_percentage', help='Fraction of dataset samples to keep', type=float, default=1.0, show_default=True)
@click.option('--additive_noise_sigma', help='Additive noise scaling factor sigma_additive in Eq. (25) (default 12.5 dB: 0.171)', type=float, default=0.0, show_default=True)
@click.option('--multiply_noise_sigma', help='Legacy multiplier argument (unused; kept for CLI compatibility)', type=float, default=1.0, show_default=True)
@click.option('--dynamic_noise_sigma', help='Preserve element-wise anisotropic Sigma_nu (False = Iso ASM scalar RMS)', is_flag=True, default=False)
@click.option('--not_dynamic_noise_sigma_model', help='Legacy compatibility flag (scalar RMS noise conditioning is always used)', is_flag=True, default=True)
@click.option('--noise_mean_alter_way', help='Legacy compatibility flag (Eq. 25 and RMS reduction are always used)', is_flag=True, default=True)
@click.option('--only_additive_noise', help='Treat injected Eq. (25) noise as the sole observed noise Sigma_nu (or zero Sigma_nu for Oracle)', is_flag=True)

# Consistency loss parameters (Algorithm 1 & Table 2).
@click.option("--consistency_batch_size", help="Consistency loss mini-batch size", type=int, default=32)
@click.option("--with_weight",   help="Apply EDM loss weight lambda(Sigma_t) to consistency loss", type=bool, default=False)
@click.option("--with_grad",     help="Backpropagate through stochastic consistency sampling", type=bool, default=True)
@click.option("--num_consistency_steps", help="Consistency sampling steps N_con (Table 2: 8)", type=int, default=6)
@click.option("--num_primes",    help="Consistency trajectory count K (Table 2: 6)", type=int, default=6)
@click.option("--consistency_coeff", help="Consistency loss weight lambda_con (Table 2: 1.0)", type=float, default=0.0)

# EDM / A2SM noise schedule parameters (Table 2 & Section 6.2.1).
@click.option('--p_mean',        help='Log-normal mean P_mean (Table 2: -1.60368 denoising, -1.2 FDD)', metavar='FLOAT', type=float, default=-1.2, show_default=True)
@click.option('--p_std',         help='Log-normal SD P_SD (Table 2: 1.2)', metavar='FLOAT', type=float, default=1.2, show_default=True)
@click.option('--sigma_data',    help='Normalized data SD sigma_data (Table 2: 0.5)', metavar='FLOAT', type=float, default=0.5, show_default=True)
@click.option('--rho',           help='Schedule warping exponent gamma for Interp-Schedule (default: 7.0)', metavar='FLOAT', type=float, default=7.0, show_default=True)
@click.option('--scheduler_mode', help='Scheduler mode for Interp-Schedule (Section 6.2.1)', metavar='no_nn_scheduler', type=click.Choice(['no_nn_scheduler']), default='no_nn_scheduler', show_default=True)

# Validation params.
@click.option('--validation_interval', help='Validation interval in ticks (-1 disables validation)', metavar='INT', type=click.IntRange(min=-1), default=50, show_default=True)
@click.option('--validation_iterations', help='Number of validation epochs per check', metavar='INT', type=click.IntRange(min=1), default=5, show_default=True)
@click.option('--validation_batch_size', help='Validation batch size', metavar='INT', type=click.IntRange(min=1), default=64, show_default=True)
@click.option('--validation_data', help='Path to validation dataset directory', metavar='DIR', type=str, default=None)

# Logging & debug.
@click.option('--wandb',         help='Log training progress to Weights & Biases', type=bool, default=True)
@click.option('--wandb_group',   help='Weights & Biases group name', type=str, default='Test')
@click.option('--debug_test',    help='Run quick debug verification loop', is_flag=True)

def main(**kwargs):
    """Train A2SM / Iso ASM / EDM diffusion models on RENEW Argos wireless CSI."""
    opts = dnnlib.EasyDict(kwargs)
    ctx = click.get_current_context(silent=True)
    cli_sources = {}
    if ctx is not None:
        for key in ('dynamic_noise_sigma', 'no_asm', 'no_asm2', 'sigma_est_samples'):
            cli_sources[key] = (ctx.get_parameter_source(key) == click.core.ParameterSource.COMMANDLINE)
    ablation_warnings = resolve_ablation_options(opts, cli_sources=cli_sources)

    torch.multiprocessing.set_start_method('spawn')

    complex_merge_axis = opts.complex_merge_axis
    if complex_merge_axis is None or str(complex_merge_axis).lower() == 'none':
        complex_merge_axis = None
    else:
        complex_merge_axis = int(complex_merge_axis)

    dist.init()
    for warning_msg in ablation_warnings:
        dist.print0(warning_msg)

    c = dnnlib.EasyDict()

    if opts.debug_test:
        opts.wandb = False
        opts.expr_id = 'debug_test'
        opts.wandb_group = 'debug'
        opts.outdir = 'debug_test'
        opts.nosubdir = True
        opts.validation_interval = 1
        opts.validation_iterations = 1

    if dist.get_rank() == 0 and opts.resume_options is not None and opts.resume is not None:
        with open(opts.resume_options, 'r') as f:
            resume_options = json.load(f)
    else:
        resume_options = None

    wandb_id = None
    if dist.get_rank() == 0 and opts.wandb:
        if resume_options is not None:
            if 'wandb_id' in resume_options:
                wandb_id = resume_options['wandb_id']
                dist.print0(f"Resumed Wandb run with ID: {wandb_id}")
            else:
                dist.print0("No Wandb ID found in resume options, starting a new Wandb run.")

        wandb_run = wandb.init(
            project="ambient_rf",
            config=opts,
            name=opts.expr_id,
            group=opts.wandb_group,
            dir=opts.outdir,
            id=wandb_id,
            resume="allow" if wandb_id is not None else 'never',
        )
        wandb_id = wandb_run.id
        dist.print0(f"Wandb ID: {wandb_id}")

    # Dataset configuration (RENEW Argos CSI).
    c.dataset_kwargs = dnnlib.EasyDict(
        path=opts.data,
        use_labels=opts.cond,
        cache=opts.cache,
        sigma=opts.sigma,
        corruption_probability_per_image=opts.corruption_probability,
        corruption_probability_per_pixel=1.0,
        only_positive=False,
        view_as_complex=opts.view_as_complex,
        complex_merge_axis=complex_merge_axis,
        resolution=(opts.frame_res, opts.ant_res),
        transpose=parse_int_list(opts.transpose) if opts.transpose is not None else None,
        normalize_value=opts.data_norm,
        must_contain=opts.must_contain,
        must_not_contain=opts.must_not_contain,
        multiply_noise_sigma=opts.multiply_noise_sigma,
        additive_noise_sigma=opts.additive_noise_sigma,
        only_additive_noise=opts.only_additive_noise,
        noise_mean_alter_way=True,
        noise_mean_flag=not opts.dynamic_noise_sigma,
        snr_range=None,
        sigma_est_samples=opts.sigma_est_samples,
        sigma_error_seed=opts.sigma_error_seed,
    )

    c.data_loader_kwargs = dnnlib.EasyDict(
        pin_memory=True,
        num_workers=opts.workers,
        prefetch_factor=4 if opts.workers > 0 else None,
        persistent_workers=(opts.workers > 0),
    )
    c.data_loader_kwargs.collate_fn = rf_augmentation_collate_fn(
        flip_probability=opts.flip_aug_ratio,
        phase_shift_probability=opts.phase_shift_aug_ratio,
        other_collate_fn=[torch.utils.data.default_collate],
        is_label_complex=True,
    )

    if opts.validation_interval == -1:
        validation_on_off = False
    elif opts.validation_data is None and opts.dataset_keep_percentage >= 1.0:
        validation_on_off = False
    else:
        validation_on_off = True

    c.validation_kwargs = dnnlib.EasyDict(
        validation_on_off=validation_on_off,
        validation_interval=opts.validation_interval,
        validation_iterations=opts.validation_iterations,
        validation_batch_size=opts.validation_batch_size,
        validation_data=opts.validation_data,
    )

    c.network_kwargs = dnnlib.EasyDict()
    c.loss_kwargs = dnnlib.EasyDict()
    c.optimizer_kwargs = dnnlib.EasyDict(
        class_name='torch.optim.Adam', lr=opts.lr, betas=[0.9, 0.999], eps=1e-8, weight_decay=opts.weight_decay
    )
    c.lr_rampup_kimg = opts.lr_rampup_kimg

    dist.synchronize()
    try:
        dataset_obj = renewRfProcessedDataset(**c.dataset_kwargs)
        dataset_name = copy.copy(dataset_obj.name)
        c.dataset_kwargs.dataset_keep_percentage = opts.dataset_keep_percentage
        c.dataset_kwargs.max_size = int(len(dataset_obj) * opts.dataset_keep_percentage)
        if opts.cond and not dataset_obj.has_labels:
            raise click.ClickException('--cond=True requires labels')
        del dataset_obj
        gc.collect()
    except IOError as err:
        raise click.ClickException(f'--data: {err}')

    # Network architecture (RF_SongUNet presets, Table 2).
    label_type = 'downlink' if opts.cond else 'no_label'
    arch_presets = {
        'ddpmpp': dict(model_channels=128, channel_mult=[1, 2, 2, 2]),
        'ddpmpp_256': dict(model_channels=256, channel_mult=[1, 2, 2, 2]),
        'ddpmpp_192': dict(model_channels=192, channel_mult=[1, 2, 2, 2]),
        'ddpmpp_64': dict(model_channels=64, channel_mult=[1, 2, 4, 4]),
        'ddpmpp_32': dict(model_channels=32, channel_mult=[1, 2, 2, 2]),
    }
    c.network_kwargs.update(
        model_type='RF_SongUNet',
        embedding_type='positional',
        encoder_type='standard',
        decoder_type='standard',
        channel_mult_noise=1,
        resample_filter=[1, 1],
        label_type=label_type,
        **arch_presets[opts.arch],
    )

    # Batch size per GPU.
    batch_gpu = opts.batch_gpu
    batch_size = opts.batch
    batch_gpu_total = batch_size // dist.get_world_size()
    if batch_gpu is None or batch_gpu > batch_gpu_total:
        batch_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_gpu
    assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()

    consistency_batch_size_per_gpu_total = opts.consistency_batch_size // dist.get_world_size()
    consistency_batch_size_per_gpu = consistency_batch_size_per_gpu_total // num_accumulation_rounds
    assert opts.consistency_batch_size == consistency_batch_size_per_gpu * dist.get_world_size() * num_accumulation_rounds

    # Preconditioning wrapper.
    if opts.real_precond == 'edm':
        c.network_kwargs.class_name = 'training.networks.EDMPrecond'
    elif opts.real_precond == 'edm_with_scheduler':
        c.network_kwargs.class_name = 'training.networks.EDMPrecond_with_scheduler'
        c.network_kwargs.rho = opts.rho
        c.network_kwargs.scheduler_mode = 'no_nn_scheduler'
        if not opts.cond:
            c.network_kwargs.label_type = 'no_label'
            c.network_kwargs.label_dim = 0
    else:
        raise ValueError(f"Unsupported real_precond: {opts.real_precond}")

    # Loss function.
    if opts.precond == 'edm':
        c.loss_kwargs.class_name = 'training.loss.EDMLoss'
    elif opts.precond == 'edm_with_scheduler':
        c.loss_kwargs.class_name = 'training.loss.EDMLoss_with_scheduler'
    else:
        raise ValueError(f"Unsupported precond: {opts.precond}")

    c.loss_kwargs.update(
        consistency_batch_size_per_gpu=consistency_batch_size_per_gpu,
        with_weight=opts.with_weight,
        with_grad=opts.with_grad,
        num_consistency_steps=opts.num_consistency_steps,
        num_primes=opts.num_primes,
        consistency_coeff=opts.consistency_coeff,
        no_asm=opts.no_asm,
        no_asm2=opts.no_asm2,
        iso_asm_loss_only=opts.iso_asm_loss_only,
        max_sigma_clip=opts.max_sigma_clip,
        P_mean=opts.p_mean,
        P_std=opts.p_std,
        sigma_data=opts.sigma_data,
    )

    # Network overrides.
    if opts.cbase is not None:
        c.network_kwargs.model_channels = opts.cbase
    if opts.cres is not None:
        c.network_kwargs.channel_mult = opts.cres
    c.network_kwargs.update(
        dropout=opts.dropout,
        use_fp16=opts.fp16,
        label_dropout=opts.label_dropout,
        attention_scale=opts.attn_scale,
        sigma_data=opts.sigma_data,
    )

    # Training options.
    c.total_kimg = max(int(opts.duration * 1000), 1)
    c.ema_halflife_kimg = int(opts.ema * 1000)
    c.update(batch_size=opts.batch, batch_gpu=opts.batch_gpu)
    c.update(loss_scaling=opts.ls, cudnn_benchmark=opts.bench)
    c.update(kimg_per_tick=opts.tick, snapshot_ticks=opts.snap, state_dump_ticks=opts.dump)
    c.update(wandb_onoff=opts.wandb)
    c.update(task=opts.task)
    c.update(allow_tf32=opts.allow_tf32)
    c.update(grad_clip=opts.grad_clip)

    # Random seed.
    if opts.seed is not None:
        c.seed = opts.seed
    else:
        seed = torch.randint(1 << 31, size=[], device=torch.device('cuda'))
        torch.distributed.broadcast(seed, src=0)
        c.seed = int(seed)

    # Transfer learning and resume.
    if opts.transfer is not None:
        if opts.resume is not None:
            raise click.ClickException('--transfer and --resume cannot be specified at the same time')
        c.resume_pkl = opts.transfer
        c.ema_rampup_ratio = None
    elif opts.resume is not None:
        match = re.fullmatch(r'training-state-(\w+)\.pt', os.path.basename(opts.resume))
        if not match or not os.path.isfile(opts.resume):
            raise click.ClickException('--resume must point to training-state-*.pt from a previous training run')
        c.resume_pkl = os.path.join(os.path.dirname(opts.resume), f'network-snapshot-{match.group(1)}.pkl')
        if match.group(1).isdecimal():
            c.resume_kimg = int(match.group(1))
        c.resume_state_dump = opts.resume

    # Output directory.
    cond_str = 'cond' if c.dataset_kwargs.use_labels else 'uncond'
    dtype_str = 'fp16' if c.network_kwargs.use_fp16 else 'fp32'
    desc = f'{dataset_name:s}-{cond_str:s}-{opts.arch:s}-{opts.precond:s}-gpus{dist.get_world_size():d}-batch{c.batch_size:d}-{dtype_str:s}-{opts.wandb_group:s}-{opts.expr_id:s}'
    if opts.desc is not None:
        desc += f'-{opts.desc}'

    if dist.get_rank() != 0:
        c.run_dir = None
    elif opts.nosubdir:
        c.run_dir = opts.outdir
    elif resume_options is not None and 'run_dir' in resume_options:
        c.run_dir = resume_options['run_dir']
        dist.print0(f"Resuming training run in directory: {c.run_dir}")
    else:
        prev_run_dirs = []
        opts.outdir = os.path.join(opts.outdir, opts.wandb_group)
        if os.path.isdir(opts.outdir):
            prev_run_dirs = [x for x in os.listdir(opts.outdir) if os.path.isdir(os.path.join(opts.outdir, x))]
        prev_run_ids = [re.match(r'^\d+', x) for x in prev_run_dirs]
        prev_run_ids = [int(x.group()) for x in prev_run_ids if x is not None]
        cur_run_id = max(prev_run_ids, default=-1) + 1
        random_string = ''.join(random.choices(string.ascii_letters + string.digits, k=5))
        c.run_dir = os.path.join(opts.outdir, f'{cur_run_id:05d}-{desc}-{random_string}')
        assert not os.path.exists(c.run_dir)

    c.debug_test = opts.debug_test
    c.temp_save = opts.temp_save
    c.compile_network = opts.compile_network
    c.compile_mode = opts.compile_mode

    # Print and save options.
    if dist.get_rank() == 0:
        dist.print0()
        dist.print0('Training options:')
        c_json = copy.deepcopy(c)
        c_json.wandb_id = wandb_id if opts.wandb else None
        c_json.ablation = opts.ablation
        if 'collate_fn' in c_json.data_loader_kwargs and callable(c_json.data_loader_kwargs.collate_fn):
            c_json.data_loader_kwargs.collate_fn = c_json.data_loader_kwargs.collate_fn.__name__
        print(c_json.data_loader_kwargs.collate_fn)
        dist.print0(json.dumps(c_json, indent=2))
        dist.print0()
        dist.print0(f'Output directory:        {c.run_dir}')
        dist.print0(f'Dataset path:            {c.dataset_kwargs.path}')
        dist.print0(f'FDD conditional mode:    {c.dataset_kwargs.use_labels}')
        dist.print0(f'Network architecture:    {opts.arch}')
        dist.print0(f'Preconditioning & loss:  {opts.precond}')
        dist.print0(f'Ablation mode:           {opts.ablation}')
        if opts.sigma_est_samples is not None:
            dist.print0(f'Sigma est. error:        Scaled Chi (C={opts.sigma_est_samples} subcarriers, df={2 * opts.sigma_est_samples}, seed={opts.sigma_error_seed})')
        dist.print0(f'Number of GPUs:          {dist.get_world_size()}')
        dist.print0(f'Batch size:              {c.batch_size}')
        dist.print0(f'Mixed-precision:         {c.network_kwargs.use_fp16}')
        dist.print0()

    if opts.dry_run:
        dist.print0('Dry run; exiting.')
        return

    dist.print0('Creating output directory...')
    if dist.get_rank() == 0:
        os.makedirs(c.run_dir, exist_ok=True)
        with open(os.path.join(c.run_dir, 'training_options.json'), 'wt') as f:
            json.dump(c_json, f, indent=2)
        dnnlib.util.Logger(file_name=os.path.join(c.run_dir, 'log.txt'), file_mode='a', should_flush=True)

    training_loop.training_loop(**c)


#----------------------------------------------------------------------------

if __name__ == "__main__":
    main()

#----------------------------------------------------------------------------
