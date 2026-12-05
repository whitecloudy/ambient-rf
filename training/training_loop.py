# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Main training loop for A2SM on RENEW Argos wireless CSI."""

import copy
import io
import json
import os
import tempfile
import time

import dnnlib
import numpy as np
import psutil
import torch
import torch.multiprocessing as mp
import tqdm
import wandb

from torch_utils import distributed as dist
from torch_utils import misc
from torch_utils import save_utils
from torch_utils import training_stats
from training.dataset import renewRfProcessedDataset


def infiniteloop(dataloader):
    while True:
        for batch in iter(dataloader):
            yield batch


#----------------------------------------------------------------------------
# Multiprocessing background checkpoint savers (zero GPU-copy IPC via shared memory).

def _mp_save_training_state(net_state, opt_state, nimg, cache_net, path, remove_path=None):
    cpu_net = copy.deepcopy(cache_net)
    cpu_net.load_state_dict(net_state)
    save_utils.save_pt(dict(net=cpu_net, optimizer_state=opt_state, nimg=nimg), path)

    if remove_path is not None and os.path.exists(remove_path):
        try:
            os.remove(remove_path)
        except OSError:
            pass


def save_training_state(dir, net, optimizer, cur_nimg, remove_path=None):
    if dist.get_rank() != 0:
        return None

    unwrapped_net = net.module if hasattr(net, 'module') else net
    raw_model = getattr(unwrapped_net, '_orig_mod', unwrapped_net)

    net_state_cpu = {}
    for k, v in raw_model.state_dict().items():
        t = v.detach().cpu().clone()
        t.share_memory_()
        net_state_cpu[k] = t

    def _tensors_to_cpu_shared(obj):
        if torch.is_tensor(obj):
            t = obj.detach().cpu().clone()
            t.share_memory_()
            return t
        elif isinstance(obj, dict):
            return {k: _tensors_to_cpu_shared(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_tensors_to_cpu_shared(v) for v in obj]
        return obj

    opt_state_cpu = _tensors_to_cpu_shared(optimizer.state_dict())

    if not hasattr(save_training_state, "_cpu_net_cache"):
        temp_buf = io.BytesIO()
        torch.save(raw_model, temp_buf)
        temp_buf.seek(0)
        save_training_state._cpu_net_cache = torch.load(temp_buf, map_location='cpu', weights_only=False)
        save_training_state._cpu_net_cache.eval().requires_grad_(False)
        temp_buf.close()

    file_path = os.path.join(dir, f'training-state-{cur_nimg // 1000:06d}.pt')
    p = mp.Process(
        target=_mp_save_training_state,
        args=(net_state_cpu, opt_state_cpu, cur_nimg, save_training_state._cpu_net_cache, file_path, remove_path),
    )
    p.start()
    return p


def _mp_save_network_snapshot(safe_data, tensor_states, cache, path, remove_path=None):
    final_dict = dict(safe_data)
    for k in tensor_states.keys():
        cpu_model = copy.deepcopy(cache[k])
        cpu_model.load_state_dict(tensor_states[k])
        final_dict[k] = cpu_model

    save_utils.save_pkl(final_dict, path)

    if remove_path is not None and os.path.exists(remove_path):
        try:
            os.remove(remove_path)
        except OSError:
            pass


def save_network_snapshot(dir, ema, loss_fn, augment_pipe, dataset_kwargs, cur_nimg, check_ddp=True, remove_path=None):
    data = dict(ema=ema, loss_fn=loss_fn, augment_pipe=augment_pipe, dataset_kwargs=dict(dataset_kwargs))

    tensor_snapshots = {}
    safe_data = {}
    for key, value in data.items():
        if isinstance(value, torch.nn.Module):
            if check_ddp:
                misc.check_ddp_consistency(value)
            state_dict_shared = {}
            for k, v in value.state_dict().items():
                t = v.detach().cpu().clone()
                t.share_memory_()
                state_dict_shared[k] = t
            tensor_snapshots[key] = state_dict_shared
            safe_data[key] = None
        else:
            safe_data[key] = value

    torch.cuda.empty_cache()

    if dist.get_rank() != 0 or dir is None:
        return None

    if not hasattr(save_network_snapshot, "_cpu_model_cache"):
        save_network_snapshot._cpu_model_cache = {}

    for key, value in data.items():
        if isinstance(value, torch.nn.Module) and key not in save_network_snapshot._cpu_model_cache:
            temp_buf = io.BytesIO()
            torch.save(value, temp_buf)
            temp_buf.seek(0)
            cpu_value = torch.load(temp_buf, map_location='cpu', weights_only=False)
            save_network_snapshot._cpu_model_cache[key] = cpu_value.eval().requires_grad_(False)
            temp_buf.close()

    file_path = os.path.join(dir, f'network-snapshot-{cur_nimg // 1000:06d}.pkl')
    p = mp.Process(
        target=_mp_save_network_snapshot,
        args=(safe_data, tensor_snapshots, save_network_snapshot._cpu_model_cache, file_path, remove_path),
    )
    p.start()
    return p


#----------------------------------------------------------------------------

def training_loop(
    run_dir             = '.',      # Output directory.
    dataset_kwargs      = {},       # Options for training dataset.
    data_loader_kwargs  = {},       # Options for torch.utils.data.DataLoader.
    network_kwargs      = {},       # Options for denoiser network and preconditioning.
    loss_kwargs         = {},       # Options for A2SM / EDM loss function.
    optimizer_kwargs    = {},       # Options for optimizer.
    validation_kwargs   = {},       # Options for periodic validation.
    augment_kwargs      = None,     # Unused (kept for call-site compatibility).
    task                = 'RENEW',  # Task name ('RENEW').
    seed                = 0,        # Global random seed.
    batch_size          = 512,      # Total batch size for one training iteration.
    batch_gpu           = None,     # Limit batch size per GPU, None = no limit.
    total_kimg          = 200000,   # Training duration in thousands of seen samples.
    ema_halflife_kimg   = 500,      # Half-life of EMA weights.
    ema_rampup_ratio    = 0.05,     # EMA ramp-up coefficient, None = no rampup.
    lr_rampup_kimg      = 10000,    # Learning rate ramp-up duration.
    loss_scaling        = 1,        # Loss scaling factor.
    kimg_per_tick       = 50,       # Interval of progress prints.
    snapshot_ticks      = 50,       # How often to save network snapshots.
    state_dump_ticks    = 500,      # How often to dump full training state.
    resume_pkl          = None,     # Network snapshot .pkl to load EMA weights from.
    resume_state_dump   = None,     # Training state .pt to resume from.
    resume_kimg         = 0,        # Starting training progress in kimg.
    cudnn_benchmark     = True,     # Enable torch.backends.cudnn.benchmark.
    device              = torch.device('cuda'),
    wandb_onoff         = False,    # Enable wandb logging.
    allow_tf32          = False,    # Enable TF32 Tensor Core precision.
    debug_test          = False,
    temp_save           = False,
    grad_clip           = 1000,
    compile_network     = False,    # Enable torch.compile for the training network.
    compile_mode        = 'default',
):
    start_time = time.time()
    nimg = None
    np.random.seed((seed * dist.get_world_size() + dist.get_rank()) % (1 << 31))
    torch.manual_seed(np.random.randint(1 << 31))
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.deterministic = True
    if allow_tf32:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    # Select batch size per GPU.
    batch_gpu_total = batch_size // dist.get_world_size()
    if batch_gpu is None or batch_gpu > batch_gpu_total:
        batch_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_gpu
    assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()

    # Load dataset.
    dist.print0('Loading dataset...')
    if task != 'RENEW':
        raise ValueError(f'Unsupported task: {task}. Only "RENEW" is supported.')
    dataset_obj = renewRfProcessedDataset(**dataset_kwargs)

    validation_on_off = validation_kwargs.validation_on_off
    if validation_on_off:
        validation_interval_tick = validation_kwargs.validation_interval
        validation_dataset_kwargs = dataset_kwargs.copy()
        if validation_kwargs.validation_data is not None:
            validation_dataset_kwargs['path'] = validation_kwargs.validation_data
            validation_dataset_kwargs['dataset_keep_percentage'] = 1.0
        else:
            validation_dataset_kwargs['flip_keep_dataset'] = True

        validation_dataset_obj = dataset_obj.__class__(**validation_dataset_kwargs)
        validation_dataset_sampler = misc.FiniteSampler(
            dataset=validation_dataset_obj,
            rank=dist.get_rank(),
            num_replicas=dist.get_world_size(),
            shuffle=False,
            seed=seed,
        )
        validation_dataset_iterator = torch.utils.data.DataLoader(
            dataset=validation_dataset_obj,
            sampler=validation_dataset_sampler,
            batch_size=validation_kwargs.validation_batch_size,
            **data_loader_kwargs,
        )
    else:
        validation_dataset_iterator = None
        validation_interval_tick = -1

    dist.print0('Dataset Loading completed...')
    dataset_sampler = misc.InfiniteSampler(
        dataset=dataset_obj, rank=dist.get_rank(), num_replicas=dist.get_world_size(), seed=seed
    )
    dist.print0('Sampler Loading completed...')
    dataset_iterator = iter(
        torch.utils.data.DataLoader(dataset=dataset_obj, sampler=dataset_sampler, batch_size=batch_gpu, **data_loader_kwargs)
    )
    dataset_item = next(dataset_iterator)
    dataset_shape = dataset_item["image"].shape
    dist.print0(f'Dataset CSI shape: {dataset_shape}')

    if dist.get_rank() == 0 and not debug_test and temp_save:
        run_dir_name = os.path.basename(os.path.normpath(run_dir))
        temp_dir_path = tempfile.mkdtemp(prefix='ambient-rf_' + run_dir_name + '_')
        latest_saved_kimg = None
        dist.print0(f'Temporary directory for training state dumps: {temp_dir_path}')
    else:
        temp_dir_path = None
        latest_saved_kimg = None

    # Construct preconditioned denoiser D_theta.
    dist.print0('Constructing network...')
    interface_kwargs = dict(
        img_resolution=dataset_shape[-2:],
        img_channels=dataset_shape[-3],
        label_dim=dataset_obj.label_dim,
        label_resolution=dataset_shape[-2:],
    )
    if 'label_dim' in network_kwargs:
        interface_kwargs.pop('label_dim', None)
    if 'label_type' in network_kwargs:
        interface_kwargs.pop('label_type', None)

    net = dnnlib.util.construct_class_by_name(**network_kwargs, **interface_kwargs)
    net.train().requires_grad_(True).to(device)
    with torch.no_grad():
        dummy_x = torch.zeros(dataset_shape, device=device)
        dummy_sigma = torch.ones([batch_gpu], device=device)
        if getattr(getattr(net, 'model', None), 'label_type', None) != 'no_label' and "label" in dataset_item and dataset_item["label"] is not None:
            dummy_cond = torch.zeros_like(dataset_item["label"]).to(device)
        else:
            dummy_cond = None
        misc.print_module_summary(net, [dummy_x, dummy_sigma, dummy_cond], max_nesting=2, verbose=dist.get_rank() == 0)

        if dist.get_rank() == 0:
            try:
                from calflops import calculate_flops
                sample_args = [dummy_x[:1], dummy_sigma[:1]] if dummy_cond is None else [dummy_x[:1], dummy_sigma[:1], dummy_cond[:1]]
                was_training = net.training
                net.eval()
                try:
                    flops, macs, _ = calculate_flops(model=net, args=sample_args, output_as_string=True, print_results=False)
                    dist.print0(f'Model complexity (per sample, batch=1): FLOPs = {flops}, MACs = {macs}\n')
                finally:
                    net.train(was_training)
            except Exception as e:
                dist.print0(f'Warning: Failed to calculate FLOPs: {e}\n')

    # Setup loss function, optimizer, and EMA copy.
    loss_fn = dnnlib.util.construct_class_by_name(**loss_kwargs)
    dist.print0('Setting up optimizer...')
    optimizer = dnnlib.util.construct_class_by_name(params=net.parameters(), **optimizer_kwargs)
    augment_pipe = None
    ema = copy.deepcopy(net).eval().requires_grad_(False)

    # Resume from previous snapshot / training state.
    if resume_pkl is not None:
        dist.print0(f'Loading network weights from "{resume_pkl}"...')
        if dist.get_rank() == 0:
            data = save_utils.load_pkl(resume_pkl, verbose=True)
            misc.copy_params_and_buffers(src_module=data['ema'], dst_module=ema, require_all=False)
            del data
        if dist.get_world_size() > 1:
            for param in misc.params_and_buffers(ema):
                torch.distributed.broadcast(param, src=0)
    if resume_state_dump:
        dist.print0(f'Loading training state from "{resume_state_dump}"...')
        data = save_utils.load_pt(resume_state_dump, map_location=torch.device('cpu'), weights_only=False)
        misc.copy_params_and_buffers(src_module=data['net'], dst_module=net, require_all=True)
        optimizer.load_state_dict(data['optimizer_state'])
        if 'nimg' in data:
            nimg = int(data['nimg'])
        del data
    torch.cuda.empty_cache()

    if compile_network:
        dist.print0(f'Compiling network with torch.compile(mode="{compile_mode}")...')
        net = torch.compile(net, mode=compile_mode)

    dist.print0('Setting DDP...')
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device], broadcast_buffers=True, find_unused_parameters=True)

    dist.print0(f'Training for {total_kimg} kimg...')
    dist.print0()
    mp.set_sharing_strategy('file_system')
    cur_nimg = nimg if nimg is not None else resume_kimg * 1000
    cur_tick = 0
    tick_start_nimg = cur_nimg
    tick_start_time = time.time()
    maintenance_time = tick_start_time - start_time
    dist.update_progress(cur_nimg // 1000, total_kimg)
    stats_jsonl = None
    bg_threads = []

    if debug_test:
        debug_start_time = time.time()

    while True:
        optimizer.zero_grad(set_to_none=True)
        for round_idx in range(num_accumulation_rounds):
            with misc.ddp_sync(ddp, (round_idx == num_accumulation_rounds - 1)):
                dataset_item = next(dataset_iterator)
                x_nu = dataset_item["image"].to(device)
                cond_labels = dataset_item["label"].to(device)
                sigma_nu = dataset_item["sigma"].to(device)
                original_shape = dataset_item["original_shape"].to(device) if "original_shape" in dataset_item else None

                loss_out = loss_fn(
                    net=ddp,
                    images=x_nu,
                    labels=cond_labels,
                    current_sigma=sigma_nu,
                    augment_pipe=augment_pipe,
                    original_shape=original_shape,
                )
                loss = loss_out[0]

                training_stats.report('Loss/loss', loss.detach())
                if debug_test:
                    with torch.no_grad():
                        debug_end_time = time.time()
                        dist.print0(f'loss: {torch.mean(loss).item()}, tick_time: {(debug_end_time - debug_start_time):.4f}s')
                        debug_start_time = time.time()
                loss.sum().mul(loss_scaling / batch_gpu_total).backward()

        # Update weights.
        for g in optimizer.param_groups:
            g['lr'] = optimizer_kwargs['lr'] * min(cur_nimg / max(lr_rampup_kimg * 1000, 1e-8), 1)
        for param in net.parameters():
            if param.grad is not None:
                torch.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)

        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip)
        with torch.no_grad():
            training_stats.report('Loss/grad_norm', grad_norm.item())
        if debug_test:
            with torch.no_grad():
                dist.print0(f'grad_norm: {grad_norm.item()}')

        optimizer.step()

        # Update EMA.
        ema_halflife_nimg = ema_halflife_kimg * 1000
        if ema_rampup_ratio is not None:
            ema_halflife_nimg = min(ema_halflife_nimg, cur_nimg * ema_rampup_ratio)
        ema_beta = 0.5 ** (batch_size / max(ema_halflife_nimg, 1e-8))
        raw_net = getattr(net, '_orig_mod', net)
        for p_ema, p_net in zip(ema.parameters(), raw_net.parameters()):
            p_ema.copy_(p_net.detach().lerp(p_ema, ema_beta))

        # Perform maintenance tasks once per tick.
        cur_nimg += batch_size
        done = (cur_nimg >= total_kimg * 1000)
        if (not done) and (cur_tick != 0) and (cur_nimg < tick_start_nimg + kimg_per_tick * 1000):
            continue

        tick_end_time = time.time()
        total_time_per_tick = tick_end_time - tick_start_time
        sec_per_kimg = total_time_per_tick / (cur_nimg - tick_start_nimg) * 1e3
        remain_kimg = (total_kimg * 1000 - cur_nimg) / 1000
        eta_seconds = sec_per_kimg * remain_kimg

        fields = []
        fields += [f"tick {training_stats.report0('Progress/tick', cur_tick):<5d}"]
        fields += [f"kimg {training_stats.report0('Progress/kimg', cur_nimg / 1e3):<9.1f}"]
        fields += [f"time {dnnlib.util.format_time(training_stats.report0('Timing/total_sec', tick_end_time - start_time)):<12s}"]
        fields += [f"eta time {dnnlib.util.format_time(training_stats.report0('ETA time', eta_seconds)):<12s}"]
        fields += [f"sec/tick {training_stats.report0('Timing/sec_per_tick', total_time_per_tick):<7.1f}"]
        fields += [f"sec/kimg {training_stats.report0('Timing/sec_per_kimg', sec_per_kimg):<7.2f}"]
        fields += [f"maintenance {training_stats.report0('Timing/maintenance_sec', maintenance_time):<6.1f}"]
        fields += [f"cpumem {training_stats.report0('Resources/cpu_mem_gb', psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}"]
        fields += [f"gpumem {training_stats.report0('Resources/peak_gpu_mem_gb', torch.cuda.max_memory_allocated(device) / 2**30):<6.2f}"]
        fields += [f"reserved {training_stats.report0('Resources/peak_gpu_mem_reserved_gb', torch.cuda.max_memory_reserved(device) / 2**30):<6.2f}"]
        torch.cuda.reset_peak_memory_stats()
        dist.print0(' '.join(fields))

        if dist.get_rank() == 0 and wandb_onoff and wandb.run is not None:
            wandb.run.summary['Progress/tick'] = cur_tick
            wandb.run.summary['Progress/kimg'] = cur_nimg / 1e3
            wandb.run.summary['ETA time'] = eta_seconds
            wandb.run.summary['Estimated end date_time'] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time() + eta_seconds))

        if (not done) and dist.should_stop():
            done = True
            dist.print0()
            dist.print0('Aborting...')

        # Periodic validation.
        if validation_on_off and (validation_interval_tick > 0) and (cur_tick % validation_interval_tick == 0) and cur_tick != 0:
            ddp.eval()
            with torch.no_grad():
                if validation_dataset_iterator is not None:
                    with tqdm.tqdm(
                        total=validation_kwargs.validation_iterations * len(validation_dataset_iterator),
                        desc="Validation",
                        disable=(dist.get_rank() != 0),
                    ) as pbar:
                        for _ in range(validation_kwargs.validation_iterations):
                            for val_item in validation_dataset_iterator:
                                val_x_nu = val_item["image"].to(device)
                                val_cond = val_item["label"].to(device)
                                val_sigma_nu = val_item["sigma"].to(device)
                                val_orig_shape = val_item["original_shape"].to(device) if "original_shape" in val_item else None

                                val_loss_out = loss_fn(
                                    net=ema,
                                    images=val_x_nu,
                                    labels=val_cond,
                                    current_sigma=val_sigma_nu,
                                    augment_pipe=None,
                                    original_shape=val_orig_shape,
                                )
                                training_stats.report('Validation/loss', val_loss_out[0].detach())
                                pbar.update(1)
            ddp.train()

        # Save network snapshot.
        if (snapshot_ticks is not None) and (done or cur_tick % snapshot_ticks == 0):
            t = save_network_snapshot(run_dir, ema, loss_fn, augment_pipe, dataset_kwargs, cur_nimg)
            if t is not None:
                bg_threads.append(t)

        # Save full dump of training state.
        if (state_dump_ticks is not None) and (done or cur_tick % state_dump_ticks == 0) and cur_tick != 0 and dist.get_rank() == 0:
            t = save_training_state(run_dir, net, optimizer, cur_nimg)
            if t is not None:
                bg_threads.append(t)

        # Update logs and reap completed background save processes.
        training_stats.default_collector.update()
        finished_threads = [t for t in bg_threads if not t.is_alive()]
        bg_threads = [t for t in bg_threads if t not in finished_threads]
        for t in finished_threads:
            t.join()
            if hasattr(t, 'close'):
                t.close()

        if dist.get_rank() == 0:
            if stats_jsonl is None:
                stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'at')
            stats_jsonl.write(json.dumps(dict(training_stats.default_collector.as_dict(), timestamp=time.time())) + '\n')
            for key, value in training_stats.default_collector.as_dict().items():
                if wandb_onoff:
                    wandb.log({key: value}, step=int(cur_nimg / 1e3))
            stats_jsonl.flush()

            if temp_dir_path is not None:
                training_state_remove_path = None
                network_snapshot_remove_path = None

                if latest_saved_kimg is not None:
                    for t in bg_threads:
                        t.join()
                        if hasattr(t, 'close'):
                            t.close()
                    bg_threads.clear()

                    training_state_remove_path = os.path.join(temp_dir_path, f'training-state-{latest_saved_kimg // 1000:06d}.pt')
                    network_snapshot_remove_path = os.path.join(temp_dir_path, f'network-snapshot-{latest_saved_kimg // 1000:06d}.pkl')

                t1 = save_training_state(temp_dir_path, net, optimizer, cur_nimg, remove_path=training_state_remove_path)
                t2 = save_network_snapshot(
                    temp_dir_path, ema, loss_fn, augment_pipe, dataset_kwargs, cur_nimg,
                    check_ddp=False, remove_path=network_snapshot_remove_path,
                )
                if t1 is not None:
                    bg_threads.append(t1)
                if t2 is not None:
                    bg_threads.append(t2)
                latest_saved_kimg = cur_nimg
        dist.synchronize()

        dist.update_progress(cur_nimg // 1000, total_kimg)

        cur_tick += 1
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        maintenance_time = tick_start_time - tick_end_time
        if done:
            break

    if dist.get_rank() == 0 and len(bg_threads) > 0:
        dist.print0('Waiting for background save threads to finish...')
        for t in bg_threads:
            t.join()
            if hasattr(t, 'close'):
                t.close()

    if dist.get_rank() == 0 and temp_dir_path is not None and latest_saved_kimg is not None:
        os.remove(os.path.join(temp_dir_path, f'training-state-{latest_saved_kimg // 1000:06d}.pt'))
        os.remove(os.path.join(temp_dir_path, f'network-snapshot-{latest_saved_kimg // 1000:06d}.pkl'))
        os.removedirs(temp_dir_path)

    dist.print0()
    dist.print0('Exiting...')
