"""Sampling routines for A2SM training (Consistency loss) and inference.

Includes:
- edm_sampler: Euler-Maruyama stochastic sampler for Consistency loss trajectories
  (Algorithm 1 StochasticSampling, Equation 20).
- edm_sampler_with_scheduler: Stochastic sampler along the piecewise-interpolated
  anisotropic schedule (Section 6.2.1 Interp-Schedule).
- inference_edm_sampler / inference_edm_sampler_with_scheduler: Deterministic Euler
  (and optional Heun) reverse samplers for CSI denoising (Section 6.1.1, Eq. 28) and
  FDD downlink CSI prediction (Section 7.2, Eq. 7-8).
"""

import numpy as np
import torch


def fit_shape(source, target):
    if isinstance(source, torch.Tensor) and isinstance(target, torch.Tensor):
        while source.ndim < target.ndim:
            source = source.unsqueeze(-1)
        return source
    return source


def padding_mask_from_original_shape(original_shape, target_shape):
    padding_mask = torch.zeros(target_shape, device=original_shape.device)
    for i in range(target_shape[0]):
        slices = (i,) + tuple(slice(0, int(dim)) for dim in original_shape[i])
        padding_mask[slices] = 1
    return padding_mask


def _get_net_attr(net, name, default=None):
    if hasattr(net, name):
        return getattr(net, name)
    elif hasattr(net, 'module') and hasattr(net.module, name):
        return getattr(net.module, name)
    return default


#----------------------------------------------------------------------------
# Euler-Maruyama Stochastic Sampler for Consistency Loss (Algorithm 1, Eq. 20).

def edm_sampler(
    net, latents, class_labels=None,
    num_steps=18, sigma_min=0.002, sigma_max=80, rho=7, padding_mask=1,
):
    """StochasticSampling(x_t, Sigma_t, Sigma_{t'}, D_theta, N_con) via Eq. (20)."""
    gamma = rho  # Schedule warping exponent gamma in Eq. (7).
    net_sigma_max = _get_net_attr(net, 'sigma_max', float('inf'))
    net_sigma_min = _get_net_attr(net, 'sigma_min', 0.0)

    if isinstance(sigma_max, torch.Tensor):
        sigma_start = sigma_max.unsqueeze(0)
        sigma_start = sigma_start.expand([num_steps] + ([-1] * (len(sigma_start.shape) - 1)))
    else:
        sigma_start = min(sigma_max, net_sigma_max)

    if isinstance(sigma_min, torch.Tensor):
        sigma_end = sigma_min.unsqueeze(0)
        sigma_end = sigma_end.expand([num_steps] + ([-1] * (len(sigma_end.shape) - 1)))
    else:
        sigma_end = max(sigma_min, net_sigma_min)

    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    step_indices = fit_shape(step_indices, sigma_start)
    step_indices = fit_shape(step_indices, sigma_end)
    if num_steps <= 1:
        sigma_steps = sigma_start + step_indices * 0.0
    else:
        sigma_steps = (
            sigma_start ** (1 / gamma)
            + step_indices / (num_steps - 1) * (sigma_end ** (1 / gamma) - sigma_start ** (1 / gamma))
        ) ** gamma

    x_next = latents
    for sigma_cur, sigma_next in zip(sigma_steps[:-1], sigma_steps[1:]):  # i = 0, ..., N_con - 2
        x_cur = x_next
        y_hat = net(x_cur, sigma_cur, class_labels).to(torch.float64)
        d_cur = (x_cur - y_hat) / sigma_cur
        eps_i = torch.randn_like(x_cur)
        x_next = x_cur + 2 * (sigma_next - sigma_cur) * d_cur + (
            torch.sqrt(2 * (sigma_cur - sigma_next).abs() * sigma_cur) * eps_i * padding_mask
        )

    return x_next


def edm_sampler_with_scheduler(
    net, latents, class_labels=None,
    num_steps=18, sigma_min=0.002, sigma_max=80, rho=7, padding_mask=1,
    noise_schedule_dict=None, new_sigma_ref=None,
):
    """StochasticSampling along the piecewise-interpolated EDM schedule (Section 6.2.1)."""
    gamma = rho
    get_noise_scheduling_fn = _get_net_attr(net, "get_noise_scheduling")
    if noise_schedule_dict is not None and get_noise_scheduling_fn is not None:
        sigma_ref = noise_schedule_dict.get('sigma_ref', None)
        sigma_nu = noise_schedule_dict.get('current_sigma', None)

        if sigma_ref is not None and new_sigma_ref is not None and sigma_nu is not None:
            step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
            ref_sigma_start = sigma_ref.to(torch.float64)
            ref_sigma_end = new_sigma_ref.to(torch.float64)

            if isinstance(ref_sigma_start, torch.Tensor):
                ref_sigma_start = ref_sigma_start.unsqueeze(0).expand([num_steps] + [-1] * ref_sigma_start.ndim)
            if isinstance(ref_sigma_end, torch.Tensor):
                ref_sigma_end = ref_sigma_end.unsqueeze(0).expand([num_steps] + [-1] * ref_sigma_end.ndim)

            step_indices = fit_shape(step_indices, ref_sigma_start)
            step_indices = fit_shape(step_indices, ref_sigma_end)

            ref_sigma_steps = (
                ref_sigma_start ** (1 / gamma)
                + step_indices / (num_steps - 1) * (ref_sigma_end ** (1 / gamma) - ref_sigma_start ** (1 / gamma))
            ) ** gamma

            sigma_steps = []
            for i in range(num_steps):
                ref_t = ref_sigma_steps[i]
                ref_t_in = ref_t.to(dtype=latents.dtype) if isinstance(ref_t, torch.Tensor) else ref_t
                sched_res = get_noise_scheduling_fn(ref_t_in, sigma_nu)
                sigma_steps.append(sched_res['poly_sigma'])
        else:
            step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
            if isinstance(sigma_max, torch.Tensor):
                sigma_start = sigma_max.unsqueeze(0).expand([num_steps] + ([-1] * (len(sigma_max.shape) - 1)))
            else:
                sigma_start = min(sigma_max, _get_net_attr(net, 'sigma_max', 80))

            if isinstance(sigma_min, torch.Tensor):
                sigma_end = sigma_min.unsqueeze(0).expand([num_steps] + [-1] * len(sigma_min.shape))
            else:
                sigma_end = max(sigma_min, _get_net_attr(net, 'sigma_min', 0.002))

            step_indices = fit_shape(step_indices, sigma_start)
            step_indices = fit_shape(step_indices, sigma_end)
            sigma_steps_tensor = (
                sigma_start ** (1 / gamma)
                + step_indices / (num_steps - 1) * (sigma_end ** (1 / gamma) - sigma_start ** (1 / gamma))
            ) ** gamma
            sigma_steps = [sigma_steps_tensor[i] for i in range(num_steps)]
    else:
        step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
        if isinstance(sigma_max, torch.Tensor):
            sigma_start = sigma_max.unsqueeze(0).expand([num_steps] + [-1] * len(sigma_max.shape))
        else:
            sigma_start = min(sigma_max, _get_net_attr(net, 'sigma_max', 80))

        if isinstance(sigma_min, torch.Tensor):
            sigma_end = sigma_min.unsqueeze(0).expand([num_steps] + [-1] * len(sigma_min.shape))
        else:
            sigma_end = max(sigma_min, _get_net_attr(net, 'sigma_min', 0.002))

        step_indices = fit_shape(step_indices, sigma_start)
        step_indices = fit_shape(step_indices, sigma_end)
        sigma_steps_tensor = (
            sigma_start ** (1 / gamma)
            + step_indices / (num_steps - 1) * (sigma_end ** (1 / gamma) - sigma_start ** (1 / gamma))
        ) ** gamma
        sigma_steps = [sigma_steps_tensor[i] for i in range(num_steps)]

    x_next = latents
    for i in range(num_steps - 1):
        x_cur = x_next
        sigma_cur = sigma_steps[i]
        sigma_next = sigma_steps[i + 1]

        y_hat = net(x_cur, sigma_cur, class_labels).to(torch.float64)
        sigma_cur_fitted = fit_shape(sigma_cur, x_cur)
        d_cur = (x_cur - y_hat) / sigma_cur_fitted
        step_diff = sigma_next - sigma_cur
        eps_i = torch.randn_like(x_cur)
        x_next = x_cur + 2 * step_diff * d_cur + (
            torch.sqrt(2 * step_diff.abs() * sigma_cur_fitted) * eps_i * padding_mask
        )

    return x_next


#----------------------------------------------------------------------------
# Deterministic Reverse Sampler with Interp-Schedule (Section 6.2.1).

def inference_edm_sampler_with_scheduler(
    net, latents, class_labels=None, randn_like=torch.randn_like,
    num_steps=18, sigma_min=0.002, sigma_max=80, rho=7,
    solver='heun',
    S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
    stop_sigma=0.0, latents_already_noisy=False, padding_mask=1,
    sigma_t_n=None, z=None,
):
    gamma = rho
    batch_size = latents.shape[0]
    device = latents.device

    if isinstance(padding_mask, float) and padding_mask == 1:
        padding_exist = False
    else:
        padding_exist = True
    padding_mask = torch.as_tensor(padding_mask, device=device)

    get_noise_scheduling_fn = _get_net_attr(net, "get_noise_scheduling")

    net_sigma_max = _get_net_attr(net, 'sigma_max', 80)
    net_sigma_min = _get_net_attr(net, 'sigma_min', 0.002)

    raw_sigma_max = torch.clamp(sigma_max, max=net_sigma_max) if isinstance(sigma_max, torch.Tensor) else min(sigma_max, net_sigma_max)
    raw_sigma_min = torch.clamp(sigma_min, min=net_sigma_min) if isinstance(sigma_min, torch.Tensor) else max(sigma_min, net_sigma_min)

    if isinstance(raw_sigma_max, torch.Tensor):
        sigma_start = raw_sigma_max.unsqueeze(0).to(device)
        sigma_start = sigma_start.expand([num_steps] + ([-1] * (len(sigma_start.shape) - 1)))
    else:
        sigma_start = raw_sigma_max

    if isinstance(raw_sigma_min, torch.Tensor):
        sigma_end = raw_sigma_min.unsqueeze(0).to(device)
        sigma_end = sigma_end.expand([num_steps] + ([-1] * (len(sigma_end.shape) - 1)))
    else:
        sigma_end = raw_sigma_min

    # Anchor observed noise SD Sigma_nu for piecewise interpolation.
    if not latents_already_noisy:
        sigma_nu_input = raw_sigma_min
    else:
        sigma_nu_input = sigma_t_n if sigma_t_n is not None else raw_sigma_max

    if not isinstance(sigma_nu_input, torch.Tensor):
        sigma_nu_tensor = torch.full((batch_size,), float(sigma_nu_input), device=device, dtype=latents.dtype)
    else:
        sigma_nu_tensor = sigma_nu_input.to(device=device, dtype=latents.dtype)
        if sigma_nu_tensor.ndim == 0:
            sigma_nu_tensor = sigma_nu_tensor.unsqueeze(0).expand(batch_size)
    while sigma_nu_tensor.ndim < latents.ndim:
        sigma_nu_tensor = sigma_nu_tensor.unsqueeze(-1)
    sigma_nu_tensor = sigma_nu_tensor.expand_as(latents)

    x_list = []

    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    step_indices = fit_shape(step_indices, sigma_start)
    step_indices = fit_shape(step_indices, sigma_end)
    if num_steps <= 1:
        t_ref_steps = sigma_start + step_indices * 0.0
    else:
        t_ref_steps = (
            sigma_start ** (1 / gamma)
            + step_indices / (num_steps - 1) * (sigma_end ** (1 / gamma) - sigma_start ** (1 / gamma))
        ) ** gamma

    round_sigma_fn = _get_net_attr(net, "round_sigma")
    if round_sigma_fn is not None:
        t_ref_steps = torch.cat([round_sigma_fn(t_ref_steps), torch.zeros_like(t_ref_steps[:1])], dim=0)
    else:
        t_ref_steps = torch.cat([t_ref_steps, torch.zeros_like(t_ref_steps[:1])], dim=0)

    def get_sched_sigma(ref_t):
        if ref_t is None or (isinstance(ref_t, (int, float)) and ref_t == 0) or (isinstance(ref_t, torch.Tensor) and (ref_t == 0).all()):
            return torch.zeros_like(latents, dtype=torch.float64)

        if isinstance(ref_t, torch.Tensor):
            ref_t_in = ref_t.to(dtype=latents.dtype)
            if ref_t_in.ndim == 0:
                ref_t_in = ref_t_in.unsqueeze(0).expand(batch_size)
        else:
            ref_t_in = torch.full((batch_size,), float(ref_t), device=device, dtype=latents.dtype)

        if get_noise_scheduling_fn is not None:
            res = get_noise_scheduling_fn(ref_t_in, sigma_nu_tensor)
            return res['poly_sigma'].to(torch.float64)
        return torch.as_tensor(ref_t, dtype=torch.float64, device=device)

    if latents_already_noisy:
        x_next = latents.to(torch.float64) * padding_mask
    else:
        sigma_0 = get_sched_sigma(t_ref_steps[0])
        x_next = latents.to(torch.float64) * fit_shape(sigma_0, latents) * padding_mask

    for i in range(num_steps):
        x_cur = x_next
        t_cur_ref = t_ref_steps[i]
        t_next_ref = t_ref_steps[i + 1]

        sigma_cur = get_sched_sigma(t_cur_ref)
        if i == num_steps - 1 or (isinstance(t_next_ref, torch.Tensor) and (t_next_ref == 0).all()) or (not isinstance(t_next_ref, torch.Tensor) and t_next_ref == 0):
            sigma_next = torch.zeros_like(x_cur)
        else:
            sigma_next = get_sched_sigma(t_next_ref)

        # Optional stochastic churn.
        if isinstance(t_cur_ref, torch.Tensor) and t_cur_ref.ndim > 0:
            churn_val = min(S_churn / num_steps, np.sqrt(2) - 1)
            churn_gamma = torch.where(
                (t_cur_ref >= S_min) & (t_cur_ref <= S_max),
                torch.tensor(churn_val, device=t_cur_ref.device, dtype=t_cur_ref.dtype),
                torch.tensor(0.0, device=t_cur_ref.device, dtype=t_cur_ref.dtype),
            )
        else:
            churn_gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur_ref <= S_max else 0

        t_hat_ref = t_cur_ref + churn_gamma * t_cur_ref
        if round_sigma_fn is not None:
            t_hat_ref = round_sigma_fn(t_hat_ref)

        sigma_hat = get_sched_sigma(t_hat_ref)

        step_noise_scale = (sigma_hat ** 2 - sigma_cur ** 2).clamp(min=0).sqrt()
        step_noise_scale = fit_shape(step_noise_scale, x_cur)
        if isinstance(step_noise_scale, torch.Tensor) and step_noise_scale.shape != x_cur.shape and padding_exist:
            pad_width = []
            for dim_idx in range(x_cur.ndim - 1, -1, -1):
                if step_noise_scale.shape[dim_idx] == 1 or step_noise_scale.shape[dim_idx] == x_cur.shape[dim_idx]:
                    pad_width.extend([0, 0])
                else:
                    pad_width.extend([0, max(0, x_cur.shape[dim_idx] - step_noise_scale.shape[dim_idx])])
            step_noise_scale = torch.nn.functional.pad(step_noise_scale, tuple(pad_width))
        x_hat = (x_cur + step_noise_scale * S_noise * randn_like(x_cur)) * padding_mask

        # 1st-order Euler step (Eq. 8).
        y_hat = net(x_hat, sigma_hat, class_labels=class_labels).to(torch.float64) * padding_mask
        x_list.append(y_hat.clone().detach())

        if isinstance(t_next_ref, torch.Tensor) and t_next_ref.ndim > 0:
            if (t_next_ref < stop_sigma).all():
                return y_hat, x_list
        else:
            if t_next_ref < stop_sigma:
                return y_hat, x_list

        safe_sigma_hat = torch.where(sigma_hat == 0, torch.tensor(1e-8, device=sigma_hat.device, dtype=sigma_hat.dtype), sigma_hat)
        d_cur = (x_hat - y_hat) / fit_shape(safe_sigma_hat, x_cur)
        step_noise_scale = fit_shape(sigma_next - sigma_hat, x_cur)
        if isinstance(step_noise_scale, torch.Tensor) and step_noise_scale.shape != x_cur.shape and padding_exist:
            pad_width = []
            for dim_idx in range(x_cur.ndim - 1, -1, -1):
                if step_noise_scale.shape[dim_idx] == 1 or step_noise_scale.shape[dim_idx] == x_cur.shape[dim_idx]:
                    pad_width.extend([0, 0])
                else:
                    pad_width.extend([0, max(0, x_cur.shape[dim_idx] - step_noise_scale.shape[dim_idx])])
            step_noise_scale = torch.nn.functional.pad(step_noise_scale, tuple(pad_width))

        x_pred = x_hat + step_noise_scale * d_cur * padding_mask

        # Optional 2nd-order Heun correction.
        if solver == 'heun' and i < num_steps - 1:
            y_hat_prime = net(x_pred, sigma_next, class_labels=class_labels).to(torch.float64) * padding_mask
            x_list.append(y_hat_prime.clone().detach())
            safe_sigma_next = torch.where(sigma_next == 0, torch.tensor(1e-8, device=sigma_next.device, dtype=sigma_next.dtype), sigma_next)
            d_prime = (x_pred - y_hat_prime) / fit_shape(safe_sigma_next, x_cur)

            step_noise_scale = fit_shape(sigma_next - sigma_hat, x_hat)
            if isinstance(step_noise_scale, torch.Tensor) and step_noise_scale.shape != x_hat.shape and padding_exist:
                pad_width = []
                for dim_idx in range(x_cur.ndim - 1, -1, -1):
                    if step_noise_scale.shape[dim_idx] == 1 or step_noise_scale.shape[dim_idx] == x_hat.shape[dim_idx]:
                        pad_width.extend([0, 0])
                    else:
                        pad_width.extend([0, max(0, x_hat.shape[dim_idx] - step_noise_scale.shape[dim_idx])])
                step_noise_scale = torch.nn.functional.pad(step_noise_scale, tuple(pad_width))

            x_next = x_hat + step_noise_scale * (0.5 * d_cur + 0.5 * d_prime)
        else:
            x_next = x_pred

    return x_next, x_list


#----------------------------------------------------------------------------
# Deterministic Reverse Sampler for A2SM / EDM Inference (Section 2.3 & 6.1.1, Eq. 7, 8, 28).

def inference_edm_sampler(
    net, latents, class_labels=None, randn_like=torch.randn_like,
    num_steps=18, sigma_min=0.002, sigma_max=80, rho=7,
    solver='heun',
    S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
    stop_sigma=0.0, latents_already_noisy=False, padding_mask=1,
    **kwargs,
):
    """Reverse ODE sampler supporting scalar and element-wise anisotropic schedules (Eq. 7-8, 28).

    Returns:
        (x_N, y_hat_list): Final reconstructed/generated tensor x_N and intermediate D_theta estimates.
    """
    assert solver in ['euler', 'heun'], f"Unsupported solver: {solver}"
    if _get_net_attr(net, "get_noise_scheduling") is not None:
        return inference_edm_sampler_with_scheduler(
            net=net, latents=latents, class_labels=class_labels, randn_like=randn_like,
            num_steps=num_steps, sigma_min=sigma_min, sigma_max=sigma_max, rho=rho,
            solver=solver,
            S_churn=S_churn, S_min=S_min, S_max=S_max, S_noise=S_noise,
            stop_sigma=stop_sigma, latents_already_noisy=latents_already_noisy, padding_mask=padding_mask,
            **kwargs,
        )

    gamma = rho  # Schedule warping exponent gamma in Eq. (7) and Eq. (28).
    batch_size = latents.shape[0]
    device = latents.device

    if isinstance(padding_mask, float) and padding_mask == 1:
        padding_exist = False
    else:
        padding_exist = True
    padding_mask = torch.as_tensor(padding_mask, device=device)

    net_sigma_max = _get_net_attr(net, 'sigma_max', float('inf'))
    net_sigma_min = _get_net_attr(net, 'sigma_min', 0.0)
    round_sigma_fn = _get_net_attr(net, 'round_sigma', lambda s: torch.as_tensor(s))

    if isinstance(sigma_max, torch.Tensor):
        sigma_eval = torch.clamp(sigma_max, max=net_sigma_max).unsqueeze(0).to(device)
        sigma_eval = sigma_eval.expand([num_steps] + ([-1] * (len(sigma_eval.shape) - 1)))
    else:
        sigma_eval = min(sigma_max, net_sigma_max)

    if isinstance(sigma_min, torch.Tensor):
        sigma_end = torch.clamp(sigma_min, min=net_sigma_min).unsqueeze(0).to(device)
        sigma_end = sigma_end.expand([num_steps] + ([-1] * (len(sigma_end.shape) - 1)))
    else:
        sigma_end = max(sigma_min, net_sigma_min)

    x_list = []

    # Anisotropic / isotropic time step discretization {Sigma_0, ..., Sigma_N} (Eq. 7 & Eq. 28).
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    step_indices = fit_shape(step_indices, sigma_eval)
    step_indices = fit_shape(step_indices, sigma_end)
    if num_steps <= 1:
        sigma_steps = sigma_eval + step_indices * 0.0
    else:
        sigma_steps = (
            sigma_eval ** (1 / gamma)
            + step_indices / (num_steps - 1) * (sigma_end ** (1 / gamma) - sigma_eval ** (1 / gamma))
        ) ** gamma

    sigma_steps = torch.cat([round_sigma_fn(sigma_steps), torch.zeros_like(sigma_steps[:1])], dim=0)  # Sigma_N = 0

    if latents_already_noisy:
        x_next = latents.to(torch.float64) * padding_mask
    else:
        x_next = latents.to(torch.float64) * fit_shape(sigma_steps[0], latents) * padding_mask

    for i in range(num_steps):  # i = 0, ..., N - 1
        x_cur = x_next
        sigma_cur = sigma_steps[i]
        sigma_next = sigma_steps[i + 1]

        # Optional stochastic churn.
        if isinstance(sigma_cur, torch.Tensor) and sigma_cur.ndim > 0:
            churn_val = min(S_churn / num_steps, np.sqrt(2) - 1)
            churn_gamma = torch.where(
                (sigma_cur >= S_min) & (sigma_cur <= S_max),
                torch.tensor(churn_val, device=sigma_cur.device, dtype=sigma_cur.dtype),
                torch.tensor(0.0, device=sigma_cur.device, dtype=sigma_cur.dtype),
            )
        else:
            churn_gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= sigma_cur <= S_max else 0

        sigma_hat = round_sigma_fn(sigma_cur + churn_gamma * sigma_cur)
        step_noise_scale = (sigma_hat ** 2 - sigma_cur ** 2).clamp(min=0).sqrt()
        step_noise_scale = fit_shape(step_noise_scale, x_cur)

        if isinstance(step_noise_scale, torch.Tensor) and step_noise_scale.shape != x_cur.shape and padding_exist:
            pad_width = []
            for dim_idx in range(x_cur.ndim - 1, -1, -1):
                if step_noise_scale.shape[dim_idx] == 1 or step_noise_scale.shape[dim_idx] == x_cur.shape[dim_idx]:
                    pad_width.extend([0, 0])
                else:
                    pad_width.extend([0, max(0, x_cur.shape[dim_idx] - step_noise_scale.shape[dim_idx])])
            step_noise_scale = torch.nn.functional.pad(step_noise_scale, tuple(pad_width))
        x_hat = (x_cur + step_noise_scale * S_noise * randn_like(x_cur)) * padding_mask

        # Prepare noise scale input for D_theta(x_i; Sigma_i).
        sigma_hat_net = sigma_hat
        if padding_exist:
            sigma_hat_net = torch.mean(sigma_hat, dim=list(range(1, sigma_hat.ndim)), keepdim=True)
        elif isinstance(sigma_hat_net, torch.Tensor) and sigma_hat_net.ndim == x_hat.ndim:
            if sigma_hat_net.shape != x_hat.shape:
                sigma_hat_net = sigma_hat_net.expand_as(x_hat)

        if isinstance(sigma_hat_net, torch.Tensor):
            if sigma_hat_net.ndim == 0:
                sigma_hat_net = sigma_hat_net.unsqueeze(0).expand(batch_size)
            elif sigma_hat_net.shape[0] != batch_size:
                sigma_hat_net = sigma_hat_net.expand([batch_size] + list(sigma_hat_net.shape[1:]))

        # 1st-order Euler step: d_i = (x_i - D_theta(x_i; Sigma_i)) / Sigma_i (Eq. 8).
        y_hat = net(x_hat, sigma_hat_net, class_labels).to(torch.float64) * padding_mask
        x_list.append(y_hat.clone().detach())

        if isinstance(sigma_next, torch.Tensor) and sigma_next.ndim > 0:
            if (sigma_next < stop_sigma).all():
                return y_hat, x_list
        else:
            if sigma_next < stop_sigma:
                return y_hat, x_list

        d_cur = (x_hat - y_hat) / fit_shape(sigma_hat_net, x_cur)
        step_noise_scale = fit_shape(sigma_next - sigma_hat, x_cur)
        if isinstance(step_noise_scale, torch.Tensor) and step_noise_scale.shape != x_cur.shape and padding_exist:
            pad_width = []
            for dim_idx in range(x_cur.ndim - 1, -1, -1):
                if step_noise_scale.shape[dim_idx] == 1 or step_noise_scale.shape[dim_idx] == x_cur.shape[dim_idx]:
                    pad_width.extend([0, 0])
                else:
                    pad_width.extend([0, max(0, x_cur.shape[dim_idx] - step_noise_scale.shape[dim_idx])])
            step_noise_scale = torch.nn.functional.pad(step_noise_scale, tuple(pad_width))

        x_pred = x_hat + step_noise_scale * d_cur * padding_mask

        # Optional 2nd-order Heun correction.
        if solver == 'heun' and i < num_steps - 1:
            sigma_next_net = sigma_next
            if padding_exist:
                sigma_next_net = torch.mean(sigma_next, dim=list(range(1, sigma_next.ndim)), keepdim=True)
            elif isinstance(sigma_next_net, torch.Tensor) and sigma_next_net.ndim == x_pred.ndim:
                if sigma_next_net.shape != x_pred.shape:
                    sigma_next_net = sigma_next_net.expand_as(x_pred)

            if isinstance(sigma_next_net, torch.Tensor):
                if sigma_next_net.ndim == 0:
                    sigma_next_net = sigma_next_net.unsqueeze(0).expand(batch_size)
                elif sigma_next_net.shape[0] != batch_size:
                    sigma_next_net = sigma_next_net.expand([batch_size] + list(sigma_next_net.shape[1:]))
            y_hat_prime = net(x_pred, sigma_next_net, class_labels).to(torch.float64) * padding_mask
            x_list.append(y_hat_prime.clone().detach())
            d_prime = (x_pred - y_hat_prime) / fit_shape(sigma_next_net, x_cur)

            step_noise_scale = fit_shape(sigma_next - sigma_hat, x_hat)
            if isinstance(step_noise_scale, torch.Tensor) and step_noise_scale.shape != x_hat.shape and padding_exist:
                pad_width = []
                for dim_idx in range(x_cur.ndim - 1, -1, -1):
                    if step_noise_scale.shape[dim_idx] == 1 or step_noise_scale.shape[dim_idx] == x_hat.shape[dim_idx]:
                        pad_width.extend([0, 0])
                    else:
                        pad_width.extend([0, max(0, x_hat.shape[dim_idx] - step_noise_scale.shape[dim_idx])])
                step_noise_scale = torch.nn.functional.pad(step_noise_scale, tuple(pad_width))

            x_next = x_hat + step_noise_scale * (0.5 * d_cur + 0.5 * d_prime)
        else:
            x_next = x_pred

    return x_next, x_list
