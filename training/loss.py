# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Loss functions for Anisotropic Ambient Score Matching (A2SM).

Implements:
- EDMLoss: Algorithm 1 (A2SM loss Eq. 16 + Consistency loss Eq. 17-18 + element-wise
  clamping Eq. 19) and all ablation variants in Section 6.2 & Table 1:
    * A2SM (default)
    * A2SM (clamp w/ max(Sigma_nu)): max_sigma_clip=True
    * Iso ASM (A2SM Fwd): iso_asm_loss_only=True
    * EDM (A2SM Fwd): no_asm2=True
    * EDM baseline (Sigma_nu = 0): no_asm=True
- EDMLoss_with_scheduler: A2SM (Interp-Schedule) ablation (Section 6.2.1, Eq. 29-30).
"""

import torch
from torch_utils import persistence
from training.sampler import (
    edm_sampler,
    edm_sampler_with_scheduler,
    padding_mask_from_original_shape,
)


def from_x0_pred_to_xnature_pred_ve_to_ve_modify(y_hat, x_t, sigma_t, sigma_nu):
    """Map clean posterior prediction y_hat = D_theta(x_t; Sigma_t) to E[x_nu | x_t] (Eq. 15).

    E[x_nu | x_t] = ((Sigma_t^2 - Sigma_nu^2) / Sigma_t^2) * y_hat
                  + (Sigma_nu^2 / Sigma_t^2) * x_t
    """
    variance_ratio = (sigma_nu / sigma_t) ** 2
    return (1 - variance_ratio) * y_hat + variance_ratio * x_t


def _get_net_attr(net, name):
    if hasattr(net, name):
        return getattr(net, name)
    elif hasattr(net, 'module') and hasattr(net.module, name):
        return getattr(net.module, name)
    return None


def _rms_mean_current_sigma(sigma_tensor, padding_mask=None):
    """Compute per-sample RMS across non-batch dimensions: sigma_bar = RMS[Sigma]."""
    if not isinstance(sigma_tensor, torch.Tensor) or sigma_tensor.ndim <= 1:
        return sigma_tensor
    dims = tuple(range(1, sigma_tensor.ndim))
    if isinstance(padding_mask, torch.Tensor):
        mask = padding_mask.to(dtype=sigma_tensor.dtype, device=sigma_tensor.device)
        target_shape = torch.broadcast_shapes(sigma_tensor.shape, mask.shape)
        valid_count = torch.sum(mask, dim=dims, keepdim=True).clamp(min=1.0)
        rms = torch.sqrt(torch.sum((sigma_tensor ** 2) * mask, dim=dims, keepdim=True) / valid_count)
        return (rms * mask).expand(target_shape)
    rms = torch.sqrt(torch.mean(sigma_tensor ** 2, dim=dims, keepdim=True))
    return rms.expand_as(sigma_tensor)


def _safe_nonzero_sigma(sigma, eps=1e-8):
    if isinstance(sigma, torch.Tensor):
        return torch.where(sigma < eps, torch.tensor(eps, dtype=sigma.dtype, device=sigma.device), sigma)
    if sigma < eps:
        return eps
    return sigma


def _clamp_sigma_min(sigma_t_scalar, sigma_nu, eps=1e-6, max_sigma_clip=False):
    """Construct target diffusion noise scale Sigma_t via clamping (Eq. 19 & Section 6.2.1).

    Args:
        sigma_t_scalar: Sampled base isotropic noise SD sigma_t.
        sigma_nu: Element-wise observed noise SD Sigma_nu.
        eps: Numerical stability offset rho > 0 (default 1e-6 in Table 2).
        max_sigma_clip: If True, global clamping max(sigma_t, max(Sigma_nu) + rho);
            otherwise element-wise clamping max(sigma_t, Sigma_nu + rho) (Eq. 19).
    """
    rho_offset = eps
    if max_sigma_clip and sigma_nu.ndim > 1:
        sigma_nu_max = torch.amax(
            sigma_nu, dim=tuple(range(1, sigma_nu.ndim)), keepdim=True
        )
        return torch.clamp(sigma_t_scalar, min=sigma_nu_max + rho_offset)
    return torch.clamp(sigma_t_scalar, min=sigma_nu + rho_offset)


#----------------------------------------------------------------------------
# A2SM + Consistency Training Objective (Algorithm 1, Eq. 16-19, Table 1).

@persistence.persistent_class
class EDMLoss:
    def __init__(
        self,
        P_mean=-1.2,
        P_std=1.2,
        sigma_data=0.5,
        num_primes=4,
        num_consistency_steps=4,
        consistency_coeff=1.0,
        consistency_batch_size_per_gpu=4,
        with_weight=True,
        with_grad=False,
        no_asm=False,
        no_asm2=False,
        iso_asm_loss_only=False,
        max_sigma_clip=False,
    ):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

        # Ablation flags (Section 6.2 & Table 1):
        self.no_asm = no_asm                        # EDM baseline (Sigma_nu = 0)
        self.no_asm2 = no_asm2                      # EDM (A2SM Fwd)
        self.iso_asm_loss_only = iso_asm_loss_only  # Iso ASM (A2SM Fwd)
        self.max_sigma_clip = max_sigma_clip        # A2SM (clamp w/ max(Sigma_nu))

        # Consistency loss hyperparameters (K, N_con, lambda_con):
        self.num_consistency_steps = num_consistency_steps
        self.num_primes = num_primes
        self.consistency_coeff = consistency_coeff
        self.consistency_batch_size = consistency_batch_size_per_gpu
        self.with_weight = with_weight
        self.with_grad = with_grad

    def __call__(self, net, images, labels=None, current_sigma=0.0, augment_pipe=None, original_shape=None):
        x_nu = images  # Noisy observed CSI x_nu = y + Sigma_nu * eps_nu (Eq. 9).
        if isinstance(current_sigma, torch.Tensor):
            sigma_nu = current_sigma.detach().clone()
        else:
            sigma_nu = torch.tensor(current_sigma, device=x_nu.device, dtype=x_nu.dtype)
        while sigma_nu.ndim < x_nu.ndim:
            sigma_nu = sigma_nu.unsqueeze(-1)
        sigma_nu = sigma_nu.expand_as(x_nu)

        if original_shape is not None:
            padding_mask = padding_mask_from_original_shape(original_shape, x_nu.shape)
        else:
            padding_mask = torch.ones_like(x_nu)

        sigma_nu = sigma_nu * padding_mask

        # EDM baseline: ignore observed noise by setting Sigma_nu = 0 during training.
        if self.no_asm:
            sigma_nu = torch.zeros_like(sigma_nu)

        # Algorithm 1, Line 1-2: sample sigma_t and clamp element-wise Sigma_t = max(sigma_t, Sigma_nu + rho).
        eta = torch.randn([x_nu.shape[0]] + ([1] * (x_nu.ndim - 1)), device=x_nu.device)
        sigma_t_scalar = (eta * self.P_std + self.P_mean).exp()
        sigma_t = _clamp_sigma_min(sigma_t_scalar, sigma_nu, eps=1e-6, max_sigma_clip=self.max_sigma_clip)

        # Algorithm 1, Line 3: x_t = x_nu + sqrt(Sigma_t^2 - Sigma_nu^2) * eps_tilde (Eq. 12).
        eps_tilde = torch.randn_like(x_nu)
        added_noise = eps_tilde * torch.sqrt(sigma_t ** 2 - sigma_nu ** 2)
        x_t = (x_nu + added_noise) * padding_mask

        # Algorithm 1, Line 4: y_hat = D_theta(x_t; Sigma_t).
        y_hat = net(x_t, sigma_t, labels, augment_labels=None)

        nonzero_sigma_t = _safe_nonzero_sigma(sigma_t, eps=1e-8)

        # Loss noise scale selection for main objective (Table 1).
        loss_sigma_t = nonzero_sigma_t
        loss_sigma_nu = sigma_nu
        if self.no_asm2:
            # EDM (A2SM Fwd): same A2SM forward process, standard EDM loss target x_nu.
            loss_sigma_nu = torch.zeros_like(sigma_nu)
        elif self.iso_asm_loss_only:
            # Iso ASM (A2SM Fwd): same A2SM forward process, scalar RMS scales (sigma_bar_t, sigma_bar_nu).
            loss_sigma_nu = _rms_mean_current_sigma(sigma_nu, padding_mask)
            loss_sigma_t = _safe_nonzero_sigma(_rms_mean_current_sigma(sigma_t, padding_mask))

        # Algorithm 1, Line 5-6: A2SM loss (Eq. 16).
        x_nu_pred = from_x0_pred_to_xnature_pred_ve_to_ve_modify(y_hat, x_t, loss_sigma_t, loss_sigma_nu)
        lambda_weight = (loss_sigma_t ** 2 + self.sigma_data ** 2) / (loss_sigma_t * self.sigma_data) ** 2
        loss = lambda_weight * ((x_nu_pred - x_nu) ** 2)
        return_sigma_t = sigma_t

        # Algorithm 1, Line 8-17: Consistency loss (Eq. 17-18).
        if self.consistency_coeff > 0:
            eta_prime = torch.randn_like(eta)
            sigma_t_prime_raw = (eta_prime * self.P_std + self.P_mean).exp()
            sigma_t_prime = torch.clamp(sigma_t_prime_raw, max=sigma_t)

            con_batch_size = min(self.consistency_batch_size, x_t.shape[0])
            c_x_t = x_t[:con_batch_size].repeat_interleave(self.num_primes, dim=0)
            c_sigma_t = sigma_t[:con_batch_size].repeat_interleave(self.num_primes, dim=0)
            c_sigma_t_prime = sigma_t_prime[:con_batch_size].repeat_interleave(self.num_primes, dim=0)
            c_labels = labels[:con_batch_size].repeat_interleave(self.num_primes, dim=0) if labels is not None else None
            c_padding_mask = padding_mask[:con_batch_size].repeat_interleave(self.num_primes, dim=0)

            # Sample K stochastic trajectories from Sigma_t to Sigma_{t'} over N_con steps (Eq. 20).
            with torch.no_grad() if not self.with_grad else torch.enable_grad():
                x_t_prime = edm_sampler(
                    net,
                    c_x_t,
                    class_labels=c_labels,
                    num_steps=self.num_consistency_steps,
                    sigma_min=c_sigma_t_prime,
                    sigma_max=c_sigma_t,
                    padding_mask=c_padding_mask,
                )

            # Average clean predictions across K trajectories: y_hat_prime_mean = (1/K) sum_k D_theta(x_{t'}^{(k)}; Sigma_{t'}).
            y_hat_prime = net(x_t_prime, c_sigma_t_prime, c_labels)
            y_hat_prime = y_hat_prime.reshape(con_batch_size, self.num_primes, *y_hat_prime.shape[1:])
            y_hat_prime_mean = y_hat_prime.mean(dim=1)

            con_loss = (y_hat_prime_mean - y_hat[:con_batch_size]) ** 2
            con_weight = lambda_weight[:con_batch_size] if self.with_weight else 1.0
            loss_con_part = self.consistency_coeff * con_weight * con_loss
            loss = torch.cat([loss[:con_batch_size] + loss_con_part, loss[con_batch_size:]], dim=0)

        loss = loss * padding_mask
        return loss, y_hat, return_sigma_t, None


#----------------------------------------------------------------------------
# A2SM (Interp-Schedule) Loss (Section 6.2.1, Equations 29-30).

@persistence.persistent_class
class EDMLoss_with_scheduler:
    def __init__(
        self,
        P_mean=-1.2,
        P_std=1.2,
        sigma_data=0.5,
        num_primes=4,
        num_consistency_steps=4,
        consistency_coeff=1.0,
        consistency_batch_size_per_gpu=4,
        with_weight=True,
        with_grad=False,
        no_asm=False,
        no_asm2=False,
        iso_asm_loss_only=False,
        max_sigma_clip=False,
        sigma_max=80,
        kl_coeff=1.0,
        **kwargs,
    ):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

        self.no_asm = no_asm
        self.no_asm2 = no_asm2
        self.iso_asm_loss_only = iso_asm_loss_only
        self.max_sigma_clip = max_sigma_clip

        self.num_consistency_steps = num_consistency_steps
        self.num_primes = num_primes
        self.consistency_coeff = consistency_coeff
        self.consistency_batch_size = consistency_batch_size_per_gpu
        self.with_weight = with_weight
        self.with_grad = with_grad
        self.sigma_max = sigma_max

    def __call__(self, net, images, labels=None, current_sigma=0.0, augment_pipe=None, original_shape=None):
        x_nu_f64 = images.to(torch.float64)
        sigma_nu_f64 = torch.as_tensor(current_sigma, dtype=torch.float64, device=images.device)
        while sigma_nu_f64.ndim < x_nu_f64.ndim:
            sigma_nu_f64 = sigma_nu_f64.unsqueeze(-1)
        sigma_nu_f64 = sigma_nu_f64.expand_as(x_nu_f64)

        if original_shape is not None:
            padding_mask = padding_mask_from_original_shape(original_shape, images.shape)
        else:
            padding_mask = torch.ones_like(images)

        if self.no_asm:
            sigma_nu_f64 = torch.zeros_like(sigma_nu_f64)

        # Sample scalar reference noise level sigma_ref and clamp by RMS[Sigma_nu] + rho (Section 6.2.1).
        eta = torch.randn([images.shape[0]] + ([1] * (images.ndim - 1)), device=images.device, dtype=torch.float64)
        sigma_ref_f64 = (eta * self.P_std + self.P_mean).exp()

        sigma_bar_nu = torch.sqrt(torch.mean(sigma_nu_f64 ** 2, dim=list(range(1, sigma_nu_f64.ndim))))
        sigma_bar_nu_aligned = sigma_bar_nu.reshape(-1, *[1] * (sigma_nu_f64.ndim - 1))
        sigma_ref_f64 = torch.clamp(sigma_ref_f64, min=sigma_bar_nu_aligned + 1e-6)

        get_noise_scheduling_fn = _get_net_attr(net, "get_noise_scheduling")
        assert get_noise_scheduling_fn is not None, "net must provide get_noise_scheduling in EDMLoss_with_scheduler"

        noise_schedule_dict = get_noise_scheduling_fn(sigma_ref_f64, sigma_nu_f64)
        sigma_t_f64 = noise_schedule_dict['poly_sigma'].to(torch.float64)

        # Further-corrupt observed CSI x_nu to x_t (Eq. 12).
        diff_sq = torch.clamp(sigma_t_f64 ** 2 - sigma_nu_f64 ** 2, min=1e-12)
        eps_tilde_f64 = torch.randn_like(x_nu_f64, dtype=torch.float64)
        x_t_f64 = (x_nu_f64 + eps_tilde_f64 * torch.sqrt(diff_sq)) * padding_mask

        y_hat = net(x_t_f64, sigma_t_f64, class_labels=labels, augment_labels=None).to(torch.float64)

        if isinstance(sigma_t_f64, torch.Tensor):
            nonzero_sigma_t_f64 = torch.where(
                sigma_t_f64 == 0.0,
                torch.tensor(1e-8, dtype=torch.float64, device=sigma_t_f64.device),
                sigma_t_f64,
            )
        elif sigma_t_f64 == 0.0:
            nonzero_sigma_t_f64 = 1e-8
        else:
            nonzero_sigma_t_f64 = sigma_t_f64

        loss_sigma_t_f64 = nonzero_sigma_t_f64
        loss_sigma_nu_f64 = sigma_nu_f64
        if self.no_asm2:
            loss_sigma_nu_f64 = torch.zeros_like(sigma_nu_f64)
        elif self.iso_asm_loss_only:
            loss_sigma_nu_f64 = _rms_mean_current_sigma(sigma_nu_f64, padding_mask)
            loss_sigma_t_f64 = _safe_nonzero_sigma(_rms_mean_current_sigma(sigma_t_f64, padding_mask))

        x_nu_pred_f64 = from_x0_pred_to_xnature_pred_ve_to_ve_modify(y_hat, x_t_f64, loss_sigma_t_f64, loss_sigma_nu_f64)
        lambda_weight_f64 = (loss_sigma_t_f64 ** 2 + self.sigma_data ** 2) / (loss_sigma_t_f64 * self.sigma_data) ** 2
        loss = lambda_weight_f64 * ((x_nu_pred_f64 - x_nu_f64) ** 2)
        return_sigma_t = sigma_t_f64

        # Consistency loss along the piecewise-interpolated schedule.
        if self.consistency_coeff > 0:
            eta_prime = torch.randn_like(eta, dtype=torch.float64)
            sigma_ref_prime_f64 = (eta_prime * self.P_std + self.P_mean).exp()
            sigma_ref_prime_f64 = torch.clamp(sigma_ref_prime_f64, max=sigma_ref_f64)

            new_schedule_dict = get_noise_scheduling_fn(sigma_ref_prime_f64, loss_sigma_nu_f64)
            sigma_t_prime_f64 = new_schedule_dict['poly_sigma'].to(torch.float64)

            con_batch_size = min(self.consistency_batch_size, x_t_f64.shape[0])
            c_x_t_f64 = x_t_f64[:con_batch_size].repeat_interleave(self.num_primes, dim=0)
            c_sigma_t_f64 = sigma_t_f64[:con_batch_size].repeat_interleave(self.num_primes, dim=0)
            c_sigma_t_prime_f64 = sigma_t_prime_f64[:con_batch_size].repeat_interleave(self.num_primes, dim=0)
            c_sigma_ref_f64 = sigma_ref_f64[:con_batch_size].repeat_interleave(self.num_primes, dim=0)
            c_sigma_ref_prime_f64 = sigma_ref_prime_f64[:con_batch_size].repeat_interleave(self.num_primes, dim=0)
            c_sigma_nu_f64 = loss_sigma_nu_f64[:con_batch_size].repeat_interleave(self.num_primes, dim=0)
            c_labels = labels[:con_batch_size].repeat_interleave(self.num_primes, dim=0) if labels is not None else None
            c_padding_mask = padding_mask[:con_batch_size].repeat_interleave(self.num_primes, dim=0)

            consistency_schedule_dict = {
                'poly_sigma': c_sigma_t_f64,
                'sigma_ref': c_sigma_ref_f64,
                'current_sigma': c_sigma_nu_f64,
            }

            with torch.no_grad() if not self.with_grad else torch.enable_grad():
                x_t_prime = edm_sampler_with_scheduler(
                    net,
                    c_x_t_f64,
                    class_labels=c_labels,
                    num_steps=self.num_consistency_steps,
                    sigma_min=c_sigma_t_prime_f64,
                    sigma_max=c_sigma_t_f64,
                    padding_mask=c_padding_mask,
                    noise_schedule_dict=consistency_schedule_dict,
                    new_sigma_ref=c_sigma_ref_prime_f64,
                ).to(torch.float64)

            y_hat_prime = net(x_t_prime, c_sigma_t_prime_f64, class_labels=c_labels).to(torch.float64)
            y_hat_prime = y_hat_prime.reshape(con_batch_size, self.num_primes, *y_hat_prime.shape[1:])
            y_hat_prime_mean = y_hat_prime.mean(dim=1)

            con_loss = (y_hat_prime_mean - y_hat[:con_batch_size]) ** 2
            con_weight = lambda_weight_f64[:con_batch_size] if self.with_weight else 1.0
            loss_con_part = self.consistency_coeff * con_weight * con_loss
            loss = torch.cat([loss[:con_batch_size] + loss_con_part, loss[con_batch_size:]], dim=0)

        loss = loss * padding_mask
        return loss, y_hat, return_sigma_t, None

#----------------------------------------------------------------------------
