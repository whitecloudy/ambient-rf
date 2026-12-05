"""Deterministic piecewise-interpolated EDM noise schedule for A2SM (Interp-Schedule).

Implements Section 6.2.1 (Equations 29-30) of the A2SM paper:
given a reference scalar noise level sigma_ref and element-wise observed noise SD
Sigma_nu, maps (sigma_ref, RMS[Sigma_nu]) to normalized times and interpolates each
coordinate's noise trajectory smoothly between sigma_min, Sigma_nu, and sigma_max
using the schedule warping exponent gamma (exposed as `rho` for API compatibility).
"""

import torch
import torch.nn as nn


class PolynomialNoiseScheduler(nn.Module):
    """Piecewise-interpolated anisotropic EDM noise schedule (Section 6.2.1, Eq. 29-30)."""

    @property
    def scheduler_mode(self):
        return getattr(self, '_scheduler_mode', self.__dict__.get('scheduler_mode', 'no_nn_scheduler'))

    @scheduler_mode.setter
    def scheduler_mode(self, value):
        self._scheduler_mode = value

    def __getstate__(self):
        state = super().__getstate__()
        state['scheduler_mode'] = getattr(self, 'scheduler_mode', 'no_nn_scheduler')
        state['out_dim'] = getattr(self, 'out_dim', [16, 14, 52])
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        if 'scheduler_mode' not in self.__dict__:
            self.scheduler_mode = 'no_nn_scheduler'
        if 'out_dim' not in self.__dict__:
            self.out_dim = [16, 14, 52]

    def __init__(
        self,
        m=50,
        out_dim=[16, 14, 52],
        sigma_max=80,
        sigma_min=0.002,
        rho=7,
        mlp_hidden_dim=None,
        cnn_dim=32,
        scheduler_mode='no_nn_scheduler',
    ):
        super().__init__()
        self.out_dim = out_dim
        self.shape = (-1,) + tuple(self.out_dim)
        self.scheduler_mode = 'no_nn_scheduler'

        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho  # Schedule warping exponent gamma in Eq. (7) and (29)-(30).
        gamma = self.rho
        self.sigma_max_rho = self.sigma_max ** (1 / gamma)
        self.sigma_min_rho = self.sigma_min ** (1 / gamma)

    def _compute_tau_nu(self, sigma_nu_f64):
        """Compute normalized reverse-time coordinate corresponding to RMS[Sigma_nu]."""
        gamma = self.rho
        if sigma_nu_f64.ndim > 1:
            sigma_bar_nu = torch.sqrt(torch.mean(sigma_nu_f64 ** 2, dim=list(range(1, sigma_nu_f64.ndim))))
        else:
            sigma_bar_nu = sigma_nu_f64.abs()
        sigma_bar_nu_clamped = torch.clamp(sigma_bar_nu, min=self.sigma_min, max=self.sigma_max)
        sigma_bar_nu_gamma = sigma_bar_nu_clamped ** (1 / gamma)
        tau_nu = (self.sigma_max_rho - sigma_bar_nu_gamma) / (self.sigma_max_rho - self.sigma_min_rho)
        return torch.clamp(tau_nu, min=0.0, max=1.0)

    def _compute_t_from_sigma(self, sigma_ref):
        """Map reference noise level sigma_ref to reverse-time coordinate in [0, 1]."""
        gamma = self.rho
        if not isinstance(sigma_ref, torch.Tensor):
            sigma_ref_f64 = torch.tensor(sigma_ref, dtype=torch.float64)
        else:
            sigma_ref_f64 = sigma_ref.to(torch.float64)

        if sigma_ref_f64.ndim > 1:
            sigma_ref_rms = torch.sqrt(torch.mean(sigma_ref_f64 ** 2, dim=list(range(1, sigma_ref_f64.ndim))))
        else:
            sigma_ref_rms = sigma_ref_f64

        sigma_ref_gamma = sigma_ref_rms ** (1 / gamma)
        return (self.sigma_max_rho - sigma_ref_gamma) / (self.sigma_max_rho - self.sigma_min_rho)

    def _compute_interp_sigma(self, t_rev_f64, tau_nu_f64, sigma_nu_f64):
        """Evaluate piecewise-interpolated coordinate-wise noise scale Sigma_i(t) (Eq. 30)."""
        gamma = self.rho
        sigma_nu_clamped = torch.clamp(sigma_nu_f64, min=self.sigma_min, max=self.sigma_max)
        sigma_nu_gamma = sigma_nu_clamped ** (1 / gamma)

        # High-noise regime (t_rev < tau_nu, corresponding to paper t >= tau_nu):
        # interpolate between sigma_max and sigma_nu,i in warped space.
        tau_nu_safe = torch.clamp(tau_nu_f64.abs(), min=1e-8) * torch.sign(tau_nu_f64 + 1e-12)
        base_high = self.sigma_max_rho + (t_rev_f64 / tau_nu_safe) * (sigma_nu_gamma - self.sigma_max_rho)
        sigma_high = torch.clamp(base_high, min=1e-8) ** gamma

        # Low-noise regime (t_rev >= tau_nu, corresponding to paper t < tau_nu):
        # interpolate between sigma_nu,i and sigma_min in warped space.
        denom = tau_nu_f64 - 1.0
        denom_safe = torch.clamp(denom.abs(), min=1e-8) * torch.sign(denom + 1e-12)
        base_low = self.sigma_min_rho + (t_rev_f64 - 1.0) / denom_safe * (sigma_nu_gamma - self.sigma_min_rho)
        sigma_low = torch.clamp(base_low, min=1e-8) ** gamma

        t_aligned = t_rev_f64
        while t_aligned.ndim < tau_nu_f64.ndim:
            t_aligned = t_aligned.unsqueeze(-1)

        return torch.where(t_aligned < tau_nu_f64, sigma_high, sigma_low)

    def forward(self, z, sigma, sigma_t_n, abd=None):
        """Compute piecewise-interpolated anisotropic noise SD tensor Sigma_t.

        Args:
            z: Unused (kept for call-site compatibility).
            sigma: Reference noise SD sigma_ref (scalar or [B, ...]).
            sigma_t_n: Element-wise observed noise SD Sigma_nu ([B, ...]).
            abd: Unused (kept for call-site compatibility).
        """
        sigma_nu = sigma_t_n
        batch_size = sigma_nu.size(0)
        orig_shape = sigma_nu.shape

        if not isinstance(sigma, torch.Tensor):
            sigma_ref_f64 = torch.tensor(sigma, device=sigma_nu.device, dtype=torch.float64)
        else:
            sigma_ref_f64 = sigma.to(device=sigma_nu.device, dtype=torch.float64)

        sigma_nu_f64 = sigma_nu.to(torch.float64)
        sigma_expanded = sigma_ref_f64
        while sigma_expanded.ndim < sigma_nu.ndim:
            sigma_expanded = sigma_expanded.unsqueeze(-1)
        sigma_expanded = sigma_expanded.expand(orig_shape)

        out_of_bounds = (sigma_expanded > self.sigma_max) | (sigma_expanded < self.sigma_min)
        if torch.all(out_of_bounds):
            return sigma_expanded, None

        t_rev = self._compute_t_from_sigma(sigma_ref_f64)
        tau_nu = self._compute_tau_nu(sigma_nu_f64)

        t_view_clamped = torch.clamp(t_rev.reshape(batch_size, 1), min=0.0, max=1.0)
        tau_nu_flat = tau_nu.reshape(batch_size, 1)
        sigma_nu_flat = sigma_nu_f64.reshape(batch_size, -1)

        sigma_flat = self._compute_interp_sigma(t_view_clamped, tau_nu_flat, sigma_nu_flat)
        target_shape = (batch_size,) + tuple(self.out_dim) if len(orig_shape) == 1 else orig_shape
        interp_sigma = sigma_flat.reshape(target_shape)

        if torch.any(out_of_bounds):
            return torch.where(out_of_bounds, sigma_expanded, interp_sigma), None

        return interp_sigma, None
