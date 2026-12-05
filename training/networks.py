# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Model architectures and EDM preconditioning schemes for A2SM.

Includes:
- RF_SongUNet: CNN-based U-Net backbone adapted from Song et al. [22] for wireless CSI
  (unconditional denoising in Sections 6 & 7.1, and uplink-conditioned FDD downlink
  prediction with multi-scale cross-attention in Section 7.2).
- EDMPrecond: Element-wise EDM preconditioning (Equations 3-4) with scalar RMS noise
  conditioning c_noise(Sigma) = (1/4) ln(RMS[Sigma]) (Section 4).
- EDMPrecond_with_scheduler: EDMPrecond paired with the deterministic piecewise-interpolated
  EDM schedule (A2SM Interp-Schedule ablation in Section 6.2.1, Equations 29-30).
"""

import math
import numpy as np
import torch
from torch.nn.functional import silu
from huggingface_hub import PyTorchModelHubMixin

from torch_utils import persistence
from training.auxiliary_latent_enc_n_dec import PolynomialNoiseScheduler


#----------------------------------------------------------------------------
# Unified routine for initializing weights and biases.

def weight_init(shape, mode, fan_in, fan_out):
    if mode == 'xavier_uniform': return np.sqrt(6 / (fan_in + fan_out)) * (torch.rand(*shape) * 2 - 1)
    if mode == 'xavier_normal':  return np.sqrt(2 / (fan_in + fan_out)) * torch.randn(*shape)
    if mode == 'kaiming_uniform': return np.sqrt(3 / fan_in) * (torch.rand(*shape) * 2 - 1)
    if mode == 'kaiming_normal':  return np.sqrt(1 / fan_in) * torch.randn(*shape)
    raise ValueError(f'Invalid init mode "{mode}"')

#----------------------------------------------------------------------------
# Helpers for power-of-two spatial padding and scalar RMS noise conditioning.

def pad_to_power_of_two(x):
    orig_H, orig_W = x.shape[-2], x.shape[-1]
    target_H = 1 << (orig_H - 1).bit_length() if orig_H > 0 else 0
    target_W = 1 << (orig_W - 1).bit_length() if orig_W > 0 else 0

    pad_h = target_H - orig_H
    pad_w = target_W - orig_W

    if pad_h > 0 or pad_w > 0:
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode='constant', value=0)

    return x, pad_h, pad_w, orig_H, orig_W


def unpad_from_power_of_two(x, pad_h, pad_w, orig_H, orig_W):
    if pad_h > 0 or pad_w > 0:
        return x[..., :orig_H, :orig_W]
    return x


def reduce_noise_labels_rms(noise_labels):
    """Reduce multi-dimensional c_noise = (1/4) ln(Sigma) to scalar (1/4) ln(RMS[Sigma]).

    Since c_i = (1/4) ln(sigma_i), we have sigma_i^2 = exp(8 c_i), so:
        (1/4) ln(RMS[Sigma]) = (1/8) ln((1/M) sum_i exp(8 c_i))
                             = (logsumexp(8 c) - ln(M)) / 8.
    """
    if noise_labels.ndim <= 1:
        return noise_labels
    orig_dtype = noise_labels.dtype
    c_flat = torch.flatten(noise_labels, start_dim=1)
    if c_flat.dtype in (torch.float16, torch.bfloat16):
        c_flat = c_flat.float()
    num_elements = c_flat.shape[1]
    reduced = (torch.logsumexp(8.0 * c_flat, dim=1) - math.log(num_elements)) / 8.0
    return reduced.to(orig_dtype)

#----------------------------------------------------------------------------
# Fully-connected layer.

@persistence.persistent_class
class Linear(torch.nn.Linear):
    def __init__(self, in_features, out_features, bias=True, init_mode='kaiming_normal', init_weight=1, init_bias=0):
        super().__init__(in_features=in_features, out_features=out_features, bias=bias)
        init_kwargs = dict(mode=init_mode, fan_in=in_features, fan_out=out_features)
        with torch.no_grad():
            self.weight.copy_(weight_init([out_features, in_features], **init_kwargs) * init_weight)
            if self.bias is not None:
                self.bias.copy_(weight_init([out_features], **init_kwargs) * init_bias)

    def forward(self, x):
        w = self.weight.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w, b)

#----------------------------------------------------------------------------
# Convolutional layer with optional up/downsampling.

@persistence.persistent_class
class Conv2d(torch.nn.Module):
    def __init__(
        self,
        in_channels, out_channels, kernel, bias=True, up=False, down=False,
        resample_filter=[1, 1], resample_stride=2, fused_resample=False,
        init_mode='kaiming_normal', init_weight=1, init_bias=0, stride=(1, 1),
    ):
        assert not (up and down)
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.up = up
        self.down = down
        self.fused_resample = fused_resample

        if isinstance(stride, int):
            self.stride = (stride, stride)
        else:
            self.stride = tuple(stride)

        if isinstance(resample_stride, int):
            self.resample_stride = (resample_stride, resample_stride)
        else:
            self.resample_stride = tuple(resample_stride)

        if isinstance(kernel, int):
            kernel = [kernel, kernel]
        else:
            kernel = list(kernel)

        if kernel[0] == 0 and kernel[1] == 0 and (self.stride[0] > 1 or self.stride[1] > 1):
            kernel = [1, 1]

        init_kwargs = dict(mode=init_mode, fan_in=in_channels * kernel[0] * kernel[1], fan_out=out_channels * kernel[0] * kernel[1])
        self.weight = torch.nn.Parameter(weight_init([out_channels, in_channels, kernel[0], kernel[1]], **init_kwargs) * init_weight) if kernel[0] > 0 and kernel[1] > 0 else None
        self.bias = torch.nn.Parameter(weight_init([out_channels], **init_kwargs) * init_bias) if kernel[0] > 0 and kernel[1] > 0 and bias else None
        if up or down:
            if resample_filter is None:
                self.register_buffer('resample_filter', None)
            elif isinstance(resample_filter, (list, tuple)) and len(resample_filter) == 2 and isinstance(resample_filter[0], (list, tuple)):
                f_h = torch.as_tensor(resample_filter[0], dtype=torch.float32)
                f_w = torch.as_tensor(resample_filter[1], dtype=torch.float32)
            else:
                f_h = torch.as_tensor(resample_filter, dtype=torch.float32)
                f_w = f_h
            if resample_filter is not None:
                if self.resample_stride[0] == 1:
                    f_h = torch.ones(1, dtype=torch.float32)
                if self.resample_stride[1] == 1:
                    f_w = torch.ones(1, dtype=torch.float32)
                f = f_h.ger(f_w)
                f = f.unsqueeze(0).unsqueeze(1) / (f_h.sum() * f_w.sum())
                self.register_buffer('resample_filter', f)
        else:
            self.register_buffer('resample_filter', None)

    def forward(self, x):
        w = self.weight.to(x.dtype) if self.weight is not None else None
        b = self.bias.to(x.dtype) if self.bias is not None else None
        f = self.resample_filter.to(x.dtype) if self.resample_filter is not None else None
        w_pad = (max(0, w.shape[-2] - self.stride[0] + 1) // 2, max(0, w.shape[-1] - self.stride[1] + 1) // 2) if w is not None else (0, 0)
        f_pad = ((f.shape[-2] - 1) // 2, (f.shape[-1] - 1) // 2) if f is not None else (0, 0)
        stride_mul = self.resample_stride[0] * self.resample_stride[1]

        out_pad = (0, 0)
        if f is not None:
            out_pad = (
                (2 * f_pad[0] - f.shape[-2]) % self.resample_stride[0],
                (2 * f_pad[1] - f.shape[-1]) % self.resample_stride[1],
            )

        def w_out_pad_fn(pad_val):
            if w is None:
                return (0, 0)
            return (
                (2 * pad_val[0] - w.shape[-2]) % self.stride[0],
                (2 * pad_val[1] - w.shape[-1]) % self.stride[1],
            )

        if self.fused_resample and self.up and w is not None and f is not None:
            pad_t = (max(f_pad[0] - w_pad[0], 0), max(f_pad[1] - w_pad[1], 0))
            x = torch.nn.functional.conv_transpose2d(x, f.mul(stride_mul).tile([self.in_channels, 1, 1, 1]), groups=self.in_channels, stride=self.resample_stride, padding=pad_t, output_padding=out_pad)
            pad_c = (max(w_pad[0] - f_pad[0], 0), max(w_pad[1] - f_pad[1], 0))
            if self.stride[0] > 1 or self.stride[1] > 1:
                x = torch.nn.functional.conv_transpose2d(x, w.transpose(0, 1), padding=pad_c, output_padding=w_out_pad_fn(pad_c), stride=self.stride)
            else:
                x = torch.nn.functional.conv2d(x, w, padding=pad_c, stride=self.stride)
        elif self.fused_resample and self.down and w is not None and f is not None:
            pad_c = (w_pad[0] + f_pad[0], w_pad[1] + f_pad[1])
            x = torch.nn.functional.conv2d(x, w, padding=pad_c, stride=self.stride)
            x = torch.nn.functional.conv2d(x, f.tile([self.out_channels, 1, 1, 1]), groups=self.out_channels, stride=self.resample_stride)
        else:
            if self.up and f is not None:
                x = torch.nn.functional.conv_transpose2d(x, f.mul(stride_mul).tile([self.in_channels, 1, 1, 1]), groups=self.in_channels, stride=self.resample_stride, padding=f_pad, output_padding=out_pad)
            if self.down and f is not None:
                x = torch.nn.functional.conv2d(x, f.tile([self.in_channels, 1, 1, 1]), groups=self.in_channels, stride=self.resample_stride, padding=f_pad)
            if w is not None:
                if self.up and (self.stride[0] > 1 or self.stride[1] > 1):
                    x = torch.nn.functional.conv_transpose2d(x, w.transpose(0, 1), padding=w_pad, output_padding=w_out_pad_fn(w_pad), stride=self.stride)
                else:
                    x = torch.nn.functional.conv2d(x, w, padding=w_pad, stride=self.stride)
        if b is not None:
            x = x.add_(b.reshape(1, -1, 1, 1))
        return x

#----------------------------------------------------------------------------
# Group normalization.

@persistence.persistent_class
class GroupNorm(torch.nn.Module):
    def __init__(self, num_channels, num_groups=32, min_channels_per_group=4, eps=1e-5):
        super().__init__()
        self.num_groups = min(num_groups, num_channels // min_channels_per_group)
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(num_channels))
        self.bias = torch.nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        return torch.nn.functional.group_norm(
            x, num_groups=self.num_groups, weight=self.weight.to(x.dtype), bias=self.bias.to(x.dtype), eps=self.eps
        )

#----------------------------------------------------------------------------
# Attention weight computation, i.e., softmax(Q^T * K).

class AttentionOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, scale=1.0):
        w = ((torch.einsum('ncq,nck->nqk', q.to(torch.float32), (k / np.sqrt(k.shape[1])).to(torch.float32))) * scale).softmax(dim=2).to(q.dtype)
        ctx.save_for_backward(q, k, w)
        ctx.scale = scale
        return w

    @staticmethod
    def backward(ctx, dw):
        q, k, w = ctx.saved_tensors
        scale = ctx.scale
        db = torch._softmax_backward_data(grad_output=dw.to(torch.float32), output=w.to(torch.float32), dim=2, input_dtype=torch.float32)
        dq = (torch.einsum('nck,nqk->ncq', k.to(torch.float32), db).to(q.dtype) * scale) / np.sqrt(k.shape[1])
        dk = (torch.einsum('ncq,nqk->nck', q.to(torch.float32), db).to(k.dtype) * scale) / np.sqrt(k.shape[1])
        return dq, dk, None

#----------------------------------------------------------------------------
# Unified U-Net block with optional up/downsampling and self-attention.

@persistence.persistent_class
class UNetBlock(torch.nn.Module):
    def __init__(
        self,
        in_channels, out_channels, emb_channels, up=False, down=False, attention=False,
        num_heads=None, channels_per_head=64, dropout=0, skip_scale=1, eps=1e-5,
        resample_filter=[1, 1], resample_stride=2, resample_proj=False, adaptive_scale=True,
        kernel=3,
        init=dict(), init_zero=dict(init_weight=0), init_attn=None, stride=(1, 1),
        emb_stride=(1, 1),
        attention_scale=1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.emb_channels = emb_channels
        self.num_heads = 0 if not attention else num_heads if num_heads is not None else out_channels // channels_per_head
        self.dropout = dropout
        self.skip_scale = skip_scale
        self.adaptive_scale = adaptive_scale
        self.attention_scale = float(attention_scale)

        if isinstance(stride, int):
            stride = (stride, stride)
        else:
            stride = tuple(stride)

        if not (up or down):
            stride = (1, 1)

        self.norm0 = GroupNorm(num_channels=in_channels, eps=eps)
        self.conv0 = Conv2d(in_channels=in_channels, out_channels=out_channels, kernel=kernel, up=up, down=down, resample_filter=resample_filter, resample_stride=resample_stride, stride=stride, **init)
        self.affine = Linear(in_features=emb_channels, out_features=out_channels * (2 if adaptive_scale else 1), **init)
        self.norm1 = GroupNorm(num_channels=out_channels, eps=eps)
        self.conv1 = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=kernel, **init_zero)

        self.skip = None
        has_stride = stride[0] > 1 or stride[1] > 1
        if out_channels != in_channels or up or down or has_stride:
            skip_kernel = 1 if resample_proj or out_channels != in_channels or has_stride else 0
            self.skip = Conv2d(in_channels=in_channels, out_channels=out_channels, kernel=skip_kernel, up=up, down=down, resample_filter=resample_filter, resample_stride=resample_stride, stride=stride, **init)

        if self.num_heads:
            self.norm2 = GroupNorm(num_channels=out_channels, eps=eps)
            self.qkv = Conv2d(in_channels=out_channels, out_channels=out_channels * 3, kernel=1, **(init_attn if init_attn is not None else init))
            self.proj = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=1, **init_zero)

    def forward(self, x, emb):
        orig = x
        x = self.conv0(silu(self.norm0(x)))

        params = self.affine(emb).unsqueeze(2).unsqueeze(3).to(x.dtype)
        if self.adaptive_scale:
            scale, shift = params.chunk(chunks=2, dim=1)
            x = silu(torch.addcmul(shift, self.norm1(x), scale + 1))
        else:
            x = silu(self.norm1(x.add_(params)))

        x = self.conv1(torch.nn.functional.dropout(x, p=self.dropout, training=self.training))
        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale

        if self.num_heads:
            q, k, v = self.qkv(self.norm2(x)).reshape(x.shape[0] * self.num_heads, x.shape[1] // self.num_heads, 3, -1).unbind(2)
            w = AttentionOp.apply(q, k, self.attention_scale)
            a = torch.einsum('nqk,nck->ncq', w, v)
            x = self.proj(a.reshape(*x.shape)).add_(x)
            x = x * self.skip_scale
        return x

#----------------------------------------------------------------------------
# Timestep embeddings.

@persistence.persistent_class
class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels // 2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


@persistence.persistent_class
class FourierEmbedding(torch.nn.Module):
    def __init__(self, num_channels, scale=16):
        super().__init__()
        self.register_buffer('freqs', torch.randn(num_channels // 2) * scale)

    def forward(self, x):
        x = x.ger((2 * np.pi * self.freqs).to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x

#----------------------------------------------------------------------------
# Multi-scale Cross-Attention & Condition Encoder for FDD Downlink CSI Prediction (Section 7.2).

@persistence.persistent_class
class CrossAttentionBlock(torch.nn.Module):
    def __init__(
        self,
        channels, cond_channels=None, num_heads=4, eps=1e-6, attention_scale=1.0,
        init=dict(), init_zero=dict(init_weight=0), init_attn=None,
    ):
        super().__init__()
        if cond_channels is None:
            cond_channels = channels
        self.channels = channels
        self.cond_channels = cond_channels
        self.num_heads = num_heads if (num_heads is not None and channels % num_heads == 0) else 1
        self.attention_scale = float(attention_scale)

        self.norm_q = GroupNorm(num_channels=channels, eps=eps)
        self.norm_kv = GroupNorm(num_channels=cond_channels, eps=eps)
        attn_init_kwargs = init_attn if init_attn is not None else init
        self.q_proj = Conv2d(in_channels=channels, out_channels=channels, kernel=1, **attn_init_kwargs)
        self.kv_proj = Conv2d(in_channels=cond_channels, out_channels=channels * 2, kernel=1, **attn_init_kwargs)
        self.out_proj = Conv2d(in_channels=channels, out_channels=channels, kernel=1, **init_zero)

    def forward(self, x, cond):
        if cond.shape[2:] != x.shape[2:]:
            cond = torch.nn.functional.interpolate(cond, size=x.shape[2:], mode='nearest')
        b, c, h, w = x.shape
        q = self.q_proj(self.norm_q(x)).reshape(b * self.num_heads, c // self.num_heads, h * w)
        k, v = self.kv_proj(self.norm_kv(cond)).reshape(b * self.num_heads, c // self.num_heads, 2, -1).unbind(2)
        attn_w = AttentionOp.apply(q, k, self.attention_scale)
        a = torch.einsum('nqk,nck->ncq', attn_w, v).reshape(b, c, h, w)
        return x + self.out_proj(a)


@persistence.persistent_class
class DownlinkCondStage(torch.nn.Module):
    def __init__(
        self,
        in_channels, out_channels, down=False, resample_filter=[1, 1], resample_stride=(2, 2),
        eps=1e-6, init=dict(),
    ):
        super().__init__()
        self.conv0 = Conv2d(
            in_channels=in_channels, out_channels=out_channels, kernel=3,
            down=down, resample_filter=resample_filter, resample_stride=resample_stride, **init
        )
        self.norm0 = GroupNorm(num_channels=out_channels, eps=eps)
        self.conv1 = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=3, **init)
        self.norm1 = GroupNorm(num_channels=out_channels, eps=eps)

    def forward(self, c):
        c = silu(self.norm0(self.conv0(c)))
        c = silu(self.norm1(self.conv1(c)))
        return c

#----------------------------------------------------------------------------
# RF_SongUNet: CNN-based U-Net denoiser adapted from Song et al. [22] for wireless CSI.

@persistence.persistent_class
class RF_SongUNet(torch.nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        img_resolution,                     # Spatial resolution [F, C] or [A, C_sub] at input/output.
        in_channels,                        # Number of channels at input.
        out_channels,                       # Number of channels at output.
        label_dim           = 0,            # Conditioning channels (0 = unconditional).
        label_resolution    = None,         # Conditioning spatial resolution.
        label_type          = 'downlink',   # 'no_label' (denoising) or 'downlink' (FDD prediction).
        augment_dim         = 0,            # Augmentation label dimensionality, 0 = disabled.

        model_channels      = 128,          # Base channel multiplier.
        channel_mult        = [1, 2, 2, 2], # Per-resolution channel multipliers.
        channel_mult_emb    = 4,            # Multiplier for noise embedding dimensionality.
        num_blocks          = 4,            # Number of residual blocks per resolution.
        attn_resolutions    = [16],         # List of resolutions with self-attention.
        dropout             = 0.10,         # Dropout probability of intermediate activations.
        label_dropout       = 0,            # Conditioning dropout probability.

        embedding_type      = 'positional', # Timestep embedding type: 'positional' or 'fourier'.
        channel_mult_noise  = 1,            # Timestep embedding size multiplier.
        encoder_type        = 'standard',   # Encoder architecture: 'standard', 'skip', or 'residual'.
        decoder_type        = 'standard',   # Decoder architecture: 'standard' or 'skip'.
        resample_filter     = [1, 1],       # Resampling filter.
        dynamic_noise       = False,        # Must be False (scalar RMS noise conditioning per Section 4).
        attention_scale     = 1.0,          # Attention temperature scaling factor.
        cross_attn_heads    = 4,            # Number of heads for multi-scale uplink-to-downlink cross-attention.
    ):
        assert embedding_type in ['fourier', 'positional']
        assert encoder_type in ['standard', 'skip', 'residual']
        assert decoder_type in ['standard', 'skip']
        assert label_type in ['downlink', 'no_label'], f"Unsupported label_type for A2SM: {label_type}"
        assert not dynamic_noise, "Spatial dynamic_noise (UNetBlock_AS) is not used in A2SM; use scalar RMS conditioning (dynamic_noise=False)."

        super().__init__()
        self.label_dropout = label_dropout
        self.label_type = label_type
        self.out_channels = out_channels

        if self.label_type == 'downlink':
            if in_channels > out_channels:
                self.cond_in_channels = in_channels - out_channels
                eff_in_channels = in_channels
            else:
                self.cond_in_channels = label_dim if (label_dim is not None and label_dim > 0) else out_channels
                eff_in_channels = in_channels + self.cond_in_channels
        else:
            self.cond_in_channels = 0
            eff_in_channels = in_channels
        self.in_channels = eff_in_channels

        emb_channels = model_channels * channel_mult_emb
        noise_channels = model_channels * channel_mult_noise
        self.dynamic_noise = False
        init = dict(init_mode='xavier_uniform')
        init_zero = dict(init_mode='xavier_uniform', init_weight=1e-5)
        init_attn = dict(init_mode='xavier_uniform', init_weight=np.sqrt(0.2))
        adaptive_scale = (self.label_type == 'downlink')
        block_kwargs = dict(
            emb_channels=emb_channels, num_heads=1, dropout=dropout, skip_scale=np.sqrt(0.5), eps=1e-6,
            resample_filter=resample_filter, resample_proj=True, adaptive_scale=adaptive_scale,
            init=init, init_zero=init_zero, init_attn=init_attn, attention_scale=attention_scale,
        )
        cross_attn_kwargs = dict(
            num_heads=cross_attn_heads, eps=1e-6, attention_scale=attention_scale,
            init=init, init_zero=init_zero, init_attn=init_attn,
        )

        # Noise conditioning mapping.
        self.map_noise = PositionalEmbedding(num_channels=noise_channels, endpoint=True) if embedding_type == 'positional' else FourierEmbedding(num_channels=noise_channels)
        self.map_label = None
        self.map_augment = Linear(in_features=augment_dim, out_features=noise_channels, bias=False, **init) if augment_dim else None
        self.map_layer0 = Linear(in_features=noise_channels, out_features=emb_channels, **init)
        self.map_layer1 = Linear(in_features=emb_channels, out_features=emb_channels, **init)

        # Encoder.
        self.enc = torch.nn.ModuleDict()
        cout = eff_in_channels
        caux = eff_in_channels

        img_H = img_resolution[0] if isinstance(img_resolution, (list, tuple)) else img_resolution
        img_W = img_resolution[1] if isinstance(img_resolution, (list, tuple)) else img_resolution
        padded_H = 1 << (img_H - 1).bit_length() if img_H > 0 else 1
        padded_W = 1 << (img_W - 1).bit_length() if img_W > 0 else 1
        cur_H = padded_H
        cur_W = padded_W

        level_resolutions = []
        down_strides = {}

        if self.label_type == 'downlink':
            self.cond_enc = torch.nn.ModuleDict()
            self.enc_cross_attn = torch.nn.ModuleDict()
            self.dec_cross_attn = torch.nn.ModuleDict()
            cond_cin = self.cond_in_channels
        else:
            self.cond_enc = None
            self.enc_cross_attn = None
            self.mid_cross_attn = None
            self.dec_cross_attn = None

        for level, mult in enumerate(channel_mult):
            if level > 0:
                stride_H = 2 if cur_H > 1 else 1
                stride_W = 2 if cur_W > 1 else 1
                down_strides[level] = (stride_H, stride_W)
                cur_H = max(1, cur_H // stride_H)
                cur_W = max(1, cur_W // stride_W)
            level_resolutions.append((cur_H, cur_W))

            H_res, W_res = cur_H, cur_W
            emb_stride = (max(1, padded_H // max(H_res, 1)), max(1, padded_W // max(W_res, 1)))
            if level == 0:
                cin = cout
                cout = model_channels
                self.enc[f'{H_res}x{W_res}_conv'] = Conv2d(in_channels=cin, out_channels=cout, kernel=3, **init)
            else:
                d_stride = down_strides[level]
                self.enc[f'{H_res}x{W_res}_down'] = UNetBlock(in_channels=cout, out_channels=cout, down=True, emb_stride=emb_stride, resample_stride=d_stride, **block_kwargs)
                if encoder_type == 'skip':
                    self.enc[f'{H_res}x{W_res}_aux_down'] = Conv2d(in_channels=caux, out_channels=caux, kernel=0, down=True, resample_filter=resample_filter, resample_stride=d_stride)
                    self.enc[f'{H_res}x{W_res}_aux_skip'] = Conv2d(in_channels=caux, out_channels=cout, kernel=1, **init)
                if encoder_type == 'residual':
                    self.enc[f'{H_res}x{W_res}_aux_residual'] = Conv2d(in_channels=caux, out_channels=cout, kernel=3, down=True, resample_filter=resample_filter, resample_stride=d_stride, fused_resample=True, **init)
                    caux = cout
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                attn = (W_res in attn_resolutions)
                self.enc[f'{H_res}x{W_res}_block{idx}'] = UNetBlock(in_channels=cin, out_channels=cout, attention=attn, emb_stride=emb_stride, **block_kwargs)

            if self.label_type == 'downlink':
                cond_cout = model_channels * mult
                self.cond_enc[f'{H_res}x{W_res}'] = DownlinkCondStage(
                    in_channels=cond_cin,
                    out_channels=cond_cout,
                    down=(level > 0),
                    resample_filter=resample_filter,
                    resample_stride=down_strides[level] if level > 0 else (1, 1),
                    eps=1e-6,
                    init=init,
                )
                cond_cin = cond_cout
                self.enc_cross_attn[f'{H_res}x{W_res}_block{num_blocks - 1}'] = CrossAttentionBlock(
                    channels=cout, cond_channels=cond_cout, **cross_attn_kwargs
                )

        skips = [block.out_channels for name, block in self.enc.items() if 'aux' not in name]

        # Decoder.
        self.dec = torch.nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            H_res, W_res = level_resolutions[level]
            emb_stride = (max(1, padded_H // max(H_res, 1)), max(1, padded_W // max(W_res, 1)))
            if level == len(channel_mult) - 1:
                self.dec[f'{H_res}x{W_res}_in0'] = UNetBlock(in_channels=cout, out_channels=cout, attention=True, emb_stride=emb_stride, **block_kwargs)
                if self.label_type == 'downlink':
                    self.mid_cross_attn = CrossAttentionBlock(
                        channels=cout, cond_channels=model_channels * mult, **cross_attn_kwargs
                    )
                self.dec[f'{H_res}x{W_res}_in1'] = UNetBlock(in_channels=cout, out_channels=cout, emb_stride=emb_stride, **block_kwargs)
            else:
                u_stride = down_strides[level + 1]
                self.dec[f'{H_res}x{W_res}_up'] = UNetBlock(in_channels=cout, out_channels=cout, up=True, emb_stride=emb_stride, resample_stride=u_stride, **block_kwargs)
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                attn = (idx == num_blocks and W_res in attn_resolutions)
                self.dec[f'{H_res}x{W_res}_block{idx}'] = UNetBlock(in_channels=cin, out_channels=cout, attention=attn, emb_stride=emb_stride, **block_kwargs)
            if self.label_type == 'downlink':
                self.dec_cross_attn[f'{H_res}x{W_res}_block{num_blocks}'] = CrossAttentionBlock(
                    channels=cout, cond_channels=model_channels * mult, **cross_attn_kwargs
                )
            if decoder_type == 'skip' or level == 0:
                if decoder_type == 'skip' and level < len(channel_mult) - 1:
                    u_stride = down_strides[level + 1]
                    self.dec[f'{H_res}x{W_res}_aux_up'] = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=0, up=True, resample_filter=resample_filter, resample_stride=u_stride)
                self.dec[f'{H_res}x{W_res}_aux_norm'] = GroupNorm(num_channels=cout, eps=1e-6)
                self.dec[f'{H_res}x{W_res}_aux_conv'] = Conv2d(in_channels=cout, out_channels=out_channels, kernel=3, **init_zero)

    def forward(self, x, noise_labels, class_labels=None, augment_labels=None, z=None):
        x, pad_h, pad_w, orig_H, orig_W = pad_to_power_of_two(x)
        if self.label_type == 'downlink':
            if class_labels is not None and isinstance(class_labels, torch.Tensor) and class_labels.numel() > 0:
                class_labels, c_pad_h, c_pad_w, _, _ = pad_to_power_of_two(class_labels)
                if pad_h != c_pad_h or pad_w != c_pad_w:
                    print("WARNING, Input class and x have different shape")
            else:
                class_labels = torch.zeros([x.shape[0], self.cond_in_channels, x.shape[2], x.shape[3]], device=x.device, dtype=x.dtype)

        # Scalar RMS noise conditioning: c_noise(Sigma) = (1/4) ln(RMS[Sigma]) (Section 4).
        if noise_labels.ndim > 1:
            noise_labels = reduce_noise_labels_rms(noise_labels)

        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)  # swap sin/cos
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
        emb = silu(self.map_layer0(emb))
        emb = silu(self.map_layer1(emb))

        # Uplink CSI condition encoding & channel concatenation for FDD downlink prediction (Section 7.2).
        cond_feats = None
        if self.label_type == 'downlink':
            cond_y_ul = class_labels.to(x.dtype)
            if self.training and self.label_dropout:
                dropout_mask = (torch.rand([x.shape[0], 1, 1, 1], device=x.device) >= self.label_dropout).to(cond_y_ul.dtype)
                cond_y_ul = cond_y_ul * dropout_mask
            cond_feats = {}
            c_cur = cond_y_ul
            for res_key, cond_stage in self.cond_enc.items():
                c_cur = cond_stage(c_cur)
                cond_feats[res_key] = c_cur
            x = torch.cat([x, cond_y_ul], dim=1)

        # Encoder.
        skips = []
        aux = x
        for name, block in self.enc.items():
            if 'aux_down' in name:
                aux = block(aux)
            elif 'aux_skip' in name:
                x = skips[-1] = x + block(aux)
            elif 'aux_residual' in name:
                x = skips[-1] = aux = (x + block(aux)) / np.sqrt(2)
            else:
                x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
                if self.enc_cross_attn is not None and name in self.enc_cross_attn:
                    res_key = name.split('_')[0]
                    x = self.enc_cross_attn[name](x, cond_feats[res_key])
                skips.append(x)

        # Decoder.
        aux = None
        tmp = None
        for name, block in self.dec.items():
            if 'aux_up' in name:
                aux = block(aux)
            elif 'aux_norm' in name:
                tmp = block(x)
            elif 'aux_conv' in name:
                tmp = block(silu(tmp))
                aux = tmp if aux is None else tmp + aux
            else:
                if x.shape[1] != block.in_channels:
                    x = torch.cat([x, skips.pop()], dim=1)

                x = block(x, emb)
                if self.mid_cross_attn is not None and name.endswith('_in0'):
                    res_key = name.split('_')[0]
                    x = self.mid_cross_attn(x, cond_feats[res_key])
                elif self.dec_cross_attn is not None and name in self.dec_cross_attn:
                    res_key = name.split('_')[0]
                    x = self.dec_cross_attn[name](x, cond_feats[res_key])

        return unpad_from_power_of_two(aux, pad_h, pad_w, orig_H, orig_W)

#----------------------------------------------------------------------------
# Element-wise EDM Preconditioning (Equations 3-4 & Section 4).

@persistence.persistent_class
class EDMPrecond(torch.nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        img_resolution,                     # Spatial resolution [F, C] or [A, C_sub].
        img_channels,                       # Number of channels (e.g., 2*A=16 or 2).
        label_dim       = 0,                # Conditioning channels, 0 = unconditional.
        use_fp16        = False,            # Execute underlying network F_theta in bfloat16?
        sigma_min       = 0,                # Minimum supported noise level.
        sigma_max       = float('inf'),     # Maximum supported noise level.
        sigma_data      = 0.5,              # Expected standard deviation sigma_data of training data.
        model_type      = 'RF_SongUNet',    # Class name of underlying denoiser network F_theta.
        **model_kwargs,                     # Keyword arguments for underlying network F_theta.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data

        model_in_channels = model_kwargs.pop('in_channels', None)
        model_out_channels = model_kwargs.pop('out_channels', None)
        if model_in_channels is None:
            if model_type == 'RF_SongUNet' and model_kwargs.get('label_type', 'downlink') == 'downlink':
                cond_ch = label_dim if (label_dim is not None and label_dim > 0) else img_channels
                model_in_channels = img_channels + cond_ch
            else:
                model_in_channels = img_channels
        if model_out_channels is None:
            model_out_channels = img_channels

        self.model = globals()[model_type](
            img_resolution=img_resolution,
            in_channels=model_in_channels,
            out_channels=model_out_channels,
            label_dim=label_dim,
            **model_kwargs,
        )

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, class_labels=None, force_fp32=False, **model_kwargs):
        x = x.to(torch.float32)
        sigma_t = sigma.to(torch.float32)

        while sigma_t.ndim < x.ndim:
            sigma_t = sigma_t.unsqueeze(-1)

        if getattr(self.model, 'label_type', None) == 'downlink':
            if class_labels is None or (isinstance(class_labels, torch.Tensor) and class_labels.numel() == 0):
                cond_ch = getattr(self.model, 'cond_in_channels', self.img_channels)
                class_labels = torch.zeros([x.shape[0], cond_ch, x.shape[2], x.shape[3]], device=x.device, dtype=torch.float32)
            else:
                class_labels = class_labels.to(torch.float32)
        else:
            if class_labels is not None and isinstance(class_labels, torch.Tensor) and class_labels.ndim == 1 and self.label_dim == 1:
                class_labels = class_labels.unsqueeze(-1)
            class_labels = (
                None if self.label_dim == 0
                else torch.zeros([1, self.label_dim], device=x.device)
                if (class_labels is None or (isinstance(class_labels, torch.Tensor) and class_labels.shape[-1] != self.label_dim))
                else class_labels.to(torch.float32)
            )
        dtype = torch.bfloat16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        # Element-wise EDM preconditioning coefficients (Equations 3-4).
        c_skip = self.sigma_data ** 2 / (sigma_t ** 2 + self.sigma_data ** 2)
        c_out = sigma_t * self.sigma_data / (sigma_t ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma_t ** 2).sqrt()

        safe_sigma = torch.where(sigma_t == 0.0, torch.tensor(1e-8, dtype=sigma_t.dtype, device=sigma_t.device), sigma_t)
        c_noise = safe_sigma.log() / 4

        F_x = self.model((c_in * x).to(dtype), c_noise, class_labels=class_labels, **model_kwargs)
        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

#----------------------------------------------------------------------------
# EDMPrecond paired with Piecewise-Interpolated EDM Schedule (Section 6.2.1 Interp-Schedule).

@persistence.persistent_class
class EDMPrecond_with_scheduler(EDMPrecond):
    @property
    def scheduler_mode(self):
        return getattr(self, '_scheduler_mode', self.__dict__.get('scheduler_mode', 'no_nn_scheduler'))

    @scheduler_mode.setter
    def scheduler_mode(self, value):
        self._scheduler_mode = value

    def __getstate__(self):
        state = super().__getstate__()
        state['scheduler_mode'] = getattr(self, 'scheduler_mode', 'no_nn_scheduler')
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        if 'scheduler_mode' not in self.__dict__:
            self.scheduler_mode = 'no_nn_scheduler'

    def __init__(
        self,
        img_resolution,                     # Spatial resolution [F, C] or [A, C_sub].
        img_channels,                       # Number of channels.
        label_dim       = 0,                # Conditioning channels, 0 = unconditional.
        use_fp16        = False,            # Execute underlying network F_theta in bfloat16?
        sigma_min       = 0.002,            # Minimum noise level sigma_min.
        sigma_max       = 80,               # Maximum noise level sigma_max.
        sigma_data      = 0.5,              # Expected standard deviation sigma_data of training data.
        model_type      = 'RF_SongUNet',    # Class name of underlying network F_theta.
        m=50,
        k=15,
        data_shape=None,
        rho=7,
        mlp_hidden_dim=None,
        latent_encoder=None,
        scheduler_mode='no_nn_scheduler',
        **model_kwargs,
    ):
        self.scheduler_mode = 'no_nn_scheduler'
        if 'label_type' in model_kwargs and model_kwargs['label_type'] != 'downlink':
            label_dim = 0
            model_kwargs['label_type'] = 'no_label'

        super().__init__(
            img_resolution=img_resolution,
            img_channels=img_channels,
            label_dim=label_dim,
            use_fp16=use_fp16,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            sigma_data=sigma_data,
            model_type=model_type,
            **model_kwargs,
        )

        if data_shape is None or data_shape[0] != img_channels:
            if isinstance(img_resolution, (list, tuple)):
                data_shape = [img_channels] + list(img_resolution)
            elif isinstance(img_resolution, int):
                data_shape = [img_channels, img_resolution, img_resolution]
            else:
                data_shape = [img_channels, 14, 52]

        self.noise_scheduler = PolynomialNoiseScheduler(
            out_dim=data_shape,
            sigma_max=sigma_max,
            sigma_min=sigma_min,
            rho=rho,
            scheduler_mode='no_nn_scheduler',
        )

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, class_labels=None, force_fp32=False, z=None, **model_kwargs):
        return super().forward(x, sigma, class_labels=class_labels, force_fp32=force_fp32, **model_kwargs)

    def get_noise_scheduling(self, sigma, sigma_t_n, z=None, abd=None, force_fp32=False):
        interp_sigma, _ = self.noise_scheduler(None, sigma, sigma_t_n)
        return {
            "poly_sigma": interp_sigma,
            "latent_z": None,
            "abd": None,
            "sigma_ref": sigma,
            "current_sigma": sigma_t_n,
        }

#----------------------------------------------------------------------------
