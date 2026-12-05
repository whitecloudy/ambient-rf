# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""RENEW Argos wireless CSI dataset and preprocessing/augmentation pipelines for A2SM.

Implements Section 5, Section 7.2, and Appendix D/E.3 of the A2SM paper:
- Loading preprocessed RENEW Argos .npz windows containing high-SNR reference CSI (y)
  and empirical LTS-estimated per-frame, per-antenna noise SD (Sigma_hat_orig, Eq. 24).
- Real-valued I/Q stacking (R^{2xAxFxC}) and fixed training-set normalization (sigma_data = 0.5).
- Offline anisotropic observation noise synthesis via Equation (25) with fixed per-sample seeds.
- Optional scaled-chi Sigma_nu estimation error simulation (Appendix E.3, C = 52 subcarriers).
- Optional scalar RMS reduction sigma_bar_nu = RMS[Sigma_nu] for the Iso ASM baseline.
- Random phase shifting (e^{j theta}) and antenna permutation augmentation (Appendix D).
"""

import fnmatch
import hashlib
import os
import re
import warnings

import ambient_utils
import numpy as np
import torch
from tqdm import tqdm


DEFAULT_SIGMA_ERROR_SEED = 778913


def find_npz_files(dir_path: str, recursive=True, followlinks=True):
    file_paths = []
    if recursive:
        for root, _dirs, files in os.walk(dir_path, followlinks=followlinks):
            for fname in files:
                if fname.endswith('.npz'):
                    file_paths.append(os.path.join(root, fname))
    else:
        for fname in os.listdir(dir_path):
            if fname.endswith('.npz'):
                file_paths.append(os.path.join(dir_path, fname))
    return file_paths


def sigma_mean(sigma):
    """Compute scalar RMS noise SD: RMS[Sigma] = sqrt(mean(Sigma^2))."""
    return np.sqrt(np.mean(np.power(sigma, 2)))


def _canonical_item_key(item_fname, root_path=None):
    if item_fname is None:
        return None
    fname_str = str(item_fname)
    if root_path is not None:
        if isinstance(root_path, (list, tuple)):
            roots = [str(p) for p in root_path if p]
            root = os.path.commonpath(roots) if roots else None
        else:
            root = str(root_path)
        if root:
            try:
                rel = os.path.relpath(fname_str, start=root)
                return rel.replace(os.sep, '/')
            except ValueError:
                pass
    return os.path.basename(fname_str)


def _deterministic_sigma_error_seed(base_seed: int, item_key: str, t_idx: int = -1) -> int:
    payload = f"{int(base_seed)}:{item_key}:{int(t_idx)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


class renewRfProcessedDataset(ambient_utils.dataset_utils.Dataset):
    """RENEW Argos CSI dataset supporting unconditional denoising and FDD downlink prediction."""

    def __init__(
        self,
        path,                             # Path to .npz directory (or list of directories).
        resolution=None,                  # Optional resolution metadata (kept for config compatibility).
        must_contain=None,                # Require filenames to match substring/glob/regex.
        must_not_contain=None,            # Exclude filenames matching substring/glob/regex.
        sigma: float = 0.1,               # Legacy config argument (unused; kept for compatibility).
        additive_noise_sigma: float = 0.0, # Scaling factor sigma_additive in Equation (25).
        multiply_noise_sigma: float = 1.0, # Legacy config argument (unused; kept for compatibility).
        view_as_complex=False,
        complex_merge_axis=0,
        transpose=None,
        noise_mean_flag=True,             # If True, collapse Sigma_nu to RMS[Sigma_nu] (Iso ASM).
        noise_mean_alter_way=True,        # Legacy flag (kept for config compatibility; always uses Eq. 25 & RMS).
        corruption_probability_per_image=0.0,
        corruption_probability_per_pixel=1.0,
        image_corruption_seed=112154,
        image_noise_seed=445481,
        dataset_keep_percentage=1.0,
        normalize_value=1.0,
        use_labels=False,                 # If True, FDD mode splitting 52 subcarriers into 26 target / 26 cond.
        flip_keep_dataset=False,
        only_additive_noise=True,         # When corruption inactive: True zeroes Sigma_nu (Oracle), False keeps Sigma_orig (test).
        snr_range=None,                   # Legacy config argument (unused; kept for compatibility).
        expand_all_frames=False,          # Expand all F frames per file deterministically (FDD evaluation).
        sigma_est_samples=None,           # Number of complex subcarriers C for scaled-chi error (Appendix E.3).
        sigma_error_seed=DEFAULT_SIGMA_ERROR_SEED,
        **super_kwargs,
    ):
        self.minimum_sigma = sigma
        assert additive_noise_sigma >= 0.0, "additive_noise_sigma must be non-negative"
        self.additive_noise_sigma = additive_noise_sigma
        self.multiply_noise_sigma = multiply_noise_sigma
        self._noise_mean_flag = noise_mean_flag
        self._noise_mean_alter_way = True
        self._path = path
        self._normalize_value = normalize_value
        self._view_as_complex = view_as_complex
        self._complex_merge_axis = complex_merge_axis
        self._label_spliting_flag = use_labels
        self._transpose = tuple(transpose) if transpose is not None else None
        self._all_fnames = []
        self._image_corruption_seed = image_corruption_seed
        self._image_noise_seed = image_noise_seed
        self.corruption_probability_per_image = corruption_probability_per_image
        self.corruption_probability_per_pixel = corruption_probability_per_pixel
        self.only_additive_noise = only_additive_noise
        self.sigma_est_samples = int(sigma_est_samples) if sigma_est_samples is not None else None
        self.sigma_error_seed = int(sigma_error_seed)

        self._fname = []
        self._axis_name = ['frame', 'antenna', 'channel']

        if isinstance(self._path, list):
            for p in self._path:
                self._fname += find_npz_files(p)
        elif os.path.isdir(self._path):
            self._fname = find_npz_files(self._path)
        else:
            raise IOError('Path must point to a directory or list of file paths')

        print("Dataset Length before", len(self._fname))
        if must_contain is not None:
            if must_contain.startswith('regex:'):
                pattern = re.compile(must_contain.replace('regex:', ''))
                self._fname = {fname for fname in self._fname if pattern.search(fname)}
            elif any(c in must_contain for c in '*?['):
                self._fname = {fname for fname in self._fname if fnmatch.fnmatch(fname, must_contain)}
            else:
                self._fname = {fname for fname in self._fname if must_contain in fname}

        if must_not_contain is not None:
            if must_not_contain.startswith('regex:'):
                pattern = re.compile(must_not_contain.replace('regex:', ''))
                self._fname = {fname for fname in self._fname if not pattern.search(fname)}
            elif any(c in must_not_contain for c in '*?['):
                self._fname = {fname for fname in self._fname if not fnmatch.fnmatch(fname, must_not_contain)}
            else:
                self._fname = {fname for fname in self._fname if must_not_contain not in fname}
        print("Dataset Length after", len(self._fname))
        self._fname = list(self._fname)

        if dataset_keep_percentage < 1.0:
            num_to_keep = int(len(self._fname) * dataset_keep_percentage)
            rng = np.random.RandomState(self._image_corruption_seed)
            rng.shuffle(self._fname)
            tmp_fname = self._fname
            self._fname = tmp_fname[:num_to_keep]
            self._removed_fname = tmp_fname[num_to_keep:]
            print(f"Dataset reduced to {len(self._fname)} samples using keep percentage {dataset_keep_percentage}")
        else:
            self._removed_fname = []
            print(f"Dataset not reduced using keep percentage {dataset_keep_percentage}")

        self._fname = sorted(self._fname)
        self._removed_fname = sorted(self._removed_fname)

        if flip_keep_dataset:
            tmp_fname = self._fname.copy()
            self._fname = self._removed_fname
            self._removed_fname = tmp_fname

        name = os.path.splitext(os.path.basename(self._path))[0]
        single_csi_shape = self.__load_single_file(self._fname[0])[0].shape
        self._num_frames_per_file = int(single_csi_shape[0])
        self._expand_all_frames = bool(expand_all_frames and self._label_spliting_flag)

        if self._label_spliting_flag:
            tmp_shape = np.array(single_csi_shape)
            tmp_shape[0] = 1
            tmp_shape[-1] = tmp_shape[-1] // 2
            single_csi_shape = tuple(tmp_shape.tolist())
            if self._transpose == (1, 0):
                self._transpose = (0, 1)

        if self._transpose is not None:
            actual_csi_shape = [single_csi_shape[ax] for ax in self._transpose] + [single_csi_shape[2]]
            self._axis_name = [self._axis_name[ax] for ax in self._transpose] + [self._axis_name[2]]
        else:
            actual_csi_shape = list(single_csi_shape)

        if not self._view_as_complex:
            if self._complex_merge_axis is not None:
                actual_csi_shape[self._complex_merge_axis] *= 2
                self._axis_name[self._complex_merge_axis] = 'complex/' + self._axis_name[self._complex_merge_axis]
            else:
                actual_csi_shape.append(2)
                self._axis_name.append('complex')
        elif self._complex_merge_axis is not None:
            warnings.warn("complex_merge_axis is only applicable when view_as_complex is False")

        self.image_actual_shape = actual_csi_shape
        total_items = len(self._fname) * self._num_frames_per_file if self._expand_all_frames else len(self._fname)
        raw_shape = [total_items] + actual_csi_shape

        self._resolution = raw_shape[-2:]
        super().__init__(name=name, raw_shape=raw_shape, use_labels=use_labels, **super_kwargs)
        if self._label_spliting_flag:
            self._label_shape = actual_csi_shape
        else:
            self._label_shape = [0]

        self.transpose_collate_fn = TransposeCollateFn(self._transpose)
        self.complex_view_collate_fn = ComplexViewCollateFn(self._view_as_complex, self._complex_merge_axis)
        self.corruption_collate_fn = AlternativeCorruptionCollateFn(
            additive_noise_sigma=self.additive_noise_sigma,
            corruption_probability_per_image=self.corruption_probability_per_image,
            only_additive_noise=self.only_additive_noise,
            image_corruption_seed=self._image_corruption_seed,
            image_noise_seed=self._image_noise_seed,
        )
        self.sigma_estimation_error_collate_fn = SigmaEstimationErrorCollateFn(
            sigma_est_samples=self.sigma_est_samples,
            sigma_error_seed=self.sigma_error_seed,
            view_as_complex=self._view_as_complex,
            complex_merge_axis=self._complex_merge_axis,
            root_path=self._path,
        )
        self.noise_mean_collate_fn = NoiseMeanCollateFn(self._noise_mean_flag)

    def __load_single_file(self, f_path):
        """Load reference CSI (y) and LTS-estimated noise SD (Sigma_hat_orig) from .npz."""
        npz_data = np.load(f_path)
        y_csi = np.array(npz_data['csi'])
        sigma_orig = np.array(npz_data['noise'])
        return y_csi, sigma_orig

    def __len__(self):
        if self._expand_all_frames:
            return len(self._fname) * self._num_frames_per_file
        return len(self._fname)

    def _load_and_normalize(self, item_fname):
        y_csi, sigma_orig = self.__load_single_file(item_fname)
        # y_csi: (F, A, C) complex; sigma_orig: (F, A) float
        y_csi /= self._normalize_value
        sigma_orig /= self._normalize_value
        sigma_orig = np.expand_dims(sigma_orig, -1)  # (F, A, 1)
        return y_csi, sigma_orig

    def _apply_transpose(self, y_csi, sigma_orig):
        if self._transpose is not None:
            assert sigma_orig.ndim == len(self._transpose) + 1, (
                f"sigma_orig ndim and transpose length mismatch, {sigma_orig.ndim} != {len(self._transpose) + 1}"
            )
            item = {'image': y_csi, 'label': np.array([]), 'sigma': sigma_orig}
            item = self.transpose_collate_fn([item])[0]
            y_csi = item['image']
            sigma_orig = item['sigma']
        return y_csi, sigma_orig

    def _handle_complex_view(self, y_csi, sigma_orig):
        item = {'image': y_csi, 'label': np.array([]), 'sigma': sigma_orig}
        item = self.complex_view_collate_fn([item])[0]
        return item['image'], item['sigma']

    def _apply_corruption(self, y_csi, sigma_orig, idx):
        item = {'image': y_csi, 'sigma': sigma_orig, 'idx': idx}
        item = self.corruption_collate_fn([item])[0]
        return item['image'], item['sigma'], item['corruption_label']

    def _apply_sigma_estimation_error(self, sigma_nu, item_fname, idx, t_idx=-1):
        if self.sigma_est_samples is None:
            return sigma_nu
        item = {'sigma': sigma_nu, 'filename': item_fname, 'idx': idx, 't_idx': t_idx}
        item = self.sigma_estimation_error_collate_fn([item])[0]
        return item['sigma']

    def _sample_time_slice(self, y_csi, sigma_orig, t_idx=None):
        if self._label_spliting_flag:
            num_frames = y_csi.shape[0]
            if t_idx is None or int(t_idx) < 0 or int(t_idx) >= num_frames:
                t_idx = int(np.random.randint(0, num_frames))
            else:
                t_idx = int(t_idx)
            y_csi = y_csi[t_idx:t_idx + 1]
            if sigma_orig.shape[0] == num_frames:
                sigma_orig = sigma_orig[t_idx:t_idx + 1]
            return y_csi, sigma_orig, t_idx
        return y_csi, sigma_orig, -1

    def _split_label(self, y_csi):
        # FDD split (Section 7.2.1): split 52 subcarriers in half into target (y_dl) and condition (y_ul).
        if self._label_spliting_flag:
            y_target, y_cond = np.split(y_csi, 2, axis=2)
        else:
            y_target = y_csi
            y_cond = np.zeros([self.image_shape[0], 0], dtype=np.float32)
        return y_target, y_cond

    def _format_output(self, x_nu, cond_label, sigma_nu, item_fname, corruption_label, t_idx=-1):
        dtype = np.complex64 if self._view_as_complex else np.float32
        return_complex_merge_axis = -1 if self._complex_merge_axis is None else self._complex_merge_axis

        return {
            'image': x_nu.astype(dtype),
            'label': cond_label.astype(dtype),
            'sigma': sigma_nu.astype(np.float32),
            'filename': item_fname,
            'noise': np.random.randn(*x_nu.shape),
            'corruption_label': corruption_label,
            'additive_noise_sigma': self.additive_noise_sigma,
            'complex_merge_axis': return_complex_merge_axis,
            'axis_name': self._axis_name,
            't_idx': int(t_idx),
        }

    def __create_item__(self, item_fname, idx, t_idx=None):
        y_csi, sigma_orig = self._load_and_normalize(item_fname)
        y_csi, sigma_orig, sampled_t_idx = self._sample_time_slice(y_csi, sigma_orig, t_idx=t_idx)
        y_csi, sigma_orig = self._apply_transpose(y_csi, sigma_orig)
        y_csi, sigma_orig = self._handle_complex_view(y_csi, sigma_orig)
        y_target, cond_label = self._split_label(y_csi)
        x_nu, sigma_nu, corruption_label = self._apply_corruption(y_target, sigma_orig, idx)
        sigma_nu = self._apply_sigma_estimation_error(sigma_nu, item_fname, idx, t_idx=sampled_t_idx)

        if self._noise_mean_flag:
            item = {'sigma': sigma_nu}
            item = self.noise_mean_collate_fn([item])[0]
            sigma_nu = item['sigma']

        return self._format_output(x_nu, cond_label, sigma_nu, item_fname, corruption_label, t_idx=sampled_t_idx)

    def __getitem__(self, idx):
        if self._expand_all_frames:
            file_idx = idx // self._num_frames_per_file
            t_idx = idx % self._num_frames_per_file
            item_fname = self._fname[file_idx]
            return_item = self.__create_item__(item_fname, idx, t_idx=t_idx)
        else:
            item_fname = self._fname[idx]
            return_item = self.__create_item__(item_fname, idx)
        return_item['idx'] = idx
        return return_item

    @property
    def name(self):
        return self._name

    @property
    def image_shape(self):
        return list(self._raw_shape[1:])

    @property
    def num_channels(self):
        assert len(self.image_shape) == 3  # CHW
        return self.image_shape[0]

    @property
    def resolution(self):
        assert len(self.image_shape) == 3  # CHW
        return self.image_shape[1:]

    @property
    def label_shape(self):
        return list(self._label_shape) if self._label_spliting_flag else [0]

    @property
    def label_dim(self):
        return self.label_shape[0] if self._label_spliting_flag else 0

    @property
    def has_labels(self):
        return any(x != 0 for x in self.label_shape)

    @property
    def has_onehot_labels(self):
        return self._get_raw_labels().dtype == np.int64

    @property
    def get_normalize_value(self):
        return self._normalize_value

    @property
    def calculate_normalized_value(self):
        var_sum = 0.0
        var_count = 0
        noise_var_sum = 0.0
        noise_var_count = 0

        for fname in tqdm(self._fname, desc="Calculating normalized value"):
            y_csi, sigma_orig = self._load_and_normalize(fname)
            var_sum += np.sqrt(
                (np.sum(y_csi.real.flatten() ** 2) + np.sum(y_csi.imag.flatten() ** 2))
                / (y_csi.flatten().size * 2)
            )
            var_count += 1
            noise_var_sum += np.sqrt(np.sum((sigma_orig ** 2).flatten()) / sigma_orig.flatten().size)
            noise_var_count += 1

        return (var_sum / var_count), (noise_var_sum / noise_var_count)


class TransposeCollateFn:
    """Transpose leading axes of CSI ('image', 'label') and noise SD ('sigma') tensors."""

    def __init__(self, transpose=None):
        self._transpose = tuple(transpose) if transpose is not None else None
        self.__name__ = "TransposeCollateFn"

    def __call__(self, batch):
        if self._transpose is None:
            return batch

        for item in batch:
            img_ndim = item['image'].ndim
            transpose_axes = self._transpose + tuple(range(len(self._transpose), img_ndim))
            item['image'] = np.transpose(item['image'], transpose_axes)

            if item['label'].size > 0:
                lbl_ndim = item['label'].ndim
                lbl_axes = self._transpose + tuple(range(len(self._transpose), lbl_ndim))
                item['label'] = np.transpose(item['label'], lbl_axes)

            if item['sigma'].ndim >= len(self._transpose):
                sig_ndim = item['sigma'].ndim
                sig_axes = self._transpose + tuple(range(len(self._transpose), sig_ndim))
                item['sigma'] = np.transpose(item['sigma'], sig_axes)

            if 'noise' in item:
                noise_ndim = item['noise'].ndim
                noise_axes = self._transpose + tuple(range(len(self._transpose), noise_ndim))
                item['noise'] = np.transpose(item['noise'], noise_axes)

            if 'axis_name' in item:
                old_axis_name = list(item['axis_name'])
                new_axis_name = [old_axis_name[ax] for ax in self._transpose]
                for i in range(len(old_axis_name)):
                    if i not in self._transpose:
                        new_axis_name.append(old_axis_name[i])
                item['axis_name'] = new_axis_name
        return batch


class ComplexViewCollateFn:
    """Convert complex CSI tensor C^{AxFxC} into real-valued stacked I/Q form R^{2xAxFxC} (Section 3.1)."""

    def __init__(self, view_as_complex=False, complex_merge_axis=0):
        self._view_as_complex = view_as_complex
        self._complex_merge_axis = complex_merge_axis
        self.__name__ = "ComplexViewCollateFn"

    def __call__(self, batch):
        if self._view_as_complex:
            for item in batch:
                for key in ['image', 'label']:
                    if item[key].size > 0:
                        item[key] = item[key].astype(np.complex64)
                item['sigma'] = item['sigma'].astype(np.float32)
            return batch

        for item in batch:
            for key in ['image', 'label']:
                if item[key].size == 0 or not np.iscomplexobj(item[key]):
                    item[key] = item[key].astype(np.float32)
                    continue

                data = item[key]
                if self._complex_merge_axis is not None:
                    data = np.append(data.real, data.imag, axis=self._complex_merge_axis)
                else:
                    data = np.expand_dims(data, -1)
                    data = np.append(data.real, data.imag, axis=-1)
                item[key] = data.astype(np.float32)

            # Duplicate Sigma_orig identically across real and imaginary parts (circular symmetry, Section 3.1).
            sigma_orig = item['sigma']
            if self._complex_merge_axis is not None:
                sigma_orig = np.append(sigma_orig, sigma_orig, axis=self._complex_merge_axis)
            else:
                sigma_orig = np.expand_dims(sigma_orig, -1)
                sigma_orig = np.append(sigma_orig, sigma_orig, axis=-1)
            item['sigma'] = sigma_orig.astype(np.float32)

            if 'noise' in item:
                item['noise'] = np.random.randn(*item['image'].shape)

            if 'axis_name' in item:
                axis_name = list(item['axis_name'])
                if self._complex_merge_axis is not None:
                    axis_name[self._complex_merge_axis] = 'complex/' + axis_name[self._complex_merge_axis]
                else:
                    axis_name.append('complex')
                item['axis_name'] = axis_name

        return batch


class AlternativeCorruptionCollateFn:
    """Synthesize offline anisotropic noisy observations via Equation (25).

    Sigma_train = sigma_additive * (Sigma_hat_orig / RMS[Sigma_hat_orig]),
    x_nu = y + Sigma_train * eps_nu,  eps_nu ~ N(0, I) with a fixed per-sample seed.
    """

    def __init__(
        self,
        additive_noise_sigma=0.0,
        multiply_noise_sigma=1.0,
        corruption_probability_per_image=0.0,
        only_additive_noise=True,
        image_corruption_seed=112154,
        image_noise_seed=445481,
        snr_range=None,
    ):
        self.additive_noise_sigma = additive_noise_sigma
        self.corruption_probability_per_image = corruption_probability_per_image
        self.only_additive_noise = only_additive_noise
        self._image_corruption_seed = image_corruption_seed
        self._image_noise_seed = image_noise_seed
        self.__name__ = "AlternativeCorruptionCollateFn"

    def __call__(self, batch):
        active = (self.additive_noise_sigma > 0.0) and (self.corruption_probability_per_image > 0.0)
        if not active:
            for item in batch:
                if self.only_additive_noise:
                    item['sigma'] = np.zeros_like(item['sigma'])
                item['corruption_label'] = 0
            return batch

        for item in batch:
            idx = item['idx']
            y_csi = item['image']
            sigma_orig = item['sigma']

            np_gen = np.random.default_rng(int(self._image_corruption_seed + 175 + idx))
            if np_gen.random() < self.corruption_probability_per_image:
                torch_gen = torch.Generator()
                torch_gen.manual_seed(int(idx + self._image_noise_seed + 4454))

                corruption_label = 1
                if np.iscomplexobj(y_csi):
                    noise_r = torch.randn(y_csi.shape, generator=torch_gen).numpy()
                    noise_i = torch.randn(y_csi.shape, generator=torch_gen).numpy()
                    eps_nu = (noise_r + 1j * noise_i) / np.sqrt(2.0)
                else:
                    eps_nu = torch.randn(y_csi.shape, generator=torch_gen).numpy()

                # Equation (25): Sigma_nu = sigma_additive * Sigma_hat_orig / RMS[Sigma_hat_orig].
                sigma_orig_rms = sigma_mean(sigma_orig)
                scale_factor = self.additive_noise_sigma / sigma_orig_rms + 1.0
                sigma_nu = sigma_orig * scale_factor - sigma_orig

                x_nu = y_csi + (eps_nu * sigma_nu).astype(y_csi.dtype)
            else:
                x_nu = y_csi
                sigma_nu = np.zeros_like(sigma_orig) if self.only_additive_noise else sigma_orig
                corruption_label = 0

            item['image'] = x_nu
            item['sigma'] = sigma_nu
            item['corruption_label'] = corruption_label

        return batch


class SigmaEstimationErrorCollateFn:
    """Deterministic scaled-chi Sigma_nu estimation error model (Appendix E.3).

    sigma_hat_{f,a} = sigma_{f,a} * sqrt(Q_{f,a} / (2C)),  Q_{f,a} ~ chi^2_{2C},
    with C = sigma_est_samples active subcarriers (default C = 52, df = 104).
    """

    def __init__(
        self,
        sigma_est_samples=None,
        sigma_error_seed=DEFAULT_SIGMA_ERROR_SEED,
        view_as_complex=False,
        complex_merge_axis=0,
        root_path=None,
    ):
        if sigma_est_samples is not None:
            sigma_est_samples = int(sigma_est_samples)
            if sigma_est_samples < 1:
                raise ValueError(f"sigma_est_samples must be >= 1 or None, got {sigma_est_samples}")
        self.sigma_est_samples = sigma_est_samples
        self.sigma_error_seed = int(sigma_error_seed)
        self.view_as_complex = bool(view_as_complex)
        self.complex_merge_axis = complex_merge_axis
        self.root_path = root_path
        self.__name__ = "SigmaEstimationErrorCollateFn"

    def __call__(self, batch):
        if self.sigma_est_samples is None:
            return batch

        df = 2 * self.sigma_est_samples
        for item in batch:
            sigma_nu = np.asarray(item['sigma'])
            item_key = _canonical_item_key(item.get('filename', None), self.root_path)
            if item_key is None:
                item_key = f"idx:{item.get('idx', 0)}"
            t_idx = int(item.get('t_idx', -1))

            sample_seed = _deterministic_sigma_error_seed(self.sigma_error_seed, item_key, t_idx)
            rng = np.random.default_rng(sample_seed)

            if sigma_nu.ndim == 0 or self.view_as_complex:
                base_shape = sigma_nu.shape
                chi_scale = np.sqrt(rng.chisquare(df=df, size=base_shape) / float(df))
                full_scale = chi_scale
            elif self.complex_merge_axis is not None:
                axis = self.complex_merge_axis % sigma_nu.ndim
                if sigma_nu.shape[axis] % 2 != 0:
                    raise ValueError(
                        f"Expected even size on complex_merge_axis={axis} for sigma shape {sigma_nu.shape}"
                    )
                base_shape = list(sigma_nu.shape)
                base_shape[axis] //= 2
                chi_scale = np.sqrt(rng.chisquare(df=df, size=tuple(base_shape)) / float(df))
                full_scale = np.concatenate((chi_scale, chi_scale), axis=axis)
            else:
                if sigma_nu.shape[-1] != 2:
                    raise ValueError(
                        f"Expected trailing axis of size 2 when complex_merge_axis is None, got sigma shape {sigma_nu.shape}"
                    )
                base_shape = sigma_nu.shape[:-1] + (1,)
                chi_scale = np.sqrt(rng.chisquare(df=df, size=base_shape) / float(df))
                full_scale = np.concatenate((chi_scale, chi_scale), axis=-1)

            item['sigma'] = (sigma_nu.astype(np.float64) * full_scale).astype(np.float32)

        return batch


class NoiseMeanCollateFn:
    """Collapse element-wise Sigma_nu to per-sample scalar RMS sigma_bar_nu = RMS[Sigma_nu] (Iso ASM, Section 5)."""

    def __init__(self, noise_mean_flag=True, noise_mean_alter_way=True):
        self.noise_mean_flag = noise_mean_flag
        self.noise_mean_alter_way = True
        self.__name__ = "NoiseMeanCollateFn"

    def __call__(self, batch):
        if not self.noise_mean_flag:
            return batch

        for item in batch:
            item['sigma'] = np.array(np.sqrt(np.mean(np.power(item['sigma'], 2))), dtype=np.float32)
        return batch


class rf_augmentation_collate_fn:
    """Data augmentations for wireless CSI (Appendix D): random phase shift & antenna permutation."""

    def __init__(
        self,
        flip_probability=0.0,
        phase_shift_probability=0.0,
        ant_axis=None,
        complex_axis=None,
        other_collate_fn=[],
        is_label_complex=False,
    ):
        self._flip_probability = flip_probability
        self._phase_shift_probability = phase_shift_probability
        self._ant_axis = ant_axis
        self._complex_axis = complex_axis
        self._is_label_complex = is_label_complex
        self._other_collate_fn = other_collate_fn

        self._name = str(["rf_augmentation_collate_fn"] + [fn.__name__ for fn in self._other_collate_fn])

    def __call__(self, batch):
        if self._phase_shift_probability > 0.0:
            batch = self.random_phase_shift_collate_fn(batch)
        if self._flip_probability > 0.0:
            batch = self.antenna_random_flip_collate_fn(batch)

        for collate_fn in self._other_collate_fn:
            batch = collate_fn(batch)
        return batch

    @property
    def __name__(self):
        return self._name

    def random_phase_shift_collate_fn(self, batch):
        """Multiply each complex CSI sample by e^{j theta_aug}, theta_aug ~ U[0, 2*pi] (Appendix D)."""
        shifted_batch = []

        is_complex = np.iscomplexobj(batch[0]['image'])
        axis_name_list = batch[0]['axis_name']

        complex_axis = None
        if not is_complex:
            if self._complex_axis is not None:
                complex_axis = self._complex_axis
            else:
                for idx, axis_name in enumerate(axis_name_list):
                    if 'complex' in axis_name:
                        complex_axis = idx
                        break
                assert complex_axis is not None, "No complex axis found in axis_name"
                self._complex_axis = complex_axis

        for item in batch:
            x_nu = item['image']
            cond_label = item['label']

            if complex_axis is not None:
                real_part, imag_part = np.split(x_nu, 2, axis=complex_axis)
                x_nu = real_part + 1j * imag_part

                if self._is_label_complex and cond_label.size > 0 and len(cond_label.shape) > complex_axis:
                    real_part, imag_part = np.split(cond_label, 2, axis=complex_axis)
                    cond_label = real_part + 1j * imag_part

            theta_aug = np.random.uniform(0, 2 * np.pi)
            phase_factor = np.exp(1j * theta_aug)

            shifted_x = x_nu * phase_factor
            shifted_label = cond_label * phase_factor if cond_label.size > 0 else cond_label

            if complex_axis is not None:
                shifted_x = np.concatenate((shifted_x.real, shifted_x.imag), axis=complex_axis)
                if self._is_label_complex and shifted_label.size > 0 and len(shifted_label.shape) > complex_axis:
                    shifted_label = np.concatenate((shifted_label.real, shifted_label.imag), axis=complex_axis)

            item['image'] = shifted_x
            item['label'] = shifted_label
            shifted_batch.append(item)

        return shifted_batch

    def antenna_random_flip_collate_fn(self, batch):
        """Apply random permutation along the antenna axis to CSI, condition, and Sigma_nu (Appendix D)."""
        if self._ant_axis is not None:
            ant_axis = self._ant_axis
        else:
            axis_name_list = batch[0]['axis_name']
            ant_axis = None
            for idx, axis_name in enumerate(axis_name_list):
                if 'antenna' in axis_name:
                    ant_axis = idx
                    break
            assert ant_axis is not None, "No antenna axis found in axis_name"
            self._ant_axis = ant_axis

        ant_axis_size = batch[0]['image'].shape[ant_axis]

        if self._complex_axis is None:
            axis_name_list = batch[0]['axis_name']
            if 'complex' in axis_name_list[ant_axis]:
                ant_axis_complex = True
                ant_axis_size = ant_axis_size // 2
                self._complex_axis = ant_axis
            else:
                ant_axis_complex = False
        else:
            if self._complex_axis == ant_axis:
                ant_axis_complex = True
                ant_axis_size = ant_axis_size // 2
            else:
                ant_axis_complex = False

        permuted_batch = []
        for item in batch:
            if (self._flip_probability > 0.0) and (np.random.rand() < self._flip_probability):
                x_nu = item['image']
                sigma_nu = item['sigma']
                cond_label = item['label']

                perm_idx = np.random.permutation(ant_axis_size)
                if ant_axis_complex:
                    perm_idx = np.concatenate((perm_idx, perm_idx + ant_axis_size))

                item['image'] = np.take(x_nu, perm_idx, axis=ant_axis)
                if item['sigma'].ndim > ant_axis:
                    if item['sigma'].shape[ant_axis] == item['image'].shape[ant_axis]:
                        item['sigma'] = np.take(sigma_nu, perm_idx, axis=ant_axis)
                    else:
                        warnings.warn(
                            f"Sigma shape {sigma_nu.shape} does not match expected antenna axis size {ant_axis_size}, skipping sigma permutation"
                        )
                if cond_label.shape[0] != 0 and len(cond_label.shape) > ant_axis:
                    item['label'] = np.take(cond_label, perm_idx, axis=ant_axis)
                item['flip_aug'] = 1
            else:
                item['flip_aug'] = 0
            permuted_batch.append(item)

        return permuted_batch


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "../data/RENEW/updown_link_test/train"
    dataset = renewRfProcessedDataset(path=path, view_as_complex=True, dataset_keep_percentage=1.0)
    print(dataset.calculate_normalized_value)
