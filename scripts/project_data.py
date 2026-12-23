"""Finite indexed LIBERO dataset with upstream action/image semantics.

Unlike the upstream infinite reader, workers can sample different episodes and
validation has an explicit, reproducible end. Actions, image offset, interpolation,
gripper threshold, missing arm and color convention match LiberoHandler.
"""
from collections import OrderedDict
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.interpolate import interp1d
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from datasets.domain_handler.simulations import LiberoHandler
from datasets.utils import decode_image_from_bytes


class LiberoDataset(Dataset):
    def __init__(self, meta_path, training, num_actions=30, frames_per_episode=None):
        self.meta = json.loads(Path(meta_path).read_text())
        root = Path(__file__).resolve().parents[1]
        self.meta['datalist'] = [str(root / path) for path in self.meta['datalist']]
        assert self.meta['dataset_name'] == 'libero'
        self.training = training
        self.num_actions = num_actions
        self.cache = OrderedDict()
        self.index = []
        self.episode_indices = []
        self.aug = transforms.Compose([
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            *([transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.2, hue=0.)] if training else []),
            transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])
        self.handler = LiberoHandler(self.meta, num_views=3)
        for episode in range(len(self.meta['datalist'])):
            data = self._load(episode)
            valid = data['valid']
            if frames_per_episode is not None:
                valid = valid[np.unique(np.linspace(0, len(valid) - 1, min(frames_per_episode, len(valid))).round().astype(int))]
            start = len(self.index)
            self.index.extend((episode, int(i)) for i in valid)
            self.episode_indices.append(list(range(start, len(self.index))))
        assert self.index, 'No valid moving frames'

    def _load(self, episode):
        if episode in self.cache:
            self.cache.move_to_end(episode)
            return self.cache[episode]
        with h5py.File(self.meta['datalist'][episode]) as f:
            left, right, _, _, freq, qdur = self.handler.build_left_right(f)
            images = self.handler.get_image_datasets(f)
            language = self.handler.read_instruction(f)
        ref = np.arange(len(left), dtype=np.float64) / freq
        candidates = np.asarray(list(self.handler.index_candidates(len(left), self.training)))
        q = np.stack([np.linspace(ref[i], min(ref[i] + qdur, ref.max()), self.num_actions + 1, dtype=np.float32) for i in candidates])
        lseq = interp1d(ref, left, axis=0, bounds_error=False, fill_value=(left[0], left[-1]))(q)
        rseq = interp1d(ref, right, axis=0, bounds_error=False, fill_value=(right[0], right[-1]))(q)
        valid = candidates[(np.abs(lseq[:, 1] - lseq[:, 0]).max(1) >= 1e-5) |
                           (np.abs(rseq[:, 1] - rseq[:, 0]).max(1) >= 1e-5)]
        seq = np.concatenate([lseq, rseq], axis=-1).astype(np.float32)
        data = {'seq': seq, 'valid': valid, 'images': images, 'language': language}
        self.cache[episode] = data
        if len(self.cache) > 64:
            self.cache.popitem(last=False)
        return data

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        episode, frame = self.index[index]
        data = self._load(episode)
        images = [self.aug(decode_image_from_bytes(img[frame])) for img in data['images']]
        images.append(torch.zeros_like(images[0]))
        seq = torch.from_numpy(data['seq'][frame].copy())
        return {'domain_id': torch.tensor(3), 'language_instruction': data['language'],
                'image_input': torch.stack(images), 'image_mask': torch.tensor([True, True, False]),
                'proprio': seq[0], 'action': seq[1:]}

    def sample_weights(self):
        # Uniform task -> uniform trajectory -> uniform valid timestep.
        tasks = {}
        for ep, path in enumerate(self.meta['datalist']):
            tasks.setdefault(Path(path).parent.name, []).append(ep)
        weights = np.zeros(len(self))
        for eps in tasks.values():
            for ep in eps:
                idx = self.episode_indices[ep]
                weights[idx] = 1 / (len(eps) * len(idx))
        return torch.as_tensor(weights, dtype=torch.double)
