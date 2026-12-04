"""
Copyright (c) 2022, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import time
import random
import torch
from myMiD.datasets.data_utils import move_to_cuda
from torch.utils.data import DataLoader


class MultiIterLoader:
    """
    A simple wrapper for iterating over multiple iterators.

    Args:
        loaders (List[Loader]): List of Iterator loaders.
        ratios (List[float]): List of ratios to sample from each loader. If None, all loaders are sampled uniformly.
    """

    def __init__(self, loaders, ratios=None):
        # assert all loaders has __next__ method
        for loader in loaders:
            assert hasattr(
                loader, "__next__"
            ), "Loader {} has no __next__ method.".format(loader)

        if ratios is None:
            ratios = [1.0] * len(loaders)
        else:
            assert len(ratios) == len(loaders)
            ratios = [float(ratio) / sum(ratios) for ratio in ratios]

        self.loaders = loaders
        self.ratios = ratios

    def __next__(self):
        # each iter: random choose a dataloader
        loader_idx = random.choices(range(len(self.loaders)), self.ratios, k=1)[0]
        return next(self.loaders[loader_idx])  # 每个 loader 应该都是 IterLoader class


class BalancedDatasetBatchLoader:
    """Yield one already-collated sample from every dataset per training step."""

    def __init__(self, loaders, pad_token_id, label_names, expected_dataset_ids=None):
        if len(loaders) < 2:
            raise ValueError("BalancedDatasetBatchLoader needs multiple datasets")
        self.loaders = loaders
        self.pad_token_id = int(pad_token_id)
        self.label_names = list(label_names)
        self.expected_dataset_ids = (
            None
            if expected_dataset_ids is None
            else {str(dataset_id).lower() for dataset_id in expected_dataset_ids}
        )

    @staticmethod
    def _pad_axis(tensor, target, axis, value=0, left=False):
        current = tensor.size(axis)
        if current == target:
            return tensor
        shape = list(tensor.shape)
        shape[axis] = target - current
        padding = tensor.new_full(shape, value)
        return (
            torch.cat((padding, tensor), dim=axis)
            if left
            else torch.cat((tensor, padding), dim=axis)
        )

    def _merge(self, batches):
        max_tokens = max(batch["input_ids"].size(1) for batch in batches)
        max_turns = max(batch["feature_masks"].size(1) for batch in batches)
        max_audio_dim = max(batch["feature_audios"].size(-1) for batch in batches)
        max_visual_dim = max(batch["feature_visuals"].size(-1) for batch in batches)

        merged = {
            "input_ids": torch.cat(
                [
                    self._pad_axis(batch["input_ids"], max_tokens, 1, self.pad_token_id)
                    for batch in batches
                ],
                dim=0,
            ),
            "labels": torch.cat(
                [
                    self._pad_axis(batch["labels"], max_tokens, 1, -100)
                    for batch in batches
                ],
                dim=0,
            ),
            "feature_texts": torch.cat(
                [
                    self._pad_axis(batch["feature_texts"], max_turns, 1, 0, left=True)
                    for batch in batches
                ],
                dim=0,
            ),
            "feature_audios": torch.cat(
                [
                    self._pad_axis(
                        self._pad_axis(
                            batch["feature_audios"], max_turns, 1, 0, left=True
                        ),
                        max_audio_dim,
                        -1,
                        0,
                    )
                    for batch in batches
                ],
                dim=0,
            ),
            "feature_visuals": torch.cat(
                [
                    self._pad_axis(
                        self._pad_axis(
                            batch["feature_visuals"], max_turns, 1, 0, left=True
                        ),
                        max_visual_dim,
                        -1,
                        0,
                    )
                    for batch in batches
                ],
                dim=0,
            ),
            "feature_masks": torch.cat(
                [
                    self._pad_axis(batch["feature_masks"], max_turns, 1, 0, left=True)
                    for batch in batches
                ],
                dim=0,
            ),
            "speaker_qmasks": torch.cat(
                [
                    self._pad_axis(batch["speaker_qmasks"], max_turns, 1, 0, left=True)
                    for batch in batches
                ],
                dim=0,
            ),
            "modality_availability": torch.cat(
                [batch["modality_availability"] for batch in batches], dim=0
            ),
            "turn_ids": torch.cat([batch["turn_ids"] for batch in batches], dim=0),
            "label_ids": torch.cat([batch["label_ids"] for batch in batches], dim=0),
            "attention_masks": None,
            "label_names": self.label_names,
            "sample_ids": sum((batch["sample_ids"] for batch in batches), []),
            "conv_ids": sum((batch["conv_ids"] for batch in batches), []),
            "dataset_ids": sum((batch["dataset_ids"] for batch in batches), []),
            "dataset": "mixed",
            "face_or_frame": batches[0]["face_or_frame"],
        }
        merged["attention_masks"] = merged["input_ids"].ne(self.pad_token_id)
        ids = merged["dataset_ids"]
        if len(ids) != len(batches) or len(set(ids)) != len(ids):
            raise RuntimeError(f"Expected one distinct dataset per batch: {ids}")
        if (
            self.expected_dataset_ids is not None
            and {str(dataset_id).lower() for dataset_id in ids}
            != self.expected_dataset_ids
        ):
            raise RuntimeError(
                "Balanced batch does not contain exactly the configured datasets: "
                f"got {ids}, expected {sorted(self.expected_dataset_ids)}"
            )
        return merged

    def __next__(self):
        return self._merge([next(loader) for loader in self.loaders])

    def __iter__(self):
        return self

    def __len__(self):
        return min(len(loader) for loader in self.loaders)


class IterLoader:
    """
    A wrapper to convert DataLoader as an infinite iterator.

    Modified from:
        https://github.com/open-mmlab/mmcv/blob/master/mmcv/runner/iter_based_runner.py
    """

    # pipeline: PrefetchLoader -> iter -> next -> samples
    def __init__(self, dataloader: DataLoader, use_distributed: bool = False):
        self._dataloader = dataloader  # PrefetchLoader class
        self.iter_loader = iter(self._dataloader)  # iter 就是初始化一个加载器
        self._use_distributed = use_distributed
        self._epoch = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    # target: 读取一个 batch-wise samples
    # => iter_loader 属于 PrefetchLoader class
    def __next__(self):
        try:
            data = next(self.iter_loader)  # iter -> next -> samples
        except StopIteration:  # finish one iter, then re-initialize it
            self._epoch += 1
            if hasattr(self._dataloader.sampler, "set_epoch") and self._use_distributed:
                self._dataloader.sampler.set_epoch(self._epoch)
            time.sleep(2)  # Prevent possible deadlock during epoch transition
            self.iter_loader = iter(self._dataloader)
            data = next(self.iter_loader)

        return data

    def __iter__(self):
        return self

    def __len__(self):
        return len(self._dataloader)


# MultiIterLoader -> IterLoader -> PrefetchLoader
class PrefetchLoader(object):
    """
    Modified from https://github.com/ChenRocks/UNITER.

    overlap compute and cuda data transfer
    (copied and then modified from nvidia apex)
    """

    def __init__(self, loader):
        self.loader = loader
        self.stream = torch.cuda.Stream()

    def __iter__(self):
        loader_it = iter(self.loader)  # DataLoader class
        self.preload(
            loader_it
        )  # preload self.batch [从 loader_it 中预先抽取一个 self.batch]
        batch = self.next(loader_it)
        while batch is not None:
            is_tuple = isinstance(batch, tuple)
            if is_tuple:
                task, batch = batch

            if is_tuple:
                yield task, batch
            else:
                yield batch
            batch = self.next(loader_it)

    def __len__(self):
        return len(self.loader)

    def preload(self, it):
        try:
            self.batch = next(it)
        except StopIteration:
            self.batch = None
            return
        with torch.cuda.stream(self.stream):
            self.batch = move_to_cuda(self.batch)

    # sample to one stream, and preload another batch
    def next(self, it):
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.batch
        if batch is not None:
            record_cuda_stream(batch)
        self.preload(it)  # 是这一行报错的
        return batch

    def __getattr__(self, name):
        method = self.loader.__getattribute__(name)
        return method


## for distribution training
# 目标：采用迭代的方式，将所有变量存储在 current_stream() 中
def record_cuda_stream(batch):
    if isinstance(batch, torch.Tensor):
        batch.record_stream(torch.cuda.current_stream())
    elif isinstance(batch, list) or isinstance(batch, tuple):
        for t in batch:
            record_cuda_stream(t)
    elif isinstance(batch, dict):
        for t in batch.values():
            record_cuda_stream(t)
    else:
        pass
