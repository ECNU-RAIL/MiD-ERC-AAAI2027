"""
Copyright (c) 2022, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import os
import logging

import torch
import torch.distributed as dist
from myMiD.common.dist_utils import (
    get_rank,
    get_world_size,
    is_main_process,
    is_dist_avail_and_initialized,
)
from myMiD.common.logger import MetricLogger, SmoothedValue
from myMiD.common.registry import registry
from myMiD.datasets.data_utils import prepare_sample


# main process: model, dataset, training, evaluation, ...
class BaseTask:
    def __init__(self, **kwargs):
        super().__init__()
        self.inst_id_key = "instance_id"
        self._latest_epoch_causal_logits = {}

    @classmethod
    def setup_task(cls, **kwargs):
        return cls()  # 'affectgpt.tasks.video_text_pretrain.VideoTextPretrainTask'

    def build_model(self, cfg):
        model_config = cfg.model_cfg
        model_cls = registry.get_model_class(model_config.arch)
        return model_cls.from_config(model_config)

    def build_datasets(self, cfg):
        """
        Build a dictionary of datasets, keyed by split 'train', 'valid', 'test'.

        Args:
            cfg (common.config.Config): _description_

        Returns:
            dict: Dictionary of torch.utils.data.Dataset objects by split.
        """

        datasets = dict()
        datasets_cfg = cfg.datasets_cfg
        model_cfg = cfg.model_cfg
        assert len(datasets_cfg) > 0, "At least one dataset has to be specified."

        for name in datasets_cfg:
            dataset_cfg = datasets_cfg[name]
            ############################ dataset_config Post-processing ############################
            assert dataset_cfg is not None
            if dataset_cfg.face_or_frame.startswith("multi"):
                assert model_cfg.multi_fusion_type in ["attention", "qformer"]
            builder = registry.get_builder_class(name)(
                dataset_cfg, model_cfg
            )  # 找到这个dataset对应的builder
            ########################################################################################
            dataset = (
                builder.build_datasets()
            )  # 每个builder有自己的 build_datasets 函数
            for split_dataset in dataset.values():
                split_dataset.name = name
                if "sample_ratio" in dataset_cfg:
                    split_dataset.sample_ratio = dataset_cfg.sample_ratio
            datasets[name] = dataset
        return datasets

    # training: one iter
    def train_step(self, model, samples):
        return model(samples)

    def valid_step(self, model, samples):
        raise NotImplementedError

    def before_evaluation(self, model, dataset, **kwargs):
        model.before_evaluation(dataset=dataset, task_type=type(self))

    def after_evaluation(self, **kwargs):
        pass

    def inference_step(self):
        raise NotImplementedError

    def pop_epoch_causal_logits(self):
        logits = self._latest_epoch_causal_logits
        self._latest_epoch_causal_logits = {}
        return logits

    def evaluation(self, model, data_loader, cuda_enabled=True):
        metric_logger = MetricLogger(delimiter="  ")
        header = "Evaluation"
        # TODO make it configurable
        print_freq = 10

        results = []

        for samples in metric_logger.log_every(data_loader, print_freq, header):
            samples = prepare_sample(samples, cuda_enabled=cuda_enabled)

            eval_output = self.valid_step(model=model, samples=samples)
            results.extend(eval_output)

        if is_dist_avail_and_initialized():
            dist.barrier()

        return results

    # one epoch contains iters_per_epoch iters (see trains.config)
    def train_epoch(
        self,
        epoch,
        model,
        data_loader,
        optimizer,
        lr_scheduler,
        scaler=None,
        cuda_enabled=False,
        log_freq=50,
        accum_grad_iters=1,
        zero_based_lr_schedule=False,
        micro_iters_per_epoch=None,
        lr_scheduler_per_optimizer_step=False,
        on_optimizer_step=None,
    ):
        inner_epoch = epoch
        accum_grad_iters = max(int(accum_grad_iters), 1)
        iters_per_epoch = int(
            micro_iters_per_epoch
            if micro_iters_per_epoch is not None
            else lr_scheduler.iters_per_epoch
        )
        use_amp = scaler is not None
        optimizer_step_index = 0
        accumulated_sample_count = 0

        if not hasattr(data_loader, "__next__"):
            # convert to iterator if not already
            data_loader = iter(data_loader)

        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.8f}"))
        metric_logger.add_meter("loss", SmoothedValue(window_size=1, fmt="{value:.8f}"))
        self._latest_epoch_causal_logits = {}

        # if iter-based runner, schedule lr based on inner epoch.
        logging.info(
            "Start training epoch {}, {} iters per inner epoch.".format(
                epoch, iters_per_epoch
            )
        )
        header = "Train: data epoch: [{}]".format(epoch)  # 'Train: data epoch: [0]'

        for i in metric_logger.log_every(range(iters_per_epoch), log_freq, header):
            # if using iter-based runner, we stop after iters_per_epoch iterations.
            if i >= iters_per_epoch:
                break

            samples = next(data_loader)
            samples = prepare_sample(
                samples, cuda_enabled=cuda_enabled
            )  # move all samples-tensor into cuda
            samples.update(  # add new key-value into map
                {
                    "epoch": inner_epoch,
                    "num_iters_per_epoch": iters_per_epoch,
                    "iters": i,
                }
            )

            # Preserve the historical one-based schedule by default. Small
            # subset experiments can opt into a zero-based schedule so a
            # single-epoch run starts at init_lr instead of entering the
            # cosine schedule near its end on epoch 1.
            lr_epoch = inner_epoch - 1 if zero_based_lr_schedule else inner_epoch
            if not lr_scheduler_per_optimizer_step:
                lr_scheduler.step(cur_epoch=lr_epoch, cur_step=i)

            # (amp, scaler) for amp training [不同版本下，调用的方式存在差别]
            autocast_dtype = getattr(model, "llm_autocast_dtype", torch.float16)
            if torch.__version__.startswith("2.4.0"):
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=autocast_dtype):
                    step_output = self.train_step(model=model, samples=samples)
            elif torch.__version__.startswith("2.1.0"):
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=autocast_dtype):
                    step_output = self.train_step(model=model, samples=samples)
            else:
                assert 1 == 0, f"unsupport torch version"

            if isinstance(step_output, dict):
                loss = step_output["loss"]
                if "mid_logits" in step_output and "sample_ids" in samples:
                    logits = step_output["mid_logits"].detach().float().cpu()
                    for sample_id, logit in zip(samples["sample_ids"], logits):
                        self._latest_epoch_causal_logits[sample_id] = logit
            else:
                loss = step_output

            # Normalize each accumulation window by its actual size.  The last
            # window can be shorter when iters_per_epoch is not divisible by
            # accum_grad_iters (e.g. 1000 micro-batches with accumulation=12).
            window_start = (i // accum_grad_iters) * accum_grad_iters
            window_size = min(accum_grad_iters, iters_per_epoch - window_start)
            loss_for_backward = loss / window_size
            if use_amp:
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            # Step at every full accumulation window and flush the final
            # partial window so its gradients are neither dropped nor carried
            # into the next epoch.
            batch_sample_count = len(samples.get("sample_ids", []))
            if batch_sample_count == 0:
                batch_sample_count = int(samples["input_ids"].size(0))
            accumulated_sample_count += batch_sample_count
            if (i + 1) % accum_grad_iters == 0 or (i + 1) == iters_per_epoch:
                if lr_scheduler_per_optimizer_step:
                    lr_scheduler.step(cur_epoch=lr_epoch, cur_step=optimizer_step_index)
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                if on_optimizer_step is not None:
                    # Include every microbatch in this optimizer update. This
                    # also makes sample based checkpoints accurate under
                    # gradient accumulation and for a short final batch.
                    on_optimizer_step(accumulated_sample_count)
                accumulated_sample_count = 0
                optimizer_step_index += 1

            metric_logger.update(loss=loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])
            if isinstance(step_output, dict):
                for loss_name in (
                    "lm_loss",
                    "answer_loss",
                    "cot_loss",
                    "lcon_loss",
                    "uni_loss",
                    "rel_loss",
                    "ent_loss",
                    "gate_loss",
                ):
                    if loss_name in step_output:
                        metric_logger.update(
                            **{loss_name: step_output[loss_name].item()}
                        )

        # gather the stats from all processes
        metric_logger.synchronize_between_processes()
        logging.info("Averaged stats: " + str(metric_logger.global_avg()))
        return {
            k: "{:.3f}".format(meter.global_avg)
            for k, meter in metric_logger.meters.items()
        }

    @staticmethod
    def save_result(result, result_dir, filename, remove_duplicate=""):
        import json

        result_file = os.path.join(
            result_dir, "%s_rank%d.json" % (filename, get_rank())
        )
        final_result_file = os.path.join(result_dir, "%s.json" % filename)

        json.dump(result, open(result_file, "w"))

        if is_dist_avail_and_initialized():
            dist.barrier()

        if is_main_process():
            logging.warning("rank %d starts merging results." % get_rank())
            # combine results from all processes
            result = []

            for rank in range(get_world_size()):
                result_file = os.path.join(
                    result_dir, "%s_rank%d.json" % (filename, rank)
                )
                res = json.load(open(result_file, "r"))
                result += res

            if remove_duplicate:
                result_new = []
                id_list = []
                for res in result:
                    if res[remove_duplicate] not in id_list:
                        id_list.append(res[remove_duplicate])
                        result_new.append(res)
                result = result_new

            json.dump(result, open(final_result_file, "w"))
            print("result file saved to %s" % final_result_file)

        return final_result_file
