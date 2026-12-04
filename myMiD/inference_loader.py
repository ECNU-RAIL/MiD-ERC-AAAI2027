from pathlib import Path
import os
from omegaconf import OmegaConf
import myMiD.models
from myMiD.common.registry import registry
from myMiD.datasets.datasets.instructerc_features import (
    InstructERCFeatureDataset,
)

ROOT = Path(__file__).resolve().parent.parent


def atomic_json(path, payload):
    import json

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    temp = str(path) + ".tmp"
    Path(temp).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temp, path)


def load_model_and_dataset(
    cfg_path,
    checkpoint,
    device,
    inference_dtype,
    base_checkpoint=None,
    annotation_path=None,
    split="test",
    context_annotation_path=None,
):
    cfg = OmegaConf.load(cfg_path)
    model_cfg = cfg.model
    dataset_cfg = cfg.datasets.instructerc_features
    dataset_cfg.split = split
    data_root = Path(os.path.expanduser(str(dataset_cfg.data_root)))
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset_cfg.data_root = str(data_root.resolve())
    feature_root = Path(os.path.expanduser(str(dataset_cfg.feature_root)))
    if not feature_root.is_absolute():
        feature_root = ROOT / feature_root
    dataset_cfg.feature_root = str(feature_root.resolve())
    dataset_cfg.annotation_path = str(
        Path(annotation_path).resolve()
        if annotation_path
        else data_root.resolve() / f"{split}.json"
    )
    if context_annotation_path:
        dataset_cfg.context_annotation_path = str(
            Path(context_annotation_path).resolve()
        )
    elif "context_annotation_path" in dataset_cfg:
        dataset_cfg.context_annotation_path = str(data_root.resolve() / f"{split}.json")
    if base_checkpoint:
        model_cfg.ckpt_2 = str(Path(base_checkpoint).resolve())
    model_cfg.ckpt_3 = str(Path(checkpoint).resolve())
    model_cfg.llm_torch_dtype = inference_dtype
    dataset = InstructERCFeatureDataset(dataset_cfg=dataset_cfg, model_cfg=model_cfg)
    model = (
        registry.get_model_class(model_cfg.arch)
        .from_config(model_cfg)
        .to(device)
        .eval()
    )
    return model, dataset
