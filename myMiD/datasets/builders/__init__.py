from myMiD.common.registry import registry
from myMiD.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from myMiD.datasets.datasets.instructerc_features import (
    InstructERCFeatureDataset,
)


@registry.register_builder("instructerc_features")
class InstructERCFeatureBuilder(BaseDatasetBuilder):
    def build_datasets(self):
        return {
            "train": InstructERCFeatureDataset(
                dataset_cfg=self.dataset_cfg, model_cfg=self.model_cfg
            )
        }
