class BaseDatasetBuilder:
    """Base for precomputed-feature dataset builders."""

    def __init__(self, dataset_cfg=None, model_cfg=None):
        self.dataset_cfg = dataset_cfg
        self.model_cfg = model_cfg
