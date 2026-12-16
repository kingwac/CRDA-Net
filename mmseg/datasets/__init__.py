# Obtained from: https://github.com/open-mmlab/mmsegmentation/tree/v0.16.0

from .builder import DATASETS, PIPELINES, build_dataloader, build_dataset
from .custom import CustomDataset
from .dataset_wrappers import ConcatDataset, RepeatDataset
from .uda_dataset import UDADataset

from .channel import ChannelDataset

__all__ = [
    'CustomDataset',
    'build_dataloader',
    'ConcatDataset',
    'RepeatDataset',
    'DATASETS',
    'build_dataset',
    'PIPELINES',
    'UDADataset',

    'ChannelDataset',

]
