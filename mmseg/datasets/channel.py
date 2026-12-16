from .builder import DATASETS
from .custom import CustomDataset

@DATASETS.register_module()
class ChannelDataset(CustomDataset):
    """Channel dataset.
    In segmentation map annotation for Channel, 0 stands for background, 1 stands for channel.
    """
    CLASSES = ('background', 'channel')
    PALETTE = [[0, 0, 0], [255, 0, 0]]

    def __init__(self, **kwargs):
        super(ChannelDataset, self).__init__(
            img_suffix='.tif',    
            seg_map_suffix='.png',
            reduce_zero_label=False, 
            **kwargs)