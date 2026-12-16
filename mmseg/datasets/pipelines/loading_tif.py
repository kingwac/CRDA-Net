import os.path as osp
import numpy as np
import tifffile

from ..builder import PIPELINES


@PIPELINES.register_module()
class LoadTiffImageFromFile(object):

    def __init__(self, to_float32=True):
        self.to_float32 = to_float32

    def __call__(self, results):
        if results.get('img_prefix') is not None:
            filename = osp.join(results['img_prefix'],
                                results['img_info']['filename'])
        else:
            filename = results['img_info']['filename']

        img = tifffile.imread(filename)

        if img.ndim == 2:
            img = img[..., None]

        if img.ndim == 3 and img.shape[0] in [1, 3] and img.shape[-1] not in [1, 3]:
            img = np.transpose(img, (1, 2, 0))

        if self.to_float32:
            img = img.astype(np.float32)

        img = np.ascontiguousarray(img)

        results['filename'] = filename
        results['ori_filename'] = results['img_info']['filename']
        results['img'] = img
        results['img_shape'] = img.shape
        results['ori_shape'] = img.shape
        results['pad_shape'] = img.shape
        results['scale_factor'] = 1.0

        num_channels = 1 if img.ndim < 3 else img.shape[2]
        results['img_norm_cfg'] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False)

        results['img_fields'] = ['img']
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(to_float32={self.to_float32})'
