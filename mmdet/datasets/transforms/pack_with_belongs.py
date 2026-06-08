import numpy as np
from mmdet.datasets.transforms import PackDetInputs
from mmdet.registry import TRANSFORMS

@TRANSFORMS.register_module()
class PackDetInputsWithBelongs(PackDetInputs):

    def transform(self, results):
        # 先跑 MMDet 默认 pack 操作
        packed = super().transform(results)
        data_sample = packed['data_samples']

        if 'gt_belongs' not in results:
            return packed

        belongs = results['gt_belongs']

        # 对齐 MMDet 的 valid_idx，避免长度不一致
        if 'gt_ignore_flags' in results:
            valid_idx = np.where(results['gt_ignore_flags'] == 0)[0]
            belongs = belongs[valid_idx]  # ← 必须同步过滤

        # 写入 gt_instances
        gt_instances = data_sample.gt_instances
        belongs = gt_instances.bboxes.new_tensor(belongs)
        gt_instances.belongs = belongs

        return packed
