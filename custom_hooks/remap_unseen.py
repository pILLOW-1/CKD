# mmdet/datasets/pipelines/remap_unseen.py
from mmdet.registry import TRANSFORMS
import pdb

@TRANSFORMS.register_module()
class RemapUnseen(object):
    """把 unseen 类别的 label 改为 255，保留 bbox"""
    def __init__(self, unseen_ids):
        # unseen_ids: e.g. [80,81,...,80+k-1]
        self.unseen_ids = set(unseen_ids)

    def __call__(self, results):
        pdb.set_trace()
        if 'gt_bboxes_labels' in results:
            labels = results['gt_bboxes_labels']
            for i, lab in enumerate(labels):
                if int(lab) in self.unseen_ids:
                    labels[i] = 255   
                pdb.set_trace()
            results['gt_bboxes_labels'] = labels
        return results
