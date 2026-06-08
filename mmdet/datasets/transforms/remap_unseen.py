from mmdet.registry import TRANSFORMS

@TRANSFORMS.register_module()
class RemapUnseen(object):
    def __init__(self, det_classes):
        self.det_classes = det_classes  # 这里设 50

    def __call__(self, results):
        labels = results['gt_bboxes_labels']
        # 将 >=det_classes 的标签置为 -1（ignore）
        labels[labels >= self.det_classes] = -1
        results['gt_bboxes_labels'] = labels
        return results