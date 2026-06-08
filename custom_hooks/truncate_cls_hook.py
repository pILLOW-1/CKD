# 文件路径: mmdet/custom_hooks/my_hooks.py

import torch
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.registry import HOOKS


@HOOKS.register_module()
class TruncateClsBranchHook(Hook):
    def __init__(self, num_classes, head_name='bbox_head.cls_branches', label_embedding_name='dn_query_generator.label_embedding'):
        self.num_classes = num_classes
        self.head_name = head_name
        self.label_embedding_name = label_embedding_name

        # 存储原始权重
        self.backup_weights = {}

    def before_val_epoch(self, runner: Runner) -> None:
        self._truncate(runner)

    def after_val_epoch(self, runner: Runner) -> None:
        self._restore(runner)

    def before_test_epoch(self, runner: Runner) -> None:
        self._truncate(runner)

    def after_test_epoch(self, runner: Runner) -> None:
        self._restore(runner)

    def _get_attr_by_path(self, obj, attr_path):
        if hasattr(obj, 'module'):
            obj = obj.module
        for attr in attr_path.split('.'):
            obj = getattr(obj, attr)
        return obj

    def _truncate(self, runner: Runner):
        model = runner.model

        for i in range(7):  # assuming 7 decoder levels
            head_path = f'{self.head_name}.{i}'
            fc_cls = self._get_attr_by_path(model, head_path)

            # 备份
            self.backup_weights[f'{head_path}.weight'] = fc_cls.weight.data.clone()
            self.backup_weights[f'{head_path}.bias'] = fc_cls.bias.data.clone()

            # 截断
            print(f'[Truncate] Truncating {head_path}: {fc_cls.weight.shape[0]} -> {self.num_classes}')
            fc_cls.weight = torch.nn.Parameter(fc_cls.weight[:self.num_classes].clone())
            fc_cls.bias = torch.nn.Parameter(fc_cls.bias[:self.num_classes].clone())

        if self.label_embedding_name:
            label_embedding = self._get_attr_by_path(model, self.label_embedding_name)
            self.backup_weights[f'{self.label_embedding_name}.weight'] = label_embedding.weight.data.clone()

            print(f'[Truncate] Truncating {self.label_embedding_name}: {label_embedding.weight.shape[0]} -> {self.num_classes}')
            label_embedding.weight = torch.nn.Parameter(label_embedding.weight[:self.num_classes].clone())

    def _restore(self, runner: Runner):
        model = runner.model

        for i in range(7):
            head_path = f'{self.head_name}.{i}'
            fc_cls = self._get_attr_by_path(model, head_path)

            # 恢复
            orig_weight = self.backup_weights.get(f'{head_path}.weight')
            orig_bias = self.backup_weights.get(f'{head_path}.bias')

            if orig_weight is not None:
                print(f'[Truncate] Restoring {head_path} to original shape {orig_weight.shape[0]}')
                fc_cls.weight = torch.nn.Parameter(orig_weight.clone())
                fc_cls.bias = torch.nn.Parameter(orig_bias.clone())

        if self.label_embedding_name:
            label_embedding = self._get_attr_by_path(model, self.label_embedding_name)
            orig_weight = self.backup_weights.get(f'{self.label_embedding_name}.weight')
            if orig_weight is not None:
                print(f'[Truncate] Restoring {self.label_embedding_name} to original shape {orig_weight.shape[0]}')
                label_embedding.weight = torch.nn.Parameter(orig_weight.clone())
