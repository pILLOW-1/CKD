# 文件路径: mmdet/custom_hooks/my_hooks.py

import torch
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.registry import HOOKS
# from mmdet.apis import MMDistributedDataParallel
# from torch.nn.parallel import DistributedDataParallel

@HOOKS.register_module()
class LoadPartialClsHook(Hook):
    def __init__(self, num_old_classes, frozen=False, label_embedding_name='dn_query_generator.label_embedding'):
        self.num_old_classes = num_old_classes
        self.frozen = frozen
        self.label_embedding_name = label_embedding_name

    def after_load_checkpoint(self, runner: Runner, checkpoint: dict) -> None:
        model = runner.model
        state_dict = checkpoint['state_dict']

        # 获取分类头
        def get_attr_by_path(obj, attr_path):
            # 兼容分布式包装器
            #if isinstance(obj, (MMDistributedDataParallel, DistributedDataParallel)):
            # 在访问 bbox_head 前解除包装
            if hasattr(obj, 'module'):
                real_model = obj.module  # 分布式训练时
            else:
                real_model = obj         # 单卡训练时
            for attr in attr_path.split('.'):
                real_model = getattr(real_model, attr)
            return real_model
        
        # label_embedding
        label_embedding_name = self.label_embedding_name
        label_embedding = get_attr_by_path(model, label_embedding_name)
        old_weight = state_dict.get(f'{label_embedding_name}.weight', None)

        if old_weight is None:
            print(f'[Hook] Warning: Could not find {label_embedding_name} in checkpoint.')
            return

        num_loaded = self.num_old_classes
        print(f'[Hook] Loading first {num_loaded} classes from {label_embedding_name}.')

        label_embedding.weight.data[:num_loaded] = old_weight[:num_loaded]
        label_embedding.weight.requires_grad = True

        if self.frozen:
            # 屏蔽梯度（冻结）
            def freeze_partial_grad(grad):
                frozen = torch.zeros_like(grad[:num_loaded])
                return torch.cat([frozen, grad[num_loaded:]], dim=0)

            label_embedding.weight.register_hook(freeze_partial_grad)

            print(f'[Hook] Successfully loaded weights and registered freeze hook for first {num_loaded} classes for label embedding.')
        

