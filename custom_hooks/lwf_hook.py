import torch
import torch.nn.functional as F
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
import copy
from mmengine.runner import load_checkpoint

@HOOKS.register_module()
class LwFHook(Hook):
    def __init__(self, ckpt_path, num_old_classes, det_classes, lambda_distill=1.0, temperature=2.0):
        self.ckpt_path = ckpt_path
        self.num_old_classes = num_old_classes
        self.lambda_distill = lambda_distill
        self.temperature = temperature
        self.det_classes = det_classes

    def before_train(self, runner):

        if self.num_old_classes > 0:
            # 💾 加载旧模型作为 teacher（只 forward，不训练）
            teacher_cfg = copy.deepcopy(runner.cfg)
            teacher_cfg.model.bbox_head.num_classes = self.num_old_classes
            teacher = runner.build_model(teacher_cfg.model)
            load_checkpoint(teacher, self.ckpt_path, 'cpu')
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            device = next(runner.model.module.parameters()).device
            teacher = teacher.to(device)

            self.teacher = teacher
            runner.model.module.bbox_head.num_old_classes = self.num_old_classes
            runner.model.module.bbox_head.lambda_distill = self.lambda_distill
            runner.model.module.bbox_head.temperature = self.temperature
            self.teacher.bbox_head.det_classes = self.num_old_classes


            print(f'[LWF HOOK]: loading teacher {self.ckpt_path}')
        
        runner.model.module.bbox_head.det_classes = self.det_classes
    
    def before_train_iter(self, runner, batch_idx, data_batch):

        # Compute teacher logits
        with torch.no_grad():
            # Preprocess batch for teacher
            processed = self.teacher.data_preprocessor(data_batch, training=False)
            inputs, data_samples = processed['inputs'], processed['data_samples']
            # Forward in predict mode
            teacher_out = self.teacher(inputs, data_samples, mode='predict')
            runner.model.module.bbox_head.teacher_cls_logits = self.teacher.bbox_head.cls_logits
            runner.model.module.bbox_head.teacher_reg_logits = self.teacher.bbox_head.reg_logits
            runner.model.module.bbox_head.teacher_all_cls_logits = self.teacher.bbox_head.all_cls_logits
            runner.model.module.bbox_head.teacher_all_reg_logits = self.teacher.bbox_head.all_reg_logits
