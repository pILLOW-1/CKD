import torch
import torch.nn.functional as F
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
import copy
from mmengine.runner import load_checkpoint
import numpy as np
import sys
import pdb
import cv2
import re
import json
import os
from mmengine import ConfigDict


@HOOKS.register_module()
class DyQHook(Hook):
    def __init__(self, ckpt_path, num_old_classes, det_classes, teacher_is_base,  query_save_path, prev_num_classes=None):
        self.ckpt_path = ckpt_path
        self.num_old_classes = num_old_classes
        self.det_classes = det_classes
        self.teacher_is_base = teacher_is_base
        self.query_save_path = query_save_path
        self.prev_num_classes = prev_num_classes if num_old_classes > 0 else None

    def before_train(self, runner):

        self.device = next(runner.model.module.parameters()).device

        if self.num_old_classes > 0:
            # 💾 加载旧模型作为 teacher（只 forward，不训练）
            teacher_cfg = copy.deepcopy(runner.cfg)
            if self.teacher_is_base:
                teacher_cfg.model.type = 'DINO'
                teacher_cfg.model.pop('old_phases')
                teacher_cfg.model.bbox_head.pop('old_phases')
                teacher_cfg.model.bbox_head.pop('class_nums')
                teacher_cfg.model.bbox_head.type = 'CONDINOHead'
            else:
                teacher_cfg.model.old_phases -= 1
                teacher_cfg.model.bbox_head.old_phases -= 1
                teacher_cfg.model.bbox_head.class_nums = teacher_cfg.model.bbox_head.class_nums[:-1]
            teacher_cfg.model.bbox_head.mode = 'general'
            teacher_cfg.model.bbox_head.num_classes = self.prev_num_classes
            teacher = runner.build_model(teacher_cfg.model)
            load_checkpoint(teacher, self.ckpt_path, 'cpu')
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            device = next(runner.model.module.parameters()).device
            teacher = teacher.to(device)

            self.teacher = teacher
            self.teacher.bbox_head.det_classes = self.num_old_classes
            runner.model.module.bbox_head.num_old_classes = self.num_old_classes
            runner.model.module.bbox_head.mode = 'general'

            print(f'[DyQ HOOK]: loading teacher {self.ckpt_path}')

        runner.model.module.bbox_head.det_classes = self.det_classes
    
    def before_train_iter(self, runner, batch_idx, data_batch):

        if self.num_old_classes > 0:
            # Compute old teacher logits
            with torch.no_grad():
                self.teacher.bbox_head.pos_label_list = []
                self.teacher.bbox_head.pos_bbox_list = []
                self.teacher.bbox_head.pos_inds_list = []
                # Preprocess batch for teacher
                processed = self.teacher.data_preprocessor(data_batch, training=False)
                inputs, data_samples = processed['inputs'], processed['data_samples']
                # Forward in predict mode
                teacher_out = self.teacher(inputs, data_samples, mode='predict')

                if self.teacher_is_base:
                    runner.model.module.bbox_head.teacher_cls_logits = [self.teacher.bbox_head.cls_logits]
                    runner.model.module.bbox_head.teacher_reg_logits = [self.teacher.bbox_head.reg_logits]
                else:
                    runner.model.module.bbox_head.teacher_cls_logits = self.teacher.bbox_head.total_cls_logits
                    runner.model.module.bbox_head.teacher_reg_logits = self.teacher.bbox_head.total_reg_logits
    
    def after_train_epoch(self, runner):
        torch.save(
            {
                'query_embeddings': [x.cpu() for x in runner.model.module.query_embeddings]
            },
            self.query_save_path
        )



                

