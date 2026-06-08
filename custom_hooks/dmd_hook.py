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


@HOOKS.register_module()
class DMDHook(Hook):
    def __init__(self, ckpt_path, num_old_classes, det_classes, prev_num_classes=None):
        self.ckpt_path = ckpt_path
        self.num_old_classes = num_old_classes
        
        self.det_classes = det_classes
        self.prev_num_classes = prev_num_classes if num_old_classes > 0 else None

    def before_train(self, runner):

        self.device = next(runner.model.module.parameters()).device

        if self.num_old_classes > 0:
            # 💾 加载旧模型作为 teacher（只 forward，不训练）
            teacher_cfg = copy.deepcopy(runner.cfg)
            #teacher_cfg.model.bbox_head.num_classes = self.num_old_classes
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

            print(f'[DMD HOOK]: loading teacher {self.ckpt_path}')

        runner.model.module.bbox_head.det_classes = self.det_classes

    
    def before_train_iter(self, runner, batch_idx, data_batch):

        if self.num_old_classes > 0:
            # Compute old teacher logits
            with torch.no_grad():
                self.teacher.bbox_head.pos_label_list = []
                self.teacher.bbox_head.pos_score_list = []
                self.teacher.bbox_head.pos_bbox_list = []
                self.teacher.bbox_head.pos_inds_list = []
                # Preprocess batch for teacher
                processed = self.teacher.data_preprocessor(data_batch, training=False)
                inputs, data_samples = processed['inputs'], processed['data_samples']
                # Forward in predict mode
                teacher_out = self.teacher(inputs, data_samples, mode='predict')

                runner.model.module.bbox_head.teacher_semantic_queries = self.teacher.bbox_head.semantic_queries # teacher high-level semantic Q
                runner.model.module.bbox_head.teacher_img_backbone_feats = self.teacher.bbox_head.img_backbone_feats
                runner.model.module.bbox_head.teacher_pos_label_list = self.teacher.bbox_head.pos_label_list
                runner.model.module.bbox_head.teacher_pos_score_list = self.teacher.bbox_head.pos_score_list
                runner.model.module.bbox_head.teacher_pos_bbox_list = self.teacher.bbox_head.pos_bbox_list
                runner.model.module.bbox_head.teacher_pos_inds_list = self.teacher.bbox_head.pos_inds_list
                runner.model.module.bbox_head.teacher_neg_inds_list = self.teacher.bbox_head.neg_inds_list

                runner.model.module.bbox_head.teacher_cls_logits = self.teacher.bbox_head.cls_logits
                runner.model.module.bbox_head.teacher_reg_logits = self.teacher.bbox_head.reg_logits
                runner.model.module.bbox_head.teacher_all_cls_logits = self.teacher.bbox_head.all_cls_logits
                runner.model.module.bbox_head.teacher_all_reg_logits = self.teacher.bbox_head.all_reg_logits

