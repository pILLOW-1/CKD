import torch
import torch.nn.functional as F
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
import copy
from mmengine.runner import load_checkpoint
from transformers import BlipProcessor, BlipForConditionalGeneration  
from torchvision.transforms.functional import to_pil_image
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
from segment_anything.utils.transforms import ResizeLongestSide
import numpy as np
import sys
import pdb
import cv2
from transformers import AutoProcessor, AutoModelForVision2Seq  
import re
import json
import os

def extract_phrases_from_kosmos_caption(caption: str) -> str:
    phrases = re.findall(r"<phrase>(.*?)</phrase>", caption)
    return ','.join(phrases).strip()

@HOOKS.register_module()
class DKDHook(Hook):
    def __init__(self, ckpt_path, num_old_classes, det_classes, out_preds=None, prev_num_classes=None, external_teacher_ckpt_path=None, topk=10, use_caption=False, caption_cache_dir='./caption_cache'):
        self.ckpt_path = ckpt_path
        self.external_teacher_ckpt_path = external_teacher_ckpt_path
        self.num_old_classes = num_old_classes
        self.det_classes = det_classes
        self.topk = topk
        self.use_caption = use_caption
        self.caption_cache_dir = caption_cache_dir
        self.prev_num_classes = prev_num_classes if num_old_classes > 0 else None
        self.out_preds = out_preds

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

            print(f'[DKD HOOK]: loading teacher {self.ckpt_path}')

        runner.model.module.bbox_head.det_classes = self.det_classes

    
    def before_train_iter(self, runner, batch_idx, data_batch):

        if self.num_old_classes > 0:
            # Compute old teacher logits
            with torch.no_grad():
                # Preprocess batch for teacher
                processed = self.teacher.data_preprocessor(data_batch, training=False)
                inputs, data_samples = processed['inputs'], processed['data_samples']
                # Forward in predict mode
                teacher_out = self.teacher(inputs, data_samples, mode='predict')

                runner.model.module.bbox_head.teacher_preds = teacher_out
                runner.model.module.bbox_head.teacher_cls_logits = self.teacher.bbox_head.cls_logits
                runner.model.module.bbox_head.teacher_reg_logits = self.teacher.bbox_head.reg_logits
                