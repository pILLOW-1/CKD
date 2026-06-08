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
class RecallHook(Hook):
    def __init__(self, num_old_classes, old_label):
        self.num_old_classes = num_old_classes
        self.old_label = None
        if old_label:
            with open(old_label, 'r') as f:
                self.old_label = json.load(f)
            
            # 假设 coco['categories'] 是你加载的 categories 列表
            coco_categories = self.old_label['categories']

            # 从前 num_old_classes 个 category dict 中，提取它们的真实 category_ids
            all_categories = coco_categories
            actual_ids = [c['id'] for c in all_categories]

            # 创建映射：因为category_id不是连续的
            # catid2label: 实际 category_id →  label
            self.catid2label = {cid:idx for idx, cid in enumerate(actual_ids)}

    def before_train(self, runner):

        self.device = next(runner.model.module.parameters()).device

        # 预处理 label 方便索引：img_id -> [annotations]
        if self.old_label is not None and 'annotations' in self.old_label:
            self.imgid2ann = {}
            for ann in self.old_label['annotations']:
                img_id = ann['image_id']
                if img_id not in self.imgid2ann:
                    self.imgid2ann[img_id] = []
                self.imgid2ann[img_id].append(ann)
        else:
            self.imgid2ann = {}
    
    def before_train_iter(self, runner, batch_idx, data_batch):
        
        # ==============================
        #  提取 大模型旧类 box 坐标
        # ==============================
        old_boxes_batch = []

        if self.old_label is not None and hasattr(self, 'imgid2ann'):
            for sample in data_batch['data_samples']:
                img_meta = sample.metainfo
                img_id = img_meta.get('img_id', None)

                anns = self.imgid2ann[img_id]
                old_boxes = []
                old_labels = []
                for ann in anns:
                    label = self.catid2label[ann['category_id']]
                    if hasattr(ann, "belongs") and ann["belongs"] == 'yes' and  label < self.num_old_classes:  # old 条件
                        x, y, w, h = ann['bbox']
                        old_boxes.append([x, y, x + w, y + h])
                        old_labels.append(label) # 

                if len(old_boxes) > 0:
                    old_boxes = torch.tensor(old_boxes, dtype=torch.float32, device=self.device)
                    old_labels = torch.tensor(old_labels, dtype=torch.long, device=self.device)
                else:
                    old_boxes = torch.empty((0, 4), device=self.device)

                old_boxes_batch.append([old_boxes, old_labels])

        # 把 old boxes / labels 存进当前模型
        runner.model.module.bbox_head.old_boxes_batch = old_boxes_batch

