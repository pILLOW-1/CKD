# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Tuple

import torch
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.structures.bbox import (bbox_cxcywh_to_xyxy, bbox_overlaps,
                                   bbox_xyxy_to_cxcywh)
from mmdet.utils import InstanceList, OptInstanceList, reduce_mean
from ..losses import QualityFocalLoss
from ..utils import multi_apply
from .deformable_detr_head import DeformableDETRHead
import torch.nn.functional as F

from mmengine.structures import InstanceData
from torchvision.ops import box_iou, roi_align

import torch.nn as nn
from collections import defaultdict
import pdb
from ..layers import inverse_sigmoid
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import geomloss
import math


@MODELS.register_module()
class DINOHead(DeformableDETRHead):
    r"""Head of the DINO: DETR with Improved DeNoising Anchor Boxes
    for End-to-End Object Detection

    Code is modified from the `official github repo
    <https://github.com/IDEA-Research/DINO>`_.

    More details can be found in the `paper
    <https://arxiv.org/abs/2203.03605>`_ .
    """

    def loss(self, hidden_states: Tensor, references: List[Tensor],
             enc_outputs_class: Tensor, enc_outputs_coord: Tensor,
             batch_data_samples: SampleList, dn_meta: Dict[str, int]) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the queries of the upstream network.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, bs, num_queries_total,
                dim), where `num_queries_total` is the sum of
                `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries_total, 4) and each `inter_reference` has shape
                (bs, num_queries, 4) with the last dimension arranged as
                (cx, cy, w, h).
            enc_outputs_class (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_outputs_coord (Tensor): The proposal generate from the
                encode feature map, has shape (bs, num_feat_points, 4) with the
                last dimension arranged as (cx, cy, w, h).
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            dict: A dictionary of loss components.
        """
        batch_gt_instances = []
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)

        outs = self(hidden_states, references)



        loss_inputs = outs + (enc_outputs_class, enc_outputs_coord,
                              batch_gt_instances, batch_img_metas, dn_meta)
        
        losses = self.loss_by_feat(*loss_inputs)

        return losses

    def loss_by_feat(
        self,
        all_layers_cls_scores: Tensor,
        all_layers_bbox_preds: Tensor,
        enc_cls_scores: Tensor,
        enc_bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        dn_meta: Dict[str, int],
        batch_gt_instances_ignore: OptInstanceList = None
    ) -> Dict[str, Tensor]:
        """Loss function.

        Args:
            all_layers_cls_scores (Tensor): Classification scores of all
                decoder layers, has shape (num_decoder_layers, bs,
                num_queries_total, cls_out_channels), where
                `num_queries_total` is the sum of `num_denoising_queries`
                and `num_matching_queries`.
            all_layers_bbox_preds (Tensor): Regression outputs of all decoder
                layers. Each is a 4D-tensor with normalized coordinate format
                (cx, cy, w, h) and has shape (num_decoder_layers, bs,
                num_queries_total, 4).
            enc_cls_scores (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_bbox_preds (Tensor): The proposal generate from the encode
                feature map, has shape (bs, num_feat_points, 4) with the last
                dimension arranged as (cx, cy, w, h).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            dn_meta (Dict[str, int]): The dictionary saves information about
                group collation, including 'num_denoising_queries' and
                'num_denoising_groups'. It will be used for split outputs of
                denoising and matching parts and loss calculation.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        # extract denoising and matching part of outputs
        (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
         all_layers_denoising_cls_scores, all_layers_denoising_bbox_preds) = \
            self.split_outputs(
                all_layers_cls_scores, all_layers_bbox_preds, dn_meta)

        loss_dict = super(DeformableDETRHead, self).loss_by_feat(
            all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
            batch_gt_instances, batch_img_metas, batch_gt_instances_ignore)
        # NOTE DETRHead.loss_by_feat but not DeformableDETRHead.loss_by_feat
        # is called, because the encoder loss calculations are different
        # between DINO and DeformableDETR.

        # loss of proposal generated from encode feature map.
        if enc_cls_scores is not None:
            # NOTE The enc_loss calculation of the DINO is
            # different from that of Deformable DETR.
            enc_loss_cls, enc_losses_bbox, enc_losses_iou = \
                self.loss_by_feat_single(
                    enc_cls_scores, enc_bbox_preds,
                    batch_gt_instances=batch_gt_instances,
                    batch_img_metas=batch_img_metas)
            loss_dict['enc_loss_cls'] = enc_loss_cls
            loss_dict['enc_loss_bbox'] = enc_losses_bbox
            loss_dict['enc_loss_iou'] = enc_losses_iou

        if all_layers_denoising_cls_scores is not None:
            # calculate denoising loss from all decoder layers
            dn_losses_cls, dn_losses_bbox, dn_losses_iou = self.loss_dn(
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds,
                batch_gt_instances=batch_gt_instances,
                batch_img_metas=batch_img_metas,
                dn_meta=dn_meta)
            # collate denoising loss
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            loss_dict['dn_loss_iou'] = dn_losses_iou[-1]
            for num_dec_layer, (loss_cls_i, loss_bbox_i, loss_iou_i) in \
                    enumerate(zip(dn_losses_cls[:-1], dn_losses_bbox[:-1],
                                  dn_losses_iou[:-1])):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                loss_dict[f'd{num_dec_layer}.dn_loss_iou'] = loss_iou_i
        
        
        return loss_dict

    def loss_dn(self, all_layers_denoising_cls_scores: Tensor,
                all_layers_denoising_bbox_preds: Tensor,
                batch_gt_instances: InstanceList, batch_img_metas: List[dict],
                dn_meta: Dict[str, int]) -> Tuple[List[Tensor]]:
        """Calculate denoising loss.

        Args:
            all_layers_denoising_cls_scores (Tensor): Classification scores of
                all decoder layers in denoising part, has shape (
                num_decoder_layers, bs, num_denoising_queries,
                cls_out_channels).
            all_layers_denoising_bbox_preds (Tensor): Regression outputs of all
                decoder layers in denoising part. Each is a 4D-tensor with
                normalized coordinate format (cx, cy, w, h) and has shape
                (num_decoder_layers, bs, num_denoising_queries, 4).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            Tuple[List[Tensor]]: The loss_dn_cls, loss_dn_bbox, and loss_dn_iou
            of each decoder layers.
        """
        return multi_apply(
            self._loss_dn_single,
            all_layers_denoising_cls_scores,
            all_layers_denoising_bbox_preds,
            batch_gt_instances=batch_gt_instances,
            batch_img_metas=batch_img_metas,
            dn_meta=dn_meta)

    def _loss_dn_single(self, dn_cls_scores: Tensor, dn_bbox_preds: Tensor,
                        batch_gt_instances: InstanceList,
                        batch_img_metas: List[dict],
                        dn_meta: Dict[str, int]) -> Tuple[Tensor]:
        """Denoising loss for outputs from a single decoder layer.

        Args:
            dn_cls_scores (Tensor): Classification scores of a single decoder
                layer in denoising part, has shape (bs, num_denoising_queries,
                cls_out_channels).
            dn_bbox_preds (Tensor): Regression outputs of a single decoder
                layer in denoising part. Each is a 4D-tensor with normalized
                coordinate format (cx, cy, w, h) and has shape
                (bs, num_denoising_queries, 4).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            Tuple[Tensor]: A tuple including `loss_cls`, `loss_box` and
            `loss_iou`.
        """
        cls_reg_targets = self.get_dn_targets(batch_gt_instances,
                                              batch_img_metas, dn_meta)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        # classification loss
        cls_scores = dn_cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = \
            num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)

        if len(cls_scores) > 0:
            if isinstance(self.loss_cls, QualityFocalLoss):
                bg_class_ind = self.num_classes
                pos_inds = ((labels >= 0)
                            & (labels < bg_class_ind)).nonzero().squeeze(1)
                scores = label_weights.new_zeros(labels.shape)
                pos_bbox_targets = bbox_targets[pos_inds]
                pos_decode_bbox_targets = bbox_cxcywh_to_xyxy(pos_bbox_targets)
                pos_bbox_pred = dn_bbox_preds.reshape(-1, 4)[pos_inds]
                pos_decode_bbox_pred = bbox_cxcywh_to_xyxy(pos_bbox_pred)
                scores[pos_inds] = bbox_overlaps(
                    pos_decode_bbox_pred.detach(),
                    pos_decode_bbox_targets,
                    is_aligned=True)
                loss_cls = self.loss_cls(
                    cls_scores, (labels, scores),
                    weight=label_weights,
                    avg_factor=cls_avg_factor)
            else:
                #pdb.set_trace()
                # keep = labels <= self.det_classes
                # cls_scores = cls_scores[keep]
                # labels = labels[keep]
                # label_weights = label_weights[keep]
                loss_cls = self.loss_cls(
                    cls_scores,
                    labels,
                    label_weights,
                    avg_factor=cls_avg_factor)
        else:
            loss_cls = torch.zeros(
                1, dtype=cls_scores.dtype, device=cls_scores.device)

        # Compute the average number of gt boxes across all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # construct factors used for rescale bboxes
        factors = []
        for img_meta, bbox_pred in zip(batch_img_metas, dn_bbox_preds):
            img_h, img_w = img_meta['img_shape']
            factor = bbox_pred.new_tensor([img_w, img_h, img_w,
                                           img_h]).unsqueeze(0).repeat(
                                               bbox_pred.size(0), 1)
            factors.append(factor)
        factors = torch.cat(factors)

        # DETR regress the relative position of boxes (cxcywh) in the image,
        # thus the learning target is normalized by the image size. So here
        # we need to re-scale them for calculating IoU loss
        bbox_preds = dn_bbox_preds.reshape(-1, 4)
        bboxes = bbox_cxcywh_to_xyxy(bbox_preds) * factors
        bboxes_gt = bbox_cxcywh_to_xyxy(bbox_targets) * factors

        # regression IoU loss, defaultly GIoU loss
        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)

        # regression L1 loss
        loss_bbox = self.loss_bbox(
            bbox_preds, bbox_targets, bbox_weights, avg_factor=num_total_pos)
        return loss_cls, loss_bbox, loss_iou

    def get_dn_targets(self, batch_gt_instances: InstanceList,
                       batch_img_metas: dict, dn_meta: Dict[str,
                                                            int]) -> tuple:
        """Get targets in denoising part for a batch of images.

        Args:
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            tuple: a tuple containing the following targets.

            - labels_list (list[Tensor]): Labels for all images.
            - label_weights_list (list[Tensor]): Label weights for all images.
            - bbox_targets_list (list[Tensor]): BBox targets for all images.
            - bbox_weights_list (list[Tensor]): BBox weights for all images.
            - num_total_pos (int): Number of positive samples in all images.
            - num_total_neg (int): Number of negative samples in all images.
        """
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         pos_inds_list, neg_inds_list) = multi_apply(
             self._get_dn_targets_single,
             batch_gt_instances,
             batch_img_metas,
             dn_meta=dn_meta)
        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, bbox_targets_list,
                bbox_weights_list, num_total_pos, num_total_neg)

    def _get_dn_targets_single(self, gt_instances: InstanceData,
                               img_meta: dict, dn_meta: Dict[str,
                                                             int]) -> tuple:
        """Get targets in denoising part for one image.

        Args:
            gt_instances (:obj:`InstanceData`): Ground truth of instance
                annotations. It should includes ``bboxes`` and ``labels``
                attributes.
            img_meta (dict): Meta information for one image.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            tuple[Tensor]: a tuple containing the following for one image.

            - labels (Tensor): Labels of each image.
            - label_weights (Tensor]): Label weights of each image.
            - bbox_targets (Tensor): BBox targets of each image.
            - bbox_weights (Tensor): BBox weights of each image.
            - pos_inds (Tensor): Sampled positive indices for each image.
            - neg_inds (Tensor): Sampled negative indices for each image.
        """
        gt_bboxes = gt_instances.bboxes
        gt_labels = gt_instances.labels

        # keep = gt_labels < self.det_classes
        # gt_bboxes = gt_bboxes[keep]
        # gt_labels = gt_labels[keep]
        
        num_groups = dn_meta['num_denoising_groups']
        num_denoising_queries = dn_meta['num_denoising_queries']
        num_queries_each_group = int(num_denoising_queries / num_groups)
        device = gt_bboxes.device

        if len(gt_labels) > 0:
            t = torch.arange(len(gt_labels), dtype=torch.long, device=device)
            t = t.unsqueeze(0).repeat(num_groups, 1)
            pos_assigned_gt_inds = t.flatten()
            pos_inds = torch.arange(
                num_groups, dtype=torch.long, device=device)
            pos_inds = pos_inds.unsqueeze(1) * num_queries_each_group + t
            pos_inds = pos_inds.flatten()
        else:
            pos_inds = pos_assigned_gt_inds = \
                gt_bboxes.new_tensor([], dtype=torch.long)

        neg_inds = pos_inds + num_queries_each_group // 2

        # label targets
        labels = gt_bboxes.new_full((num_denoising_queries, ),
                                    self.num_classes,
                                    dtype=torch.long)
        labels[pos_inds] = gt_labels[pos_assigned_gt_inds]
        label_weights = gt_bboxes.new_ones(num_denoising_queries)

        # bbox targets
        bbox_targets = torch.zeros(num_denoising_queries, 4, device=device)
        bbox_weights = torch.zeros(num_denoising_queries, 4, device=device)
        bbox_weights[pos_inds] = 1.0
        img_h, img_w = img_meta['img_shape']

        # DETR regress the relative position of boxes (cxcywh) in the image.
        # Thus the learning target should be normalized by the image size, also
        # the box format should be converted from defaultly x1y1x2y2 to cxcywh.
        factor = gt_bboxes.new_tensor([img_w, img_h, img_w,
                                       img_h]).unsqueeze(0)
        gt_bboxes_normalized = gt_bboxes / factor
        gt_bboxes_targets = bbox_xyxy_to_cxcywh(gt_bboxes_normalized)
        bbox_targets[pos_inds] = gt_bboxes_targets.repeat([num_groups, 1])

        return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
                neg_inds)

    @staticmethod
    def split_outputs(all_layers_cls_scores: Tensor,
                      all_layers_bbox_preds: Tensor,
                      dn_meta: Dict[str, int]) -> Tuple[Tensor]:
        """Split outputs of the denoising part and the matching part.

        For the total outputs of `num_queries_total` length, the former
        `num_denoising_queries` outputs are from denoising queries, and
        the rest `num_matching_queries` ones are from matching queries,
        where `num_queries_total` is the sum of `num_denoising_queries` and
        `num_matching_queries`.

        Args:
            all_layers_cls_scores (Tensor): Classification scores of all
                decoder layers, has shape (num_decoder_layers, bs,
                num_queries_total, cls_out_channels).
            all_layers_bbox_preds (Tensor): Regression outputs of all decoder
                layers. Each is a 4D-tensor with normalized coordinate format
                (cx, cy, w, h) and has shape (num_decoder_layers, bs,
                num_queries_total, 4).
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'.

        Returns:
            Tuple[Tensor]: a tuple containing the following outputs.

            - all_layers_matching_cls_scores (Tensor): Classification scores
              of all decoder layers in matching part, has shape
              (num_decoder_layers, bs, num_matching_queries, cls_out_channels).
            - all_layers_matching_bbox_preds (Tensor): Regression outputs of
              all decoder layers in matching part. Each is a 4D-tensor with
              normalized coordinate format (cx, cy, w, h) and has shape
              (num_decoder_layers, bs, num_matching_queries, 4).
            - all_layers_denoising_cls_scores (Tensor): Classification scores
              of all decoder layers in denoising part, has shape
              (num_decoder_layers, bs, num_denoising_queries,
              cls_out_channels).
            - all_layers_denoising_bbox_preds (Tensor): Regression outputs of
              all decoder layers in denoising part. Each is a 4D-tensor with
              normalized coordinate format (cx, cy, w, h) and has shape
              (num_decoder_layers, bs, num_denoising_queries, 4).
        """
        num_denoising_queries = dn_meta['num_denoising_queries']
        if dn_meta is not None:
            all_layers_denoising_cls_scores = \
                all_layers_cls_scores[:, :, : num_denoising_queries, :]
            all_layers_denoising_bbox_preds = \
                all_layers_bbox_preds[:, :, : num_denoising_queries, :]
            all_layers_matching_cls_scores = \
                all_layers_cls_scores[:, :, num_denoising_queries:, :]
            all_layers_matching_bbox_preds = \
                all_layers_bbox_preds[:, :, num_denoising_queries:, :]
        else:
            all_layers_denoising_cls_scores = None
            all_layers_denoising_bbox_preds = None
            all_layers_matching_cls_scores = all_layers_cls_scores
            all_layers_matching_bbox_preds = all_layers_bbox_preds
        return (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds)


def l2_normalize(x, dim=-1, eps=1e-8):
    return x / (x.norm(p=2, dim=dim, keepdim=True) + eps)

def power_norm(p, T):
    p = p ** (1.0 / T)
    return p / p.sum(dim=-1, keepdim=True)

def cosine_distance_matrix(x):
    x_norm = F.normalize(x, p=2, dim=1)
    sim = x_norm @ x_norm.T
    return sim

def diffusion_embed(x, landmarks=16, sigma=1.0, n_eigs=8):
    """
    x: [C, D] 特征
    return: diffusion embedding [C, n_eigs]
    """
    C = x.size(0)
    device = x.device

    # 1. 随机采样 landmark
    idx = torch.randperm(C)[:min(landmarks, C)]
    X_land = x[idx]  # [L, D]

    # 2. 计算核矩阵 (高斯核)
    def rbf(a, b, sigma):
        a2 = (a**2).sum(1).unsqueeze(1)
        b2 = (b**2).sum(1).unsqueeze(0)
        dist2 = a2 + b2 - 2 * (a @ b.t())
        return torch.exp(-dist2 / (2 * sigma**2))

    K_LL = rbf(X_land, X_land, sigma)  # [L, L]
    K_CL = rbf(x, X_land, sigma)       # [C, L]

    # 3. 特征分解 (landmark 核)
    eigvals, eigvecs = torch.linalg.eigh(K_LL)  # [L], [L, L]
    # 取最大几个特征
    topk = min(n_eigs, eigvals.shape[0])
    eigvals = eigvals[-topk:]
    eigvecs = eigvecs[:, -topk:]

    # 4. Nyström Extension
    Phi = K_CL @ (eigvecs / torch.sqrt(eigvals + 1e-8))  # [C, topk]
    return Phi


def geodesic_loss(student_vecs, teacher_vecs, sigma=1.0, landmarks=16, n_eigs=8):
    """
    student_vecs: [C, D]
    teacher_vecs: [C, D]
    """
    # 计算 diffusion embedding
    Phi_t = diffusion_embed(teacher_vecs, sigma=sigma, landmarks=landmarks, n_eigs=n_eigs)  # [C, d']
    Phi_s = diffusion_embed(student_vecs, sigma=sigma, landmarks=landmarks, n_eigs=n_eigs)

    # 计算 pairwise diffusion distance
    def pdist(x):
        xx = (x**2).sum(1).unsqueeze(1)
        yy = xx.t()
        dist2 = xx + yy - 2 * (x @ x.t())
        return torch.sqrt(F.relu(dist2) + 1e-8)

    D_t = pdist(Phi_t)
    D_s = pdist(Phi_s)

    # Frobenius norm
    return torch.norm(D_s - D_t, p='fro') / student_vecs.size(0)

def tensor_in_list(t, tensor_list):
    for x in tensor_list:
        if torch.equal(t, x):
            return True
    return False

@MODELS.register_module()
class CONDINOHead(DINOHead):
    """

    Args:
        teacher_checkpoint (str): Path to the pretrained teacher checkpoint for old classes.
        lambda_lwf (float): Weight for the distillation loss term.
        temperature (float): Temperature for soften logits.
        num_old_classes (int): Number of old classes to preserve.
    """
    def __init__(self,
                 *args,
                 mode,
                 **kwargs):
        super().__init__(*args, **kwargs)

        # for lwf/ewc/cls_reg_distill
        self.lambda_distill = 1
        self.temperature = 2
        
        # for dkd
        self.iou_thresh = 0.7
        self.score_thresh = 0
        self.mode = mode

        if 'score_0.1' in self.mode:
            self.score_thresh = 0.1
        
        if 'score_0.2' in self.mode:
            self.score_thresh = 0.2
        
        if 'score_0.3' in self.mode:
            self.score_thresh = 0.3
        
        if 'score_0.4' in self.mode:
            self.score_thresh = 0.4
        
        if 'score_0.5' in self.mode:
            self.score_thresh = 0.5
        
        if 'score_0.6' in self.mode:
            self.score_thresh = 0.6
        
        if 'score_0.7' in self.mode:
            self.score_thresh = 0.7
        
        if 'score_0.8' in self.mode:
            self.score_thresh = 0.8
        
        # soft
        self.soft_score_thresh = 0
        
        if 'soft_score_thre_0.03' in self.mode:
            self.soft_score_thresh = 0.03
        
        if 'soft_score_thre_0.05' in self.mode:
            self.soft_score_thresh = 0.05
        
        if 'soft_score_thre_0.1' in self.mode:
            self.soft_score_thresh = 0.1
        
        if 'soft_score_thre_0.5' in self.mode:
            self.soft_score_thresh = 0.5


        #self.score_thresh = 0.2
        #self.score_thresh = 0.1
        self.topk      =  10
        

        # for recall
        self.recall_iou_thre = 0

        if 'recall_0.1' in self.mode:
            self.recall_iou_thre = 0.1
        
        if 'recall_0.2' in self.mode:
            self.recall_iou_thre = 0.2

        if 'recall_0.3' in self.mode:
            self.recall_iou_thre = 0.3
        
        if 'recall_0.4' in self.mode:
            self.recall_iou_thre = 0.4
        
        if 'recall_0.5' in self.mode:
            self.recall_iou_thre = 0.5
        
        if 'recall_0.6' in self.mode:
            self.recall_iou_thre = 0.6

        if 'recall_0.7' in self.mode:
            self.recall_iou_thre = 0.7
        
        self.recall_num_thre = 2

        self.preds = []

        #if 'dmd' in self.mode or 'soft' in self.mode:
        self.pos_inds_list = []
        self.neg_inds_list = []
        self.pos_label_list = []
        self.pos_score_list = []
        self.pos_bbox_list = []

    def knowledge_recall(self, rest_teacher_old_pseudo_bboxes, rest_teacher_old_pseudo_labels, vlm_old_boxes, recall_mode):
        """
        return bboxes, labels after recall
        """

        sm_boxes = rest_teacher_old_pseudo_bboxes
        sm_labels = rest_teacher_old_pseudo_labels

        lg_boxes, lg_labels = vlm_old_boxes  # 大模型预测
        iou_thre = self.recall_iou_thre       # e.g. 0.3
        recall_thre = self.recall_num_thre       # e.g. 2

        device = sm_boxes.device
        M = sm_boxes.size(0)
        N = lg_boxes.size(0)

        
        if recall_mode == 4:
            return lg_boxes.clone(), lg_labels.clone()

        if M == 0 or N == 0:
            return None, None, None, None, None

        # -----------------------------------
        # Step 1. 小模型匹配大模型 → S
        # -----------------------------------
        ious = box_iou(sm_boxes, lg_boxes)        # (M, N)
        max_ious, max_ids = ious.max(dim=1)       # 每个小模型框匹配最大IoU的大模型框

        S = []
        SQD = []
        for i in range(M):
            if max_ious[i] > iou_thre:   # 保留匹配成功的
                lg_idx = max_ids[i].item()
                SQD.append({
                    "idx": i,
                    "sm_box": sm_boxes[i],
                    "sm_label": sm_labels[i],
                    "lg_box": lg_boxes[lg_idx],
                    "lg_label": lg_labels[lg_idx],
                    "lg_idx": lg_idx
                })

            # 所有 IoU >= thres 的 lg idx
            matched_lg_idxs = torch.nonzero(ious[i] > iou_thre).flatten()

            for lg_idx in matched_lg_idxs:
                lg_idx = lg_idx.item()
                S.append({
                    "idx": i,
                    "sm_box": sm_boxes[i],
                    "sm_label": sm_labels[i],
                    "lg_box": lg_boxes[lg_idx],
                    "lg_label": lg_labels[lg_idx],
                    "lg_idx": lg_idx
                })
        
        if len(S) == 0:
            return None, None, None, None, None
        
        out_boxes, out_labels = [], []
        sqd_out_boxes, sqd_out_labels = [], []
        old_idx = []

        # ===================================================
        # mode 0：不 recall，直接返回匹配的小模型
        # ===================================================
        if recall_mode == 0:
            for s in S:
                out_boxes.append(s["sm_box"])       # 小模型 box
                out_labels.append(s["sm_label"])    # 小模型 label

            return torch.stack(out_boxes), torch.stack(out_labels)

        # ===================================================
        # mode 1：仅 recall 语义
        # ===================================================
        if recall_mode == 1:
            new_boxes = sm_boxes.clone()
            new_labels = sm_labels.clone()

            for s in S:
                new_labels[s["idx"]] = s["lg_label"]

            return new_boxes, new_labels

        # ===================================================
        # mode 2：粗粒度位置 recall：直接输出大模型框
        # ===================================================
        if recall_mode == 2:

            for s in S:
                #if s["lg_box"] not in out_boxes:
                if not any(torch.equal(s["lg_box"], x) for x in out_boxes):
                    out_boxes.append(s["lg_box"])
                    out_labels.append(s["lg_label"])

            out_boxes, out_labels = torch.stack(out_boxes), torch.stack(out_labels)

            for s in SQD:
                if not any(torch.equal(s["lg_box"], x) for x in sqd_out_boxes):
                    sqd_out_boxes.append(s["lg_box"])
                    sqd_out_labels.append(s["lg_label"])
                    old_idx.append(s['idx'])
            
            sqd_out_boxes, sqd_out_labels = torch.stack(sqd_out_boxes), torch.stack(sqd_out_labels)
            old_idx = torch.tensor(old_idx)

        # ===================================================
        # mode 3：细粒度 recall
        # ===================================================
        if recall_mode == 3:

            # 统计每个大模型框被匹配次数
            count = torch.zeros(N, dtype=torch.long, device=device)
            for s in S:
                count[s["lg_idx"]] += 1

            # 处理 recall 次数
            for lg_idx in range(N):
                c = count[lg_idx].item()

                if c > recall_thre and not any(torch.equal(lg_boxes[lg_idx], x) for x in out_boxes):
                    # 输出大模型框
                    out_boxes.append(lg_boxes[lg_idx])
                    out_labels.append(lg_labels[lg_idx])

            # 输出 recall==1 的小模型框
            for s in S:
                lg_idx = s["lg_idx"]
                if count[lg_idx] == 1:
                    out_boxes.append(s["sm_box"])               # 保留小模型 box
                    out_labels.append(s["lg_label"])            # 更新语义

            out_boxes, out_labels = torch.stack(out_boxes), torch.stack(out_labels)

        if len(out_boxes) > 0:
            return out_boxes, out_labels, sqd_out_boxes, sqd_out_labels, old_idx
        else:
            return None, None, None, None, None
    
    def loss(self, hidden_states: Tensor, references: List[Tensor],
             enc_outputs_class: Tensor, enc_outputs_coord: Tensor,
             batch_data_samples: SampleList, dn_meta: Dict[str, int]) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the queries of the upstream network.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, bs, num_queries_total,
                dim), where `num_queries_total` is the sum of
                `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries_total, 4) and each `inter_reference` has shape
                (bs, num_queries, 4) with the last dimension arranged as
                (cx, cy, w, h).
            enc_outputs_class (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_outputs_coord (Tensor): The proposal generate from the
                encode feature map, has shape (bs, num_feat_points, 4) with the
                last dimension arranged as (cx, cy, w, h).
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            dict: A dictionary of loss components.
        """

        if 'dmd' in self.mode or 'soft' in self.mode:
            self.pos_inds_list = []
            self.neg_inds_list = []
            self.pos_label_list = []
            self.pos_bbox_list = []

        outs = self(hidden_states, references)

        # all_cls_scores, all_bbox_preds = outs
        # student_cls_logits = all_cls_scores[-1]  # shape: [bs, num_queries, num_classes]
        # student_reg_logits = all_bbox_preds[-1]  # shape: [bs, num_queries, 4]
        
        # from VLM
        self.old_boxes_batch = []
        self.unseen_boxes_batch = []

        for i, ds in enumerate(batch_data_samples):
            # total GT
            gt = ds.gt_instances

            # vlm old
            mask_old = (gt.belongs == 1)
            gt_vlm_old = gt[mask_old]
            self.old_boxes_batch.append([gt_vlm_old.bboxes, gt_vlm_old.labels])

            # vlm unseen
            mask_unseen = (gt.belongs == 2)
            gt_vlm_unseen = gt[mask_unseen]
            self.unseen_boxes_batch.append([gt_vlm_unseen.bboxes, gt_vlm_unseen.labels])

            #pdb.set_trace()
        
        if 'dkd' in self.mode or 'recall' in self.mode:
            all_cls_scores, all_bbox_preds = outs
            self.cls_logits = all_cls_scores[-1]  # shape: [bs, num_queries, num_classes]

            # 3) 构造 distill_instances：对每张图合并 new-GT + old-pseudo
            batch_distill = []
            batch_img_metas = []
            batch_gt_instances = []
            batch_gt_recall_instances = []

            teacher_old_boxes = []
            teacher_old_labels = []
            old_idx = []

            recall_old_boxes = []
            recall_old_labels = []
            recall_sqd_old_boxes = []
            recall_sqd_old_labels = []
            recall_sqd_old_idx = []
            low_quality_old_idx = []

            for i, ds in enumerate(batch_data_samples):
                batch_img_metas.append(ds.metainfo)

                h, w = ds.metainfo['img_shape'][:2]  # 高、宽
                # new GT
                gt = ds.gt_instances

                # mask: 只保留 belongs == 0 的 GT
                mask = ((gt.belongs == 0) | (gt.belongs == 1))  & (gt.labels < self.num_classes)
                mask_test = (gt.belongs == 0) #| (gt.belongs == 1)

                if 'recall' in self.mode:
                    batch_gt_instances.append(gt[mask])
                else:
                    batch_gt_instances.append(gt[mask_test])
                
                #batch_gt_instances.append(gt[mask])

                # 过滤后的 Instances

                gt_bboxes = gt[mask_test].bboxes              # (M,4) xyxy
                gt_labels = gt[mask_test].labels              # (M,)

                # old teacher

                # teacher logits 直接做筛选
                logits = self.teacher_cls_logits[i]            # (N, C)
                
                probs = F.softmax(logits, dim=1)
                scores, labels = probs.max(dim=1)

                # scores = self.teacher_preds[i].pred_instances.scores
                # labels = self.teacher_preds[i].pred_instances.labels

                # if 'inherit' in self.mode:
                #     max_per_img = 300
                #     keep_mask = scores > self.score_thresh
                #     keep_scores = scores[keep_mask]
                #     keep_labels = labels[keep_mask]

                #     det_scores, bbox_index = keep_scores.topk(min(max_per_img, keep_scores.numel()))
                #     #bbox_pred = bbox_pred[bbox_index]
                #     teacher_old_pseudo_labels = keep_labels[bbox_index]
                #     # IoU 过滤
                #     pseudo_xy = bbox_cxcywh_to_xyxy(self.teacher_reg_logits[i][keep_mask][bbox_index])
                #     # 反归一化
                #     factor = pseudo_xy.new_tensor([w, h, w, h]).unsqueeze(0)  # [1,4]
                #     teacher_old_pseudo_bboxes = pseudo_xy * factor

                #     teacher_old_boxes.append(teacher_old_pseudo_bboxes)
                #     teacher_old_labels.append(teacher_old_pseudo_labels)
                #     old_idx.append(bbox_index)

                # label thre
                keep = torch.zeros_like(labels, dtype=torch.bool)
                keep |= (labels < self.num_old_classes)

                scores = scores[keep]
                labels = labels[keep]

                fg_mask = scores > self.score_thresh 
                idx_fg = fg_mask.nonzero(as_tuple=False).squeeze(1)
                idx_low = (~fg_mask).nonzero(as_tuple=False).squeeze(1)     # 低分索引（<=thresh）

                # top-K
                K = min(self.topk, idx_fg.numel())
                if K > 0 and gt_bboxes.numel() > 0:
                #if K > 0 and gt[mask_test].bboxes.numel() > 0:
                    topk_scores, topk_inds = scores[idx_fg].topk(K, largest=True)
                    idx_topk = idx_fg[topk_inds]  # 高分 top-k
                    # 非 top-k 的高分
                    mask_non_topk = torch.ones_like(idx_fg, dtype=torch.bool)
                    mask_non_topk[topk_inds] = False
                    idx_fg_rest = idx_fg[mask_non_topk]
                    # ------- 最终需要的 “低分 + 高分非topk” -------
                    rest = torch.cat([idx_low, idx_fg_rest], dim=0)

                    # # ====== 新增：在 rest 中保留 score > 0.3 的部分 ======
                    # rest_score_thresh = 0.3   
                    # rest_keep_mask = scores[rest] > rest_score_thresh
                    # rest = rest[rest_keep_mask]
                    
                    if 'recall' in self.mode:
                        # IoU 过滤
                        pseudo_xy = bbox_cxcywh_to_xyxy(self.teacher_reg_logits[i][rest])
                        # 反归一化
                        factor = pseudo_xy.new_tensor([w, h, w, h]).unsqueeze(0)  # [1,4]
                        pseudo_xy_abs = pseudo_xy * factor
                        iou = box_iou(pseudo_xy_abs, gt_bboxes)
                        keep = iou.max(dim=1)[0] <= self.iou_thresh
                        low_quality_cand = rest[keep]

                    #cand = idx_fg[topk_inds]
                else:
                    #cand = torch.empty(0, dtype=torch.long, device=self.cls_logits.device)
                    hi_quality_cand = torch.empty(0, dtype=torch.long)
                    idx_fg_rest = idx_fg     # 全是剩余高分
                
                    # ------- 最终需要的 “低分 + 高分非topk” -------
                    low_quality_cand = torch.cat([idx_low, idx_fg_rest], dim=0)

                    # # ====== 新增：在 rest 中保留 score > 0.3 的部分 ======
                    # rest_score_thresh = 0.3     # 你可以提到 class 里作为参数
                    # rest_keep_mask = scores[low_quality_cand] > rest_score_thresh
                    # low_quality_cand = low_quality_cand[rest_keep_mask]
                
                # 2. 将teacher的低质量预测作为大模型知识的召回开关
                recall_old_pseudo_bboxes = None
                recall_old_pseudo_labels = None
                recall_sqd_old_pseudo_bboxes = None
                recall_sqd_old_pseudo_labels = None
                sqd_old_idx = None
                if 'recall' in self.mode:

                    #     # 2.1 获取剩余的teacher预测，保证远离GT

                    pseudo_xy = bbox_cxcywh_to_xyxy(self.teacher_reg_logits[i][low_quality_cand])
                    factor = pseudo_xy.new_tensor([w, h, w, h]).unsqueeze(0)  # [1,4]
                    rest_teacher_old_pseudo_bboxes = pseudo_xy * factor
                    rest_teacher_old_pseudo_labels = labels[low_quality_cand]     

                    # 2.2 获取当前批次大模型的旧类预测
                    vlm_old_boxes = self.old_boxes_batch[i]

                    # 2.3 召回大模型知识
                    if len(vlm_old_boxes) > 0:
                        if 'only_small' in self.mode: 
                            recall_mode = 0
                        elif 'only_semantic' in self.mode:
                            recall_mode = 1
                        elif 'coarse_loc' in self.mode:
                            recall_mode = 2
                        elif 'fine_loc' in self.mode: # 
                            recall_mode = 3
                        else:
                            recall_mode = 4
                        recall_old_pseudo_bboxes, recall_old_pseudo_labels, recall_sqd_old_pseudo_bboxes, recall_sqd_old_pseudo_labels, sqd_old_idx = self.knowledge_recall(rest_teacher_old_pseudo_bboxes, rest_teacher_old_pseudo_labels, vlm_old_boxes, recall_mode)

                if 'vlm-pl' in self.mode:
                    vlm_old_boxes = self.old_boxes_batch[i]
                    
                # 3. 合并
                all_bboxes = gt_bboxes
                all_labels = gt_labels

                # gt_recall_bboxes = gt_bboxes
                # gt_recall_labels = gt_labels

                # 1. 获取teacher的高质量预测
                if K > 0 and gt_bboxes.numel() > 0:
                    # IoU 过滤
                    pseudo_xy = bbox_cxcywh_to_xyxy(self.teacher_reg_logits[i][idx_topk])
                    # 反归一化
                    factor = pseudo_xy.new_tensor([w, h, w, h]).unsqueeze(0)  # [1,4]
                    pseudo_xy_abs = pseudo_xy * factor
                    #pseudo_xy_abs = self.teacher_preds[i].pred_instances.bboxes[idx_topk]
                    #iou = box_iou(pseudo_xy_abs, gt_bboxes)
                    if recall_old_pseudo_bboxes is None:
                        iou = box_iou(pseudo_xy_abs, gt_bboxes)
                    else:
                        iou = box_iou(pseudo_xy_abs, torch.cat([gt_bboxes, recall_old_pseudo_bboxes], dim=0))
                    #iou = box_iou(pseudo_xy_abs, gt[mask_test].bboxes)
                    keep = iou.max(dim=1)[0] <= self.iou_thresh
                    hi_quality_cand = idx_topk[keep]
                else:
                    #cand = torch.empty(0, dtype=torch.long, device=self.cls_logits.device)
                    hi_quality_cand = torch.empty(0, dtype=torch.long)

                pseudo_xy = bbox_cxcywh_to_xyxy(self.teacher_reg_logits[i][hi_quality_cand])
                factor = pseudo_xy.new_tensor([w, h, w, h]).unsqueeze(0)  # [1,4]
                teacher_old_pseudo_bboxes = pseudo_xy * factor
                teacher_old_pseudo_labels = labels[hi_quality_cand]       # old-class ids

                if 'vlm-pl' in self.mode:
                    vlm_bboxes, vlm_labels = vlm_old_boxes
                    if vlm_bboxes.size(0) > 0:

                        # 2. 计算 Teacher 伪框与 VLM 预测框之间的 IoU 矩阵 [N_teacher, M_vlm]
                        vlm_iou = box_iou(teacher_old_pseudo_bboxes, vlm_bboxes)

                        # 3. 为每个 Teacher 框找到 IoU 最大的 VLM 框及其索引
                        max_ious, argmax_indices = vlm_iou.max(dim=1)

                        # 4. 判断逻辑：IoU > 阈值 且 类别相同
                        # 注意：这里可以使用 self.iou_thresh，也可以根据需要设置专门的 vlm_iou_thresh
                        iou_mask = max_ious > 0.4 
                        
                        # 检查类别是否一致 (对比 Teacher 标签和与之匹配的 VLM 标签)
                        matched_vlm_labels = vlm_labels[argmax_indices]
                        label_mask = (teacher_old_pseudo_labels == matched_vlm_labels)

                        # 5. 合并掩码并更新结果
                        keep_vlm = iou_mask & label_mask
                        teacher_old_pseudo_bboxes = teacher_old_pseudo_bboxes[keep_vlm]
                        teacher_old_pseudo_labels = teacher_old_pseudo_labels[keep_vlm]


                if teacher_old_pseudo_bboxes is not None:
                    all_bboxes = torch.cat([all_bboxes, teacher_old_pseudo_bboxes], dim=0)
                    all_labels = torch.cat([all_labels, teacher_old_pseudo_labels], dim=0)

                teacher_old_boxes.append(teacher_old_pseudo_bboxes)
                teacher_old_labels.append(teacher_old_pseudo_labels)
                old_idx.append(hi_quality_cand)
                if 'recall' in self.mode:
                    low_quality_old_idx.append(low_quality_cand)

                recall_old_boxes.append(recall_old_pseudo_bboxes)
                recall_old_labels.append(recall_old_pseudo_labels)

                recall_sqd_old_boxes.append(recall_sqd_old_pseudo_bboxes)
                recall_sqd_old_labels.append(recall_sqd_old_pseudo_labels)
                recall_sqd_old_idx.append(sqd_old_idx)
                
                if recall_old_pseudo_bboxes is not None:
                    all_bboxes = torch.cat([all_bboxes, recall_old_pseudo_bboxes], dim=0)
                    all_labels = torch.cat([all_labels, recall_old_pseudo_labels], dim=0)

                    # gt_recall_bboxes = torch.cat([gt_recall_bboxes, recall_old_pseudo_bboxes], dim=0)
                    # gt_recall_labels = torch.cat([gt_recall_labels, recall_old_pseudo_labels], dim=0)

                filter_mask = all_labels < self.num_classes
                all_bboxes = all_bboxes[filter_mask]
                all_labels = all_labels[filter_mask]

                inst = InstanceData(bboxes=all_bboxes, labels=all_labels)
                batch_distill.append(inst)

            loss_inputs = outs + (enc_outputs_class, enc_outputs_coord,
                                batch_gt_instances, batch_img_metas, dn_meta, batch_distill) # batch_gt_instances
        else:
            batch_gt_instances = []
            batch_img_metas = []

            for data_sample in batch_data_samples:
                batch_img_metas.append(data_sample.metainfo)
                gt = data_sample.gt_instances  

                # mask: 只保留 belongs == 0 的 GT
                mask = (gt.belongs == 0)

                # 过滤后的 Instances
                gt_filtered = gt[mask]

                batch_gt_instances.append(gt_filtered)

            loss_inputs = outs + (enc_outputs_class, enc_outputs_coord,
                                batch_gt_instances, batch_img_metas, dn_meta, batch_gt_instances)

        losses = self.loss_by_feat(*loss_inputs)

        if 'lwf' in self.mode:
            # for lwf
            all_cls_scores, all_bbox_preds = outs
            cls_logits = all_cls_scores[-1]  # shape: [bs, num_queries, num_classes]
            reg_logits = all_bbox_preds[-1]
            student_cls_logits = cls_logits[:, -self.teacher_cls_logits.shape[1]:, :self.num_old_classes]
            student_reg_logits = reg_logits[:, -self.teacher_reg_logits.shape[1]:, :]
            student_cls_reg_logits = torch.cat((student_cls_logits, student_reg_logits), dim=-1)
            all_student_cls_logits = all_cls_scores[:, :, -self.teacher_cls_logits.shape[1]:, :self.num_old_classes]
            all_student_reg_logits = all_bbox_preds[:, :, -self.teacher_reg_logits.shape[1]:, :]
            all_student_cls_reg_logits = torch.cat((all_student_cls_logits, all_student_reg_logits), dim=-1)

            teacher_cls_reg_logits = torch.cat((self.teacher_cls_logits, self.teacher_reg_logits), dim=-1)
            all_teacher_cls_reg_logits = torch.cat((self.teacher_all_cls_logits, self.teacher_all_reg_logits), dim=-1)
            mse_loss = nn.MSELoss()


            if 'last' in self.mode:
                if 'hebing' in self.mode:
                    dis_loss = mse_loss(student_cls_reg_logits, teacher_cls_reg_logits)
                else:
                    #dis_loss = (mse_loss(student_cls_logits, self.teacher_cls_logits) + mse_loss(student_reg_logits, self.teacher_reg_logits)) / self.num_old_classes
                    dis_loss = (mse_loss(student_cls_logits, self.teacher_cls_logits) + mse_loss(student_reg_logits, self.teacher_reg_logits))
            else:
                if 'hebing' in self.mode:
                    dis_loss = mse_loss(all_student_cls_reg_logits, all_teacher_cls_reg_logits)
                else:
                    #dis_loss = (mse_loss(all_student_cls_logits, self.teacher_all_cls_logits) + mse_loss(all_student_reg_logits, self.teacher_all_reg_logits)) / self.num_old_classes
                    dis_loss = (mse_loss(all_student_cls_logits, self.teacher_all_cls_logits) + mse_loss(all_student_reg_logits, self.teacher_all_reg_logits))

            # # Soft distillation loss (KL divergence)
            # T = self.temperature
            # p_s = F.log_softmax(student_cls_logits / T, dim=-1)
            # p_t = F.softmax(self.teacher_cls_logits / T, dim=-1)

            # 按公式 (4) 做 power-normalization
            # p_s = power_norm(p_s, T)
            # p_t = power_norm(p_t, T)

            #distill_loss = -torch.sum(p_s * p_t, dim=-1).mean()
            #distill_loss = F.kl_div(p_s, p_t, reduction='batchmean')# * (T * T)

            #distill_loss = -torch.sum(p_t * torch.log(p_s + 1e-6), dim=-1).mean()

            losses['loss_lwf'] = self.lambda_distill * dis_loss
        
        if 'cls_reg_distill' in self.mode:
            # for cls_reg_distill
            all_cls_scores, all_bbox_preds = outs
            self.cls_logits = all_cls_scores[-1]  # shape: [bs, num_queries, num_classes]
            self.reg_logits =  all_bbox_preds[-1]
            student_cls_logits = self.cls_logits[:, -self.teacher_cls_logits.shape[1]:, :self.num_old_classes]
            student_reg_logits = self.reg_logits[:, -self.teacher_reg_logits.shape[1]:, :]

            distill_loss =  (F.mse_loss(student_cls_logits, self.teacher_cls_logits, reduction='mean') 
                              + F.smooth_l1_loss(student_reg_logits, self.teacher_reg_logits, reduction='mean'))# / self.num_old_classes

            losses['loss_cls_reg_distill'] = self.lambda_distill * distill_loss

        
        if 'ewc' in self.mode:
            losses['loss_ewc'] = self.ewc_loss
        
        if 'dmd' in self.mode:

            if dn_meta is not None:
                num_denoising_queries = dn_meta['num_denoising_queries']
                matching_hidden_states = hidden_states[:, :, num_denoising_queries:, :]
            else:
                matching_hidden_states = hidden_states
            
            student_semantic_queries = matching_hidden_states[-1]

            bs = matching_hidden_states.shape[1]

            student_to_teacher_semantic_queries = defaultdict(list)
            teacher_semantic_queries = defaultdict(list)
            teacher_features = defaultdict(list)
            student_to_teacher_features = defaultdict(list)


            for b_idx in range(bs):

                teacher_class_specific_bboxes = defaultdict(list)
                teacher_pos_inds = self.teacher_pos_inds_list[b_idx]
                teacher_pos_labels = self.teacher_pos_label_list[b_idx]
                teacher_pos_scores = self.teacher_pos_score_list[b_idx]
                teacher_pos_bboxes = self.teacher_pos_bbox_list[b_idx]
                keep_mask = teacher_pos_scores > self.score_thresh 
                teacher_pos_inds = teacher_pos_inds[keep_mask]
                teacher_pos_labels = teacher_pos_labels[keep_mask]
                teacher_pos_scores = teacher_pos_scores[keep_mask]
                teacher_pos_bboxes = teacher_pos_bboxes[keep_mask]

                teacher_pos_semantic_queries = self.teacher_semantic_queries[b_idx, teacher_pos_inds, :]
                student_to_teacher_pos_semantic_queries = student_semantic_queries[b_idx, teacher_pos_inds, :]
                
                # teacher query
                for teacher_pos_label, teacher_pos_bbox, teacher_pos_semantic_query, student_to_teacher_pos_semantic_query in \
                    zip(teacher_pos_labels, teacher_pos_bboxes, teacher_pos_semantic_queries, student_to_teacher_pos_semantic_queries):

                    # query
                    teacher_semantic_queries[teacher_pos_label].append(teacher_pos_semantic_query)
                    student_to_teacher_semantic_queries[teacher_pos_label].append(student_to_teacher_pos_semantic_query)

                    teacher_class_specific_bboxes[teacher_pos_label].append(teacher_pos_bbox)
                
                for class_label, boxes in teacher_class_specific_bboxes.items():
                    teacher_class_specific_bboxes[class_label] = torch.stack(boxes, dim=0)

                # teacher feature
                for single_teacher_backbone_feat, single_student_backbone_feat in zip(self.teacher_img_backbone_feats, self.img_backbone_feats):
                    teacher_feat_map = single_teacher_backbone_feat[b_idx].unsqueeze(0) 
                    student_feat_map = single_student_backbone_feat[b_idx].unsqueeze(0) 
                    for class_label, boxes in teacher_class_specific_bboxes.items():
                        teacher_features[class_label].append((teacher_feat_map, boxes))
                        student_to_teacher_features[class_label].append((student_feat_map, boxes))
            
            
            num_old_classes = len(teacher_semantic_queries)
            if num_old_classes > 0:
                # DMD loss
                student_query_proto = {}
                teacher_query_proto = {}
                student_feat_proto = {}
                teacher_feat_proto = {}
                for class_label, queries in student_to_teacher_semantic_queries.items():
                    student_query_proto[class_label] = sum(queries) / len(queries)
                
                for class_label, queries in teacher_semantic_queries.items():
                    teacher_query_proto[class_label] = sum(queries) / len(queries)
                
                for class_label, box_feat_list in teacher_features.items():
                    teacher_feat_proto[class_label] = []
                    for (teacher_feat_map, boxes) in box_feat_list:
                        batch_inds = torch.zeros((boxes.size(0), 1), dtype=boxes.dtype, device=boxes.device)
                        rois = torch.cat([batch_inds, boxes], dim=1)  # [N, 5]
                        teacher_roi_feats = roi_align(
                            teacher_feat_map, rois, output_size=(32, 32),
                            spatial_scale=1/32, aligned=True
                        )  # shape: [N, C, H_out, W_out]
                        #teacher_roi_feats = teacher_roi_feats.mean(dim=[2, 3]) # N * C
                        teacher_roi_feats = F.adaptive_avg_pool2d(teacher_roi_feats, output_size=(1, 1))  # [N, C, 1, 1]
                        teacher_roi_feats = teacher_roi_feats.view(teacher_roi_feats.shape[0], teacher_roi_feats.shape[1])  # [N, C]
                        teacher_feat_proto[class_label].append(teacher_roi_feats)
                    teacher_feat_proto[class_label] = torch.cat(teacher_feat_proto[class_label], dim=0)
                    teacher_feat_proto[class_label] = torch.mean(teacher_feat_proto[class_label], dim=0)
                
                for class_label, box_feat_list in student_to_teacher_features.items():
                    student_feat_proto[class_label] = []
                    for (student_to_teacher_feat_map, boxes) in box_feat_list:
                        batch_inds = torch.zeros((boxes.size(0), 1), dtype=boxes.dtype, device=boxes.device)
                        rois = torch.cat([batch_inds, boxes], dim=1)  # [N, 5]
                        student_to_teacher_roi_feats = roi_align(
                            student_to_teacher_feat_map, rois, output_size=(32, 32),
                            spatial_scale=1/32, aligned=True
                        )  # shape: [N, C, H_out, W_out]
                        #student_to_teacher_roi_feats = student_to_teacher_roi_feats.mean(dim=[2, 3]) # N * C
                        student_to_teacher_roi_feats = F.adaptive_avg_pool2d(student_to_teacher_roi_feats, output_size=(1, 1))  # [N, C, 1, 1]
                        student_to_teacher_roi_feats = student_to_teacher_roi_feats.view(student_to_teacher_roi_feats.shape[0], student_to_teacher_roi_feats.shape[1])  # [N, C]
                        student_feat_proto[class_label].append(student_to_teacher_roi_feats)
                    student_feat_proto[class_label] = torch.cat(student_feat_proto[class_label], dim=0)
                    student_feat_proto[class_label] = torch.mean(student_feat_proto[class_label], dim=0)
                
                keys = sorted(student_query_proto.keys())  # 确保顺序一致
                
                student_query_vecs = torch.stack([student_query_proto[k] for k in keys], dim=0)  # shape: [C, D]
                teacher_query_vecs = torch.stack([teacher_query_proto[k] for k in keys], dim=0) 
                student_feat_vecs = torch.stack([student_feat_proto[k] for k in keys], dim=0)  # shape: [C, D]
                teacher_feat_vecs = torch.stack([teacher_feat_proto[k] for k in keys], dim=0) 

                student_query_vecs = l2_normalize(student_query_vecs)
                teacher_query_vecs = l2_normalize(teacher_query_vecs)
                student_feat_vecs  = l2_normalize(student_feat_vecs)
                teacher_feat_vecs  = l2_normalize(teacher_feat_vecs)

                # 欧式距离公式：||x - y||² = ||x||² + ||y||² - 2 * x·y
                student_query_dist_matrix = torch.cdist(student_query_vecs, student_query_vecs, p=2)  # shape: [C, C]
                teacher_query_dist_matrix = torch.cdist(teacher_query_vecs, teacher_query_vecs, p=2)

                # 欧式距离公式：||x - y||² = ||x||² + ||y||² - 2 * x·y
                student_feat_dist_matrix = torch.cdist(student_feat_vecs, student_feat_vecs, p=2)  # shape: [C, C]
                teacher_feat_dist_matrix = torch.cdist(teacher_feat_vecs, teacher_feat_vecs, p=2)

                # dmd_loss = torch.linalg.norm((student_query_dist_matrix - teacher_query_dist_matrix) @ (student_feat_dist_matrix - teacher_feat_dist_matrix), ord=2) / num_old_classes
                dmd_loss = torch.norm((student_query_dist_matrix - teacher_query_dist_matrix) @ (student_feat_dist_matrix - teacher_feat_dist_matrix), p='fro') / num_old_classes

                # IFD loss
                
                ifd_loss = 0
                for class_label in keys:
                    query_diff = [ x - y for x, y in zip(student_to_teacher_semantic_queries[class_label], teacher_semantic_queries[class_label])]
                    query_diff = sum(query_diff) / len(query_diff)
                    teacher_feat_box_list = teacher_features[class_label]
                    student_to_teacher_feat_box_list = student_to_teacher_features[class_label]
                    feat_diff = []
                    for student_to_teacher_feat_box, teacher_feat_box in zip(student_to_teacher_feat_box_list, teacher_feat_box_list):
                        student_to_teacher_feat_map, boxes = student_to_teacher_feat_box
                        teacher_feat_map, boxes = teacher_feat_box
                        batch_inds = torch.zeros((boxes.size(0), 1), dtype=boxes.dtype, device=boxes.device)
                        rois = torch.cat([batch_inds, boxes], dim=1)  # [N, 5]
                        diff_roi_feats = roi_align(
                            student_to_teacher_feat_map - teacher_feat_map, rois, output_size=(32, 32),
                            spatial_scale=1/32, aligned=True
                        )  # shape: [N, C, H_out, W_out]
                        #diff_roi_feats = diff_roi_feats.mean(dim=[2, 3]) # N * C
                        diff_roi_feats = F.adaptive_avg_pool2d(diff_roi_feats, output_size=(1, 1))  # [N, C, 1, 1]
                        diff_roi_feats = diff_roi_feats.view(diff_roi_feats.shape[0], diff_roi_feats.shape[1])  # [N, C]
                        feat_diff.append(diff_roi_feats)

                    feat_diff = torch.cat(feat_diff, dim=0)
                    feat_diff = torch.mean(feat_diff, dim=0)

                    query_diff = l2_normalize(query_diff)
                    feat_diff = l2_normalize(feat_diff)
                    #sim = F.cosine_similarity(query_diff, feat_diff, dim=0)
                    #ifd_loss += 1 - sim  # 使相似度越高越好
                    #ifd_loss += torch.dot(query_diff, feat_diff)
                    ifd_loss += torch.norm(query_diff * feat_diff, p='fro')
                
                ifd_loss /= num_old_classes

                losses['loss_dmd'] = dmd_loss 
                losses['loss_ifd'] = ifd_loss
        
        if 'soft' in self.mode:

            student_pos_inds_list = self.pos_inds_list[:-1][-1]
            student_neg_inds_list = self.neg_inds_list[:-1][-1]
            student_pos_label_list = self.pos_label_list[:-1][-1]
            student_pos_bbox_list = self.pos_bbox_list[:-1][-1]
            #pdb.set_trace()

            if dn_meta is not None:
                num_denoising_queries = dn_meta['num_denoising_queries']
                matching_hidden_states = hidden_states[:, :, num_denoising_queries:, :]
            else:
                matching_hidden_states = hidden_states
            
            self.student_semantic_queries = matching_hidden_states[-1]
            #student_img_backbone_feats = self.img_backbone_feats

            bs = matching_hidden_states.shape[1]

            student_semantic_queries = defaultdict(list)
            student_to_teacher_semantic_queries = defaultdict(list)
            teacher_semantic_queries = defaultdict(list)
            teacher_features = defaultdict(list)
            student_features = defaultdict(list)
            student_to_teacher_features = defaultdict(list)

            teacher_labels = set()
            teacher_mapped_labels = set()
            student_labels = set()
            common_labels = set()

            teacher_unseen_feats = defaultdict(list)
            student_unseen_feats = defaultdict(list)
            teacher_feat_proto = defaultdict(list)
            student_feat_proto = defaultdict(list)

            for b_idx in range(bs):

                teacher_class_specific_bboxes = defaultdict(list)

                teacher_pos_inds = self.teacher_pos_inds_list[b_idx]
                teacher_pos_labels_ukm = self.teacher_pos_label_list[b_idx]
                teacher_pos_scores = self.teacher_pos_score_list[b_idx]
                teacher_pos_bboxes_ukm = self.teacher_pos_bbox_list[b_idx]

                keep_mask = teacher_pos_scores > self.soft_score_thresh
                teacher_pos_inds = teacher_pos_inds[keep_mask]
                teacher_pos_labels = teacher_pos_labels_ukm[keep_mask]
                teacher_pos_bboxes = teacher_pos_bboxes_ukm[keep_mask]

                teacher_pos_semantic_queries = self.teacher_semantic_queries[b_idx, teacher_pos_inds, :]

                if 'inherit' in self.mode:
                    teacher_pos_labels = teacher_old_labels[b_idx]
                    teacher_pos_bboxes = teacher_old_boxes[b_idx]
                    teacher_pos_semantic_queries = self.teacher_semantic_queries[b_idx, old_idx[b_idx], :]
                
                if 'Inherit' in self.mode:
                    teacher_pos_labels_ukm = teacher_old_labels[b_idx]
                    teacher_pos_bboxes_ukm = teacher_old_boxes[b_idx]
                
                # if 'recall' in self.mode:
                #     low_quality_teacher_pos_inds = self.teacher_pos_inds_list[b_idx][~keep_mask]
                #     low_quality_teacher_pos_labels = self.teacher_pos_label_list[b_idx][~keep_mask]
                #     low_quality_teacher_pos_bboxes = self.teacher_pos_bbox_list[b_idx][~keep_mask]

                #     recall_old_pseudo_bboxes, recall_old_pseudo_labels, recall_sqd_old_pseudo_bboxes, recall_sqd_old_pseudo_labels, sqd_old_idx = self.knowledge_recall(low_quality_teacher_pos_bboxes, low_quality_teacher_pos_labels, self.old_boxes_batch[b_idx], recall_mode=2)

                #     # ukm recall
                #     if recall_old_pseudo_bboxes is not None and recall_old_pseudo_labels is not None:
                #         teacher_pos_bboxes_ukm = torch.cat([teacher_pos_bboxes, recall_old_pseudo_bboxes])
                #         teacher_pos_labels_ukm = torch.cat([teacher_pos_labels, recall_old_pseudo_labels])

                #     # sqd recall
                #     if recall_sqd_old_pseudo_bboxes is not None and recall_sqd_old_pseudo_labels is not None:
                #         teacher_pos_bboxes = torch.cat([teacher_pos_bboxes, recall_sqd_old_pseudo_bboxes])
                #         teacher_pos_labels = torch.cat([teacher_pos_labels, recall_sqd_old_pseudo_labels])
                #         teacher_pos_semantic_queries = torch.cat([teacher_pos_semantic_queries, self.teacher_semantic_queries[b_idx, low_quality_teacher_pos_inds[sqd_old_idx], :]])
                
                # UKM recall
                # if 'recall' in self.mode:
                #     if recall_old_labels[b_idx] is not None and recall_old_boxes[b_idx] is not None:
                #         teacher_pos_labels_ukm = torch.cat([teacher_pos_labels_ukm, recall_old_labels[b_idx]])
                #         teacher_pos_bboxes_ukm = torch.cat([teacher_pos_bboxes_ukm, recall_old_boxes[b_idx]])

                # # SQD recall
                # if 'recall' in self.mode:
                #     if recall_sqd_old_labels[b_idx] is not None and recall_sqd_old_boxes[b_idx] is not None:
                #         r_boxes = recall_sqd_old_boxes[b_idx]   
                #         r_labels = recall_sqd_old_labels[b_idx] 
                #         teacher_pos_bboxes = torch.cat([teacher_pos_bboxes, r_boxes])
                #         teacher_pos_labels = torch.cat([teacher_pos_labels, r_labels])
                #         teacher_pos_semantic_queries = torch.cat([teacher_pos_semantic_queries, self.teacher_semantic_queries[b_idx, low_quality_old_idx[b_idx][recall_sqd_old_idx[b_idx]], :]])
                    

                student_class_specific_bboxes = defaultdict(list)
                student_pos_inds = student_pos_inds_list[b_idx]
                student_neg_inds = student_neg_inds_list[b_idx]
                student_pos_labels = student_pos_label_list[b_idx]
                student_pos_bboxes = student_pos_bbox_list[b_idx]
                student_pos_semantic_queries = self.student_semantic_queries[b_idx, student_pos_inds, :]
                student_neg_semantic_queries = self.student_semantic_queries[b_idx, student_neg_inds, :]

                #pdb.set_trace()
                img_h, img_w = batch_data_samples[b_idx].metainfo['img_shape'][:2]

                if 'unseen' in self.mode and teacher_pos_labels_ukm.numel() > 0:

                    if len(self.unseen_boxes_batch) > 0:

                        unseen_boxes, unseen_labels = self.unseen_boxes_batch[b_idx]

                        if 'filter' in self.mode:
                            if batch_data_samples[b_idx].gt_instances.bboxes.numel() > 0:
                                iou = box_iou(unseen_boxes, batch_data_samples[b_idx].gt_instances.bboxes)
                                keep = iou.max(dim=1)[0] <= self.iou_thresh
                                unseen_boxes = unseen_boxes[keep]
                                unseen_labels = unseen_labels[keep]

                        meta = batch_data_samples[b_idx].metainfo

                        # === 1. 从原图坐标映射到模型输入坐标 ===
                        scale_factor = meta.get('scale_factor', None)
                        if scale_factor is not None:
                            unseen_boxes[:, [0, 2]] *= scale_factor[0]
                            unseen_boxes[:, [1, 3]] *= scale_factor[1]

                        # 遍历每个尺度的特征图
                        for lvl, (t_feat, s_feat) in enumerate(zip(self.teacher_img_backbone_feats, self.img_backbone_feats)):
                            # shape: [B, C, H, W]
                            teacher_backbone_feat = t_feat[b_idx]  # [C, H, W]
                            student_backbone_feat = s_feat[b_idx]  # [C, H, W]

                            H, W = teacher_backbone_feat.shape[1:]
            
                            scale_h = H / img_h
                            scale_w = W / img_w

                            # === ROIAlign 需要按 feature map 尺度缩放 box 坐标 ===
                            scaled_boxes = unseen_boxes.clone()
                            scaled_boxes[:, [0, 2]] *= scale_w
                            scaled_boxes[:, [1, 3]] *= scale_h

                            num_unseen = scaled_boxes.shape[0]
                            batch_indices = torch.full((num_unseen, 1), 0, device=scaled_boxes.device)  # 当前只有单图 b_idx
                            rois = torch.cat([batch_indices, scaled_boxes], dim=1)  # [N, 5]
                            #rois = scaled_boxes

                            # === 对 teacher 和 student 进行 ROIAlign ===
                            teacher_unseen_features = roi_align(
                                teacher_backbone_feat.unsqueeze(0),  # [1, C, H, W]
                                rois,
                                output_size=(7, 7),
                                spatial_scale=1.0,
                                aligned=True
                            )  # [N_unseen, C, 7, 7]

                            student_unseen_features = roi_align(
                                student_backbone_feat.unsqueeze(0),
                                rois,
                                output_size=(7, 7),
                                spatial_scale=1.0,
                                aligned=True
                            )

                            teacher_unseen_vec = F.adaptive_avg_pool2d(teacher_unseen_features, output_size=(1, 1))  # [N, C, 1, 1]
                            teacher_unseen_vec = teacher_unseen_vec.view(teacher_unseen_vec.shape[0], teacher_unseen_vec.shape[1])  # [N, C]

                            student_unseen_vec = F.adaptive_avg_pool2d(student_unseen_features, output_size=(1, 1))  # [N, C, 1, 1]
                            student_unseen_vec = student_unseen_vec.view(student_unseen_vec.shape[0], student_unseen_vec.shape[1])  # [N, C]

                            for label, single_teacher_unseen_vec, single_student_unseen_vec in zip(unseen_labels, teacher_unseen_vec, student_unseen_vec):
                                teacher_unseen_feats[label].append(single_teacher_unseen_vec)
                                student_unseen_feats[label].append(single_student_unseen_vec)
                
                # teacher query
                for teacher_pos_label, teacher_pos_bbox, teacher_pos_semantic_query in \
                    zip(teacher_pos_labels, teacher_pos_bboxes, teacher_pos_semantic_queries):

                    # query
                    teacher_pos_label = teacher_pos_label.cpu().item()
                    teacher_semantic_queries[teacher_pos_label].append(teacher_pos_semantic_query)

                    #teacher_class_specific_bboxes[teacher_pos_label].append(teacher_pos_bbox)

                    teacher_labels.add(teacher_pos_label)
                
                # ukm
                for teacher_pos_label, teacher_pos_bbox in \
                    zip(teacher_pos_labels_ukm, teacher_pos_bboxes_ukm):

                    teacher_pos_label = teacher_pos_label.cpu().item()

                    teacher_class_specific_bboxes[teacher_pos_label].append(teacher_pos_bbox)
                
                for class_label, boxes in teacher_class_specific_bboxes.items():
                    teacher_class_specific_bboxes[class_label] = torch.stack(boxes, dim=0)
                
                # student query
                for student_pos_label, student_pos_bbox, student_pos_semantic_query in \
                    zip(student_pos_labels, student_pos_bboxes, student_pos_semantic_queries):
                    # query
                    student_pos_label = student_pos_label.cpu().item()
                    student_semantic_queries[student_pos_label].append(student_pos_semantic_query)
                    student_class_specific_bboxes[student_pos_label].append(student_pos_bbox)
                    student_labels.add(student_pos_label)
                    #pdb.set_trace()
                
                for class_label, boxes in student_class_specific_bboxes.items():
                    student_class_specific_bboxes[class_label] = torch.stack(boxes, dim=0)
            
                for single_teacher_backbone_feat, single_student_backbone_feat in zip(self.teacher_img_backbone_feats, self.img_backbone_feats):
                    teacher_feat_map = single_teacher_backbone_feat[b_idx].unsqueeze(0) 
                    student_feat_map = single_student_backbone_feat[b_idx].unsqueeze(0) 
                    for class_label, boxes in teacher_class_specific_bboxes.items():
                        teacher_features[class_label].append((teacher_feat_map, boxes))
                    for class_label, boxes in student_class_specific_bboxes.items():
                        student_features[class_label].append((student_feat_map, boxes))
            
            for class_label, box_feat_list in teacher_features.items():
                for (teacher_feat_map, boxes) in box_feat_list:
                    H, W = teacher_feat_map.shape[-2:]
        
                    scale_h = H / img_h
                    scale_w = W / img_w

                    # === ROIAlign 需要按 feature map 尺度缩放 box 坐标 ===
                    scaled_boxes = boxes.clone()
                    scaled_boxes[:, [0, 2]] *= scale_w
                    scaled_boxes[:, [1, 3]] *= scale_h

                    batch_inds = torch.zeros((boxes.size(0), 1), dtype=boxes.dtype, device=boxes.device)
                    rois = torch.cat([batch_inds, scaled_boxes], dim=1)  # [N, 5]
                    teacher_roi_feats = roi_align(
                        teacher_feat_map, rois, output_size=(7, 7),
                        spatial_scale=1.0, aligned=True
                    )  # shape: [N, C, H_out, W_out]
                    #teacher_roi_feats = teacher_roi_feats.mean(dim=[2, 3]) # N * C
                    teacher_roi_feats = F.adaptive_avg_pool2d(teacher_roi_feats, output_size=(1, 1))  # [N, C, 1, 1]
                    teacher_roi_feats = teacher_roi_feats.view(teacher_roi_feats.shape[0], teacher_roi_feats.shape[1])  # [N, C]
                    teacher_feat_proto[class_label].append(teacher_roi_feats)
                teacher_feat_proto[class_label] = torch.cat(teacher_feat_proto[class_label], dim=0)
                teacher_feat_proto[class_label] = torch.mean(teacher_feat_proto[class_label], dim=0)
            
            for class_label, box_feat_list in student_features.items():
                for (student_feat_map, boxes) in box_feat_list:

                    H, W = student_feat_map.shape[-2:]
        
                    scale_h = H / img_h
                    scale_w = W / img_w

                    # === ROIAlign 需要按 feature map 尺度缩放 box 坐标 ===
                    scaled_boxes = boxes.clone()
                    scaled_boxes[:, [0, 2]] *= scale_w
                    scaled_boxes[:, [1, 3]] *= scale_h

                    batch_inds = torch.zeros((boxes.size(0), 1), dtype=boxes.dtype, device=boxes.device)
                    rois = torch.cat([batch_inds, scaled_boxes], dim=1)  # [N, 5]
                    student_roi_feats = roi_align(
                        student_feat_map, rois, output_size=(7, 7),
                        spatial_scale=1.0, aligned=True
                    )  # shape: [N, C, H_out, W_out]
                    #student_to_teacher_roi_feats = student_to_teacher_roi_feats.mean(dim=[2, 3]) # N * C
                    student_roi_feats = F.adaptive_avg_pool2d(student_roi_feats, output_size=(1, 1))  # [N, C, 1, 1]
                    student_roi_feats = student_roi_feats.view(student_roi_feats.shape[0], student_roi_feats.shape[1])  # [N, C]
                    student_feat_proto[class_label].append(student_roi_feats)
                student_feat_proto[class_label] = torch.cat(student_feat_proto[class_label], dim=0)
                student_feat_proto[class_label] = torch.mean(student_feat_proto[class_label], dim=0)
            
            if 'unseen' in self.mode and teacher_pos_labels_ukm.numel() > 0:
                #pdb.set_trace()
                if len(teacher_unseen_feats) > 0:
                    for label, teacher_unseen_feat in teacher_unseen_feats.items():
                        teacher_unseen_feats[label] = sum(teacher_unseen_feats[label]) / len(teacher_unseen_feats[label])
                        #pdb.set_trace()
                        # teacher_unseen_feats[label] = torch.cat(teacher_unseen_feat, dim=0)
                        # teacher_unseen_feats[label] = torch.mean(teacher_unseen_feats[label], dim=0)
                    
                    for label, student_unseen_feat in student_unseen_feats.items():
                        student_unseen_feats[label] = sum(student_unseen_feats[label]) / len(student_unseen_feats[label])
                        # student_unseen_feats[label] = torch.cat(student_unseen_feat, dim=0)
                        # student_unseen_feats[label] = torch.mean(student_unseen_feats[label], dim=0)

            common_labels = student_labels & teacher_labels
            num_old_classes = len(common_labels)
            dmd_losses = []

            # to do: check feat labels

            if num_old_classes > 0:

                student_query_proto = {}
                teacher_query_proto = {}

                student_keys = []
                teacher_keys = []
                for class_label in common_labels:
                    student_queries = student_semantic_queries[class_label]
                    student_query_proto[class_label] = sum(student_queries) / len(student_queries)
                    student_keys.append(class_label)

                    teacher_keys.append(class_label)
                    teacher_queries = teacher_semantic_queries[class_label]
                    teacher_query_proto[class_label] = sum(teacher_queries) / len(teacher_queries)
                 
                student_query_vecs = torch.stack([student_query_proto[k] for k in student_keys], dim=0)  # shape: [C, D]
                teacher_query_vecs = torch.stack([teacher_query_proto[k] for k in teacher_keys], dim=0)  # shape: [C, D]

                student_unseen_feat_vecs = None
                teacher_unseen_feat_vecs = None
                if 'unseen' in self.mode and teacher_pos_labels_ukm.numel() > 0:
                    unseen_keys = student_unseen_feats.keys()
                    if len(unseen_keys) > 0 and len(teacher_unseen_feats) > 0:
                        student_unseen_feat_vecs = torch.stack([student_unseen_feats[k] for k in unseen_keys], dim=0)  # shape: [C_unseen, D]
                        teacher_unseen_feat_vecs = torch.stack([teacher_unseen_feats[k] for k in unseen_keys], dim=0)

                # 欧式距离
                if 'edu' in self.mode:
                    student_query_vecs = l2_normalize(student_query_vecs)
                    teacher_query_vecs = l2_normalize(teacher_query_vecs)
                    student_query_dist_matrix = torch.cdist(student_query_vecs, student_query_vecs, p=2)  # shape: [C, C]
                    teacher_query_dist_matrix = torch.cdist(teacher_query_vecs, teacher_query_vecs, p=2)

                    intra_loss = torch.norm((student_query_dist_matrix - teacher_query_dist_matrix), p='fro') / num_old_classes

                    weight = 1

                    if 'weight_intra_2' in self.mode:
                        weight = 2

                    if 'weight_intra_5' in self.mode:
                        weight = 5

                    if 'weight_intra_10' in self.mode:
                        weight = 10
                    
                    intra_loss = intra_loss * weight

                    dmd_losses.append(intra_loss)
                # cosine距离， 关注内部距离
                if 'cosine' in self.mode:
                    student_query_dist_matrix = cosine_distance_matrix(student_query_vecs)
                    teacher_query_dist_matrix = cosine_distance_matrix(teacher_query_vecs)
                    

                    if 'mask' in self.mode:
                        # teacher_emb = l2_normalize(teacher_query_vecs)  # [C, embed_dim]
                        # # 计算教师特征的模态内自相似性  
                        # teacher_sim = torch.matmul(teacher_emb, teacher_emb.t())  # [C, C]
                        # mask = F.softmax(teacher_sim, dim=-1)  # 软化目标

                        # cosine_loss = torch.norm((student_query_dist_matrix - teacher_query_dist_matrix) * mask, p='fro') / num_old_classes

                        # 获取矩阵大小（C为类别数）
                        n = student_query_dist_matrix.size(0)  # 应为num_old_classes
                        
                        # 创建上三角Mask（不包括对角线）
                        mask = torch.triu(torch.ones(n, n, device=student_query_dist_matrix.device), diagonal=1)
                        # 如果希望包括对角线，使用 diagonal=0
                        # mask = torch.triu(torch.ones(n, n, device=student_query_dist_matrix.device), diagonal=0)
                        
                        # 计算差异矩阵
                        diff_matrix = student_query_dist_matrix - teacher_query_dist_matrix
                        
                        # 应用Mask：只保留上三角部分
                        masked_diff = diff_matrix * mask
                        
                        # 计算Frobenius范数（只考虑上三角元素）
                        cosine_loss = torch.norm(masked_diff, p='fro') / num_old_classes
                    else:
                        # 计算差异矩阵
                        # diff_matrix = student_query_dist_matrix - teacher_query_dist_matrix
                        # diff_sq = torch.pow(student_query_dist_matrix - teacher_query_dist_matrix, 2)
                        # num_elements = diff_sq.numel()
                        # cosine_loss = diff_sq.sum() / num_elements

                        cosine_loss = torch.norm((student_query_dist_matrix - teacher_query_dist_matrix), p='fro') / num_old_classes

                    weight = 1

                    if 'weight_intra_2' in self.mode:
                        weight = 2

                    if 'weight_intra_5' in self.mode:
                        weight = 5

                    if 'weight_intra_10' in self.mode:
                        weight = 10
                    
                    cosine_loss = cosine_loss * weight
                    dmd_losses.append(cosine_loss)

                
                # CLIP风格对比损失，关注交互距离
                if 'clip' in self.mode:

                    # 投影到共同嵌入空间（类似CLIP中的W_i和W_t）
                    student_emb = l2_normalize(student_query_vecs)  # [C, embed_dim]
                    teacher_emb = l2_normalize(teacher_query_vecs)  # [C, embed_dim]
                    # 创建标签：假设类别顺序对齐，每个学生原型应对应相同索引的教师原型
                    labels = torch.arange(student_emb.size(0)).to(student_emb.device)
                    
                    logits = torch.matmul(student_emb, teacher_emb.t())  # [C, C]
                    
                    # 应用温度缩放（使用可学习参数或固定值）
                    temperature = 0.07
                    if 'temp_0.3' in self.mode:
                        temperature = 0.3
                    if 'temp_0.1' in self.mode:
                        temperature = 0.1
                    if 'temp_0.01' in self.mode:
                        temperature = 0.01
                    if 'temp_0.04' in self.mode:
                        temperature = 0.04
                    logits = logits / temperature
                    
                    #对称损失计算（类似CLIP）
                    loss_i = F.cross_entropy(logits, labels)
                    loss_t = F.cross_entropy(logits.t(), labels)
                    clip_loss = (loss_i + loss_t) / 2

                    weight = 1

                    if 'weight_inter_10' in self.mode:
                        weight = 10
                    
                    if 'weight_inter_5' in self.mode:
                        weight = 5
                    
                    if 'weight_inter_2' in self.mode:
                        weight = 2
                    
                    clip_loss = clip_loss * weight

                    # ===== BCE targets =====
                    # # 正样本：对角线
                    # targets = torch.eye(
                    #     logits.size(0),
                    #     device=logits.device,
                    #     dtype=logits.dtype
                    # )  # [C, C]

                    # # SigLIP-style BCE
                    # clip_loss = F.binary_cross_entropy_with_logits(
                    #     logits,
                    #     targets,
                    #     reduction='mean'
                    # )
                    
                    dmd_losses.append(clip_loss)

                do_ukm = True
                for k in teacher_keys:
                    if len(teacher_feat_proto[k]) == 0:
                        do_ukm = False
                if 'inter_feat' in self.mode and do_ukm:

                    student_feat_vecs = torch.stack([student_feat_proto[k] for k in student_keys], dim=0)  # shape: [C, D]
                    teacher_feat_vecs = torch.stack([teacher_feat_proto[k] for k in teacher_keys], dim=0) 
                    # 投影到共同嵌入空间（类似CLIP中的W_i和W_t）
                    student_emb = l2_normalize(student_feat_vecs)  # [C, embed_dim]
                    teacher_emb = l2_normalize(teacher_feat_vecs)  # [C, embed_dim]
                    teacher_old_emb = l2_normalize(teacher_feat_vecs).detach()  # [C, embed_dim]

                    if 'unseen' in self.mode and teacher_unseen_feat_vecs is not None:
                        teacher_unseen_emb = l2_normalize(teacher_unseen_feat_vecs)

                        if 'global_unseen' in self.mode:
                            # 2. 合并为一个全局原型 [1, D]
                            # 取平均能抵消掉单个错误标签的噪声
                            global_unseen_emb = teacher_unseen_emb.mean(dim=0, keepdim=True)
                            # 再次归一化，确保它在超球面上
                            global_unseen_emb = l2_normalize(global_unseen_emb)
                            
                            # 3. 拼接：教师端变为 [C + 1, D]
                            teacher_emb = torch.cat([teacher_old_emb, global_unseen_emb.detach()], dim=0)
                        else:
                            # 原有的多类逻辑 [C + K, D]
                            teacher_emb = torch.cat([teacher_old_emb, teacher_unseen_emb]).detach()
                        #teacher_emb = torch.cat([teacher_old_emb, teacher_unseen_emb]).detach()
                    
                    logits = torch.matmul(student_emb, teacher_emb.t())  # [C, C] / [C, C+K]

                    num_student = student_emb.size(0)  # C
                    num_teacher = teacher_emb.size(0)  # M (可能是 C 或 C+K)
                    
                    # 对于学生到教师损失，硬标签应为 [C, M]
                    hard_labels_i2t = torch.zeros(num_student, num_teacher).to(student_emb.device)
                    hard_labels_i2t[:num_student, :num_student] = torch.eye(num_student)  # 旧类别部分为单位矩阵，新类别部分为0
                    
                    # 对于教师到学生损失，硬标签应为 [M, C]
                    hard_labels_t2i = torch.zeros(num_teacher, num_student).to(student_emb.device)
                    hard_labels_t2i[:num_student, :num_student] = torch.eye(num_student)  # 旧类别部分为单位矩阵，新类别部分为0
                    
                    # 应用温度缩放（使用可学习参数或固定值）
                    temperature = 0.07

                    if 'temperature_0.3' in self.mode:
                        temperature = 0.3
                    
                    if 'temperature_0.1' in self.mode:
                        temperature = 0.1
                    
                    if 'temperature_0.4' in self.mode:
                        temperature = 0.4

                    if 'temperature_0.15' in self.mode:
                        temperature = 0.15
                    if 'temperature_0.01' in self.mode:
                        temperature = 0.01
                    if 'temperature_0.03' in self.mode:
                        temperature = 0.03
                    if 'temperature_0.04' in self.mode:
                        temperature = 0.04

                    logits = logits / temperature

                    if 'exp' in self.mode:
                        # clip-style
                        # # 学生到教师损失 
                        loss_i2t = F.kl_div( F.log_softmax(logits, dim=-1), hard_labels_i2t, reduction='batchmean', log_target=False ) 
                        # # # 教师到学生损失 
                        loss_t2i = F.kl_div( F.log_softmax(logits.t(), dim=-1), hard_labels_t2i, reduction='batchmean', log_target=False) 
                    else:
                        # 计算二元交叉熵损失（对称损失）siglip-style
                        loss_i2t = F.binary_cross_entropy_with_logits(
                            logits, hard_labels_i2t, reduction='mean'
                        )
                        loss_t2i = F.binary_cross_entropy_with_logits(
                            logits.t(), hard_labels_t2i, reduction='mean'
                        )
                    
                    siglip_loss = (loss_i2t + loss_t2i) / 2

                    weight = 1

                    if 'weight_0.1' in self.mode:
                        weight = 0.1
                    
                    if 'weight_0.2' in self.mode:
                        weight = 0.2

                    if 'weight_0.5' in self.mode:
                        weight = 0.5
                    
                    if 'weight_0.7' in self.mode:
                        weight = 0.7
                    
                    if 'weight_10' in self.mode:
                        weight = 10
                    
                    siglip_loss = siglip_loss * weight
                    
                    dmd_losses.append(siglip_loss)
                
                if 'mse' in self.mode:
                    # 投影到共同嵌入空间（类似CLIP中的W_i和W_t）
                    student_emb = l2_normalize(student_query_vecs)  # [C, embed_dim]
                    teacher_emb = l2_normalize(teacher_query_vecs)  # [C, embed_dim]
                    # 计算学生与教师原型之间的均方误差
                    mse_loss = F.mse_loss(student_emb, teacher_emb)
                    dmd_losses.append(mse_loss)
                
                
                # if 'siglip' in self.mode:
                #     # 投影到共同嵌入空间
                #     student_emb = l2_normalize(student_query_vecs)  # [C, embed_dim]
                #     teacher_emb = l2_normalize(teacher_query_vecs)  # [C, embed_dim]
                    
                #     # 计算相似度矩阵
                #     logits = torch.matmul(student_emb, teacher_emb.t())  # [C, C]

                #     # 应用温度缩放（使用可学习参数或固定值）
                #     temperature = 0.07
                #     logits = logits / temperature
                    
                #     # 创建标签矩阵（对角线为1，其余为0）
                #     labels = torch.eye(student_emb.size(0)).to(student_emb.device)  # [C, C]
                    
                #     # 计算二元交叉熵损失（对称损失）
                #     loss_i2t = F.binary_cross_entropy_with_logits(
                #         logits, labels, reduction='mean'
                #     )
                #     loss_t2i = F.binary_cross_entropy_with_logits(
                #         logits.t(), labels, reduction='mean'
                #     )
                #     siglip_loss = (loss_i2t + loss_t2i) / 2
                    
                #     dmd_losses.append(siglip_loss)

                #     if 'inter_feat' in self.mode:

                #         # 投影到共同嵌入空间（类似CLIP中的W_i和W_t）
                #         student_emb = l2_normalize(student_feat_vecs)  # [C, embed_dim]
                #         teacher_old_emb = l2_normalize(teacher_feat_vecs).detach()  # [C, embed_dim]
                #         # 创建标签：假设类别顺序对齐，每个学生原型应对应相同索引的教师原型
                #         #labels = torch.arange(student_emb.size(0)).to(student_emb.device)

                #         # # 计算相似度矩阵（缩放后的余弦相似度）
                #         if 'unseen' in self.mode and teacher_unseen_feat_vecs is not None:
                #             teacher_unseen_emb = l2_normalize(teacher_unseen_feat_vecs)
                #             teacher_emb = torch.cat([teacher_old_emb, teacher_unseen_emb]).detach()
                        
                #         logits = torch.matmul(student_emb, teacher_emb.t())  # [C, C] / [C, C+K]

                #         num_student = student_emb.size(0)  # C
                #         num_teacher = teacher_emb.size(0)  # M (可能是 C 或 C+K)
                        
                #         # 对于学生到教师损失，硬标签应为 [C, M]
                #         hard_labels_i2t = torch.zeros(num_student, num_teacher).to(student_emb.device)
                #         hard_labels_i2t[:num_student, :num_student] = torch.eye(num_student)  # 旧类别部分为单位矩阵，新类别部分为0
                        
                #         # 对于教师到学生损失，硬标签应为 [M, C]
                #         hard_labels_t2i = torch.zeros(num_teacher, num_student).to(student_emb.device)
                #         hard_labels_t2i[:num_student, :num_student] = torch.eye(num_student)  # 旧类别部分为单位矩阵，新类别部分为0
                        
                #         # 应用温度缩放（使用可学习参数或固定值）
                #         temperature = 0.07
                #         logits = logits / temperature

                #         # 计算二元交叉熵损失（对称损失）
                #         loss_i2t = F.binary_cross_entropy_with_logits(
                #             logits, hard_labels_i2t, reduction='mean'
                #         )
                #         loss_t2i = F.binary_cross_entropy_with_logits(
                #             logits.t(), hard_labels_t2i, reduction='mean'
                #         )
                #         siglip_loss = (loss_i2t + loss_t2i) / 2
                        
                #         dmd_losses.append(siglip_loss)
                
                if 'softClip' in self.mode:
                    # 投影到共同嵌入空间
                    student_emb = l2_normalize(student_query_vecs)  # [C, embed_dim]
                    teacher_emb = l2_normalize(teacher_query_vecs)  # [C, embed_dim]

                    # 1. 计算模态内自相似性作为软化目标
                    with torch.no_grad():
                        # 计算学生特征的模态内自相似性 [C, C]
                        student_sim = torch.matmul(student_emb, student_emb.t())
                        student_soft_labels = F.softmax(student_sim / 0.07, dim=-1)
                        
                        # 计算教师特征的模态内自相似性 [M, M]
                        teacher_sim = torch.matmul(teacher_emb, teacher_emb.t())
                        teacher_soft_labels = F.softmax(teacher_sim / 0.07, dim=-1)
                    
                    # 根据'inter'模式决定是否扩展教师特征
                    if 'inter_student' in self.mode and new_student_query_emb is not None:
                        # 扩展教师特征以包含新类别信息
                        teacher_emb = torch.cat([teacher_emb, new_student_query_emb], dim=0)  # [C+K, embed_dim]
                    
                    if 'inter_teacher' in self.mode and remaining_old_teacher_query_emb is not None:
                        # 扩展教师特征以包含旧类别信息
                        teacher_emb = torch.cat([teacher_emb, remaining_old_teacher_query_emb], dim=0)  # [C+K, embed_dim]
                    
                    # if 'unseen' in self.mode and 'inter' in self.mode and unseen_student_query_emb is not None:
                    #     # 扩展教师特征以包含unseen类别信息
                    #     teacher_emb = torch.cat([teacher_emb, unseen_student_query_emb], dim=0)  # [C+K, embed_dim]
                    
                    num_student = student_emb.size(0)  # C
                    num_teacher = teacher_emb.size(0)  # M (可能是 C 或 C+K)
                    
                    # 计算相似度矩阵
                    logits = torch.matmul(student_emb, teacher_emb.t())  # [C, M]
                    
                    
                    # 2. 创建硬标签 - 根据教师特征维度调整
                    # 对于学生到教师损失，硬标签应为 [C, M]
                    hard_labels_i2t = torch.zeros(num_student, num_teacher).to(student_emb.device)
                    hard_labels_i2t[:num_student, :num_student] = torch.eye(num_student)  # 旧类别部分为单位矩阵，新类别部分为0
                    
                    # 对于教师到学生损失，硬标签应为 [M, C]
                    hard_labels_t2i = torch.zeros(num_teacher, num_student).to(student_emb.device)
                    hard_labels_t2i[:num_student, :num_student] = torch.eye(num_student)  # 旧类别部分为单位矩阵，新类别部分为0
                    
                    # 3. 调整软标签维度以匹配硬标签
                    # 学生软标签原本为 [C, C]，扩展为 [C, M]（新类别部分填充0）
                    student_soft_labels_i2t = torch.zeros(num_student, num_teacher).to(student_emb.device)
                    student_soft_labels_i2t[:, :num_student] = student_soft_labels  # 旧类别部分使用自相似性
                    
                    # 教师软标签原本为 [M, M]，对于教师到学生损失，我们只需要 [M, C]（取前C列）
                    teacher_soft_labels_t2i = torch.zeros(num_teacher, num_student).to(student_emb.device)
                    teacher_soft_labels_t2i[:num_student, :] = teacher_soft_labels  # 取前C列
                    
                    # 4. 混合硬标签和软标签
                    alpha = 0.1
                    mixed_labels_i2t = alpha * hard_labels_i2t + (1 - alpha) * student_soft_labels_i2t
                    mixed_labels_t2i = alpha * hard_labels_t2i + (1 - alpha) * teacher_soft_labels_t2i
                    
                    # 5. 负样本解耦
                    with torch.no_grad():
                        # 学生到教师方向的负样本掩码
                        neg_mask_i2t = (hard_labels_i2t == 0)
                        neg_disentangled_i2t = mixed_labels_i2t.clone()
                        neg_disentangled_i2t[neg_mask_i2t] = F.normalize(neg_disentangled_i2t[neg_mask_i2t], p=1, dim=-1)
                        
                        # 教师到学生方向的负样本掩码
                        neg_mask_t2i = (hard_labels_t2i == 0)
                        neg_disentangled_t2i = mixed_labels_t2i.clone()
                        neg_disentangled_t2i[neg_mask_t2i] = F.normalize(neg_disentangled_t2i[neg_mask_t2i], p=1, dim=-1)
                    
                    # 6. 使用对称KL散度损失
                    temperature = 0.07
                    scaled_logits = logits / temperature
                    scaled_logits_t = logits.t() / temperature
                    
                    # 学生到教师损失
                    loss_i2t = F.kl_div(
                        F.log_softmax(scaled_logits, dim=-1),
                        neg_disentangled_i2t,
                        reduction='batchmean',
                        log_target=False
                    )
                    
                    # 教师到学生损失
                    loss_t2i = F.kl_div(
                        F.log_softmax(scaled_logits_t, dim=-1),
                        neg_disentangled_t2i,
                        reduction='batchmean',
                        log_target=False
                    )
                    
                    softclip_loss = (loss_i2t + loss_t2i) / 2
                    dmd_losses.append(softclip_loss)

            dmd_loss = sum(dmd_losses) if len(dmd_losses) > 0 else torch.tensor(0.0).to(matching_hidden_states.device)

            losses['loss_soft'] = dmd_loss 
                
        return losses
    
    def loss_by_feat(
        self,
        all_layers_cls_scores: Tensor,
        all_layers_bbox_preds: Tensor,
        enc_cls_scores: Tensor,
        enc_bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        dn_meta: Dict[str, int],
        batch_distill_instances = None,
        batch_gt_instances_ignore: OptInstanceList = None
    ) -> Dict[str, Tensor]:
        """Loss function.

        Args:
            all_layers_cls_scores (Tensor): Classification scores of all
                decoder layers, has shape (num_decoder_layers, bs,
                num_queries_total, cls_out_channels), where
                `num_queries_total` is the sum of `num_denoising_queries`
                and `num_matching_queries`.
            all_layers_bbox_preds (Tensor): Regression outputs of all decoder
                layers. Each is a 4D-tensor with normalized coordinate format
                (cx, cy, w, h) and has shape (num_decoder_layers, bs,
                num_queries_total, 4).
            enc_cls_scores (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_bbox_preds (Tensor): The proposal generate from the encode
                feature map, has shape (bs, num_feat_points, 4) with the last
                dimension arranged as (cx, cy, w, h).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            dn_meta (Dict[str, int]): The dictionary saves information about
                group collation, including 'num_denoising_queries' and
                'num_denoising_groups'. It will be used for split outputs of
                denoising and matching parts and loss calculation.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """

        # ---------- 关键修改：过滤出 only seen ----------
        # batch_distill_instances_seen = []
        # for inst in batch_distill_instances:
        #     # 仅保留 label < det_classes 的目标
        #     mask = inst.labels < self.det_classes
        #     batch_distill_instances_seen.append(inst[mask])   # mmdet 的 InstanceData 支持索引
        
        # batch_gt_instances_seen = []
        # for inst in batch_gt_instances:
        #     # 仅保留 label < det_classes 的目标
        #     mask = inst.labels < self.det_classes
        #     batch_gt_instances_seen.append(inst[mask])   # mmdet 的 InstanceData 支持索引
        # -----------------------------------------------

        # extract denoising and matching part of outputs
        (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
         all_layers_denoising_cls_scores, all_layers_denoising_bbox_preds) = \
            self.split_outputs(
                all_layers_cls_scores, all_layers_bbox_preds, dn_meta)

        loss_dict = super(DeformableDETRHead, self).loss_by_feat(
            all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
            batch_distill_instances, batch_img_metas, batch_gt_instances_ignore)
        # NOTE DETRHead.loss_by_feat but not DeformableDETRHead.loss_by_feat
        # is called, because the encoder loss calculations are different
        # between DINO and DeformableDETR.

        # loss of proposal generated from encode feature map.
        if enc_cls_scores is not None:
            # NOTE The enc_loss calculation of the DINO is
            # different from that of Deformable DETR.
            enc_loss_cls, enc_losses_bbox, enc_losses_iou = \
                self.loss_by_feat_single(
                    enc_cls_scores, enc_bbox_preds,
                    batch_gt_instances=batch_gt_instances,# if 'recall' in self.mode else batch_distill_instances,
                    #batch_gt_instances=batch_distill_instances,
                    batch_img_metas=batch_img_metas)
            loss_dict['enc_loss_cls'] = enc_loss_cls
            loss_dict['enc_loss_bbox'] = enc_losses_bbox
            loss_dict['enc_loss_iou'] = enc_losses_iou

        if all_layers_denoising_cls_scores is not None:
            # calculate denoising loss from all decoder layers
            dn_losses_cls, dn_losses_bbox, dn_losses_iou = self.loss_dn(
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds,
                batch_gt_instances=batch_gt_instances,
                batch_img_metas=batch_img_metas,
                dn_meta=dn_meta)
            # collate denoising loss
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            loss_dict['dn_loss_iou'] = dn_losses_iou[-1]
            for num_dec_layer, (loss_cls_i, loss_bbox_i, loss_iou_i) in \
                    enumerate(zip(dn_losses_cls[:-1], dn_losses_bbox[:-1],
                                  dn_losses_iou[:-1])):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                loss_dict[f'd{num_dec_layer}.dn_loss_iou'] = loss_iou_i
        
        
        return loss_dict
    
    def predict(self,
                hidden_states: Tensor,
                references: List[Tensor],
                batch_data_samples: SampleList,
                rescale: bool = True) -> InstanceList:
        """Perform forward propagation and loss calculation of the detection
        head on the queries of the upstream network.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, num_queries, bs, dim).
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries, 4) when `as_two_stage` of the detector is `True`,
                otherwise (bs, num_queries, 2). Each `inter_reference` has
                shape (bs, num_queries, 4) when `with_box_refine` of the
                detector is `True`, otherwise (bs, num_queries, 2). The
                coordinates are arranged as (cx, cy) when the last dimension is
                2, and (cx, cy, w, h) when it is 4.
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool, optional): If `True`, return boxes in original
                image space. Defaults to `True`.

        Returns:
            list[obj:`InstanceData`]: Detection results of each image
            after the post process.
        """
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]

        outs = self(hidden_states, references)

        # for lwf
        all_cls_scores, all_bbox_preds = outs
        self.cls_logits = all_cls_scores[-1]  # shape: [bs, num_queries, num_classes]
        self.reg_logits = all_bbox_preds[-1]  # shape: [bs, num_queries, 4]
        self.all_cls_logits = all_cls_scores  # shape: [num_dec, bs, num_queries, num_classes]
        self.all_reg_logits = all_bbox_preds  # shape: [num_dec, bs, num_queries, 4]
        self.semantic_queries = hidden_states[-1] # shape: [bs, num_queries, d]

        predictions = self.predict_by_feat(
            *outs, batch_img_metas=batch_img_metas, rescale=rescale)
        return predictions

@MODELS.register_module()
class DCADINOHead(DINOHead):
    """

    Args:
        teacher_checkpoint (str): Path to the pretrained teacher checkpoint for old classes.
        lambda_lwf (float): Weight for the distillation loss term.
        temperature (float): Temperature for soften logits.
        num_old_classes (int): Number of old classes to preserve.
    """
    def __init__(self,
                 *args,
                 mode,
                 **kwargs):
        super().__init__(*args, **kwargs)

        # for lwf/ewc/cls_reg_distill
        self.lambda_distill = 1
        self.temperature = 2
        
        # for dkd
        self.iou_thresh = 0.7
        self.score_thresh = 0.3
        self.topk      =  10
        self.beta = 0.5
        self.mode = mode

        self.proj = nn.Linear(256, 256)
    
    def forward(self, hidden_states: Tensor,
                references: List[Tensor],
                semantic_hidden_states, 
                semantic_query) -> Tuple[Tensor, Tensor]:
        """Forward function.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, bs, num_queries, dim).
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries, 4) when `as_two_stage` of the detector is `True`,
                otherwise (bs, num_queries, 2). Each `inter_reference` has
                shape (bs, num_queries, 4) when `with_box_refine` of the
                detector is `True`, otherwise (bs, num_queries, 2). The
                coordinates are arranged as (cx, cy) when the last dimension is
                2, and (cx, cy, w, h) when it is 4.
            semantic_query: B * K * 256

        Returns:
            tuple[Tensor]: results of head containing the following tensor.

            - all_layers_outputs_classes (Tensor): Outputs from the
              classification head, has shape (num_decoder_layers, bs,
              num_queries, cls_out_channels).
            - all_layers_outputs_coords (Tensor): Sigmoid outputs from the
              regression head with normalized coordinate format (cx, cy, w,
              h), has shape (num_decoder_layers, bs, num_queries, 4) with the
              last dimension arranged as (cx, cy, w, h).
        """
        all_layers_outputs_classes = []
        all_layers_outputs_coords = []

        for layer_id in range(hidden_states.shape[0]):
            reference = inverse_sigmoid(references[layer_id])
            # NOTE The last reference will not be used.
            hidden_state = hidden_states[layer_id]
            semantic_hidden_state = semantic_hidden_states[layer_id]
            proj_hidden_state = self.proj(semantic_hidden_states[layer_id]) # B * N * 256
            outputs_class = self.cls_branches[layer_id](semantic_hidden_state) # B * N * K
            sigmoid_outputs_class = outputs_class.sigmoid()
            result = proj_hidden_state @ semantic_query.transpose(1, 2) #  B * N * K
            hebing_result = sigmoid_outputs_class * self.beta + result * (1 - self.beta)
            outputs_class = inverse_sigmoid(hebing_result)

            tmp_reg_preds = self.reg_branches[layer_id](hidden_state)
            if reference.shape[-1] == 4:
                # When `layer` is 0 and `as_two_stage` of the detector
                # is `True`, or when `layer` is greater than 0 and
                # `with_box_refine` of the detector is `True`.
                tmp_reg_preds += reference
            else:
                # When `layer` is 0 and `as_two_stage` of the detector
                # is `False`, or when `layer` is greater than 0 and
                # `with_box_refine` of the detector is `False`.
                assert reference.shape[-1] == 2
                tmp_reg_preds[..., :2] += reference
            outputs_coord = tmp_reg_preds.sigmoid()
            all_layers_outputs_classes.append(outputs_class)
            all_layers_outputs_coords.append(outputs_coord)

        all_layers_outputs_classes = torch.stack(all_layers_outputs_classes)
        all_layers_outputs_coords = torch.stack(all_layers_outputs_coords)

        return all_layers_outputs_classes, all_layers_outputs_coords
    
    def loss(self, hidden_states: Tensor, references: List[Tensor],
             semantic_hidden_states, semantic_references, semantic_query,
             enc_outputs_class: Tensor, enc_outputs_coord: Tensor,
             batch_data_samples: SampleList, dn_meta: Dict[str, int]) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the queries of the upstream network.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, bs, num_queries_total,
                dim), where `num_queries_total` is the sum of
                `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries_total, 4) and each `inter_reference` has shape
                (bs, num_queries, 4) with the last dimension arranged as
                (cx, cy, w, h).
            enc_outputs_class (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_outputs_coord (Tensor): The proposal generate from the
                encode feature map, has shape (bs, num_feat_points, 4) with the
                last dimension arranged as (cx, cy, w, h).
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            dict: A dictionary of loss components.
        """
        batch_gt_instances = []
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)

        outs = self(hidden_states, references)

        loss_inputs = outs + (enc_outputs_class, enc_outputs_coord,
                              batch_gt_instances, batch_img_metas, dn_meta)
        
        losses = self.loss_by_feat(*loss_inputs)

        return losses


@MODELS.register_module()
class DyQDINOHead(DINOHead):
    """

    Args:
        teacher_checkpoint (str): Path to the pretrained teacher checkpoint for old classes.
        lambda_lwf (float): Weight for the distillation loss term.
        temperature (float): Temperature for soften logits.
        num_old_classes (int): Number of old classes to preserve.
    """
    def __init__(self,
                 *args,
                 old_phases,
                 class_nums,
                 **kwargs):
        super().__init__(*args, **kwargs)

        # for lwf/ewc/cls_reg_distill
        self.lambda_distill = 1
        self.temperature = 2
        
        # for dkd
        self.iou_thresh = 0.7
        self.score_thresh = 0.4
        self.topk      =  10
        self.beta = 0.5
        self.old_phases = old_phases # t-1
        self.class_nums = class_nums # t
    
    
    def loss(self, head_inputs_dict_list,
             batch_data_samples: SampleList) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the queries of the upstream network.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, bs, num_queries_total,
                dim), where `num_queries_total` is the sum of
                `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries_total, 4) and each `inter_reference` has shape
                (bs, num_queries, 4) with the last dimension arranged as
                (cx, cy, w, h).
            enc_outputs_class (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_outputs_coord (Tensor): The proposal generate from the
                encode feature map, has shape (bs, num_feat_points, 4) with the
                last dimension arranged as (cx, cy, w, h).
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            dict: A dictionary of loss components.
        """
        batch_gt_instances = []
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)
        
        old_head_inputs_dicts, cur_head_inputs_dict = head_inputs_dict_list[:self.old_phases], head_inputs_dict_list[-1]
        dyq_weights = [x / sum(self.class_nums) for x in self.class_nums]

        # cur gt loss
        outs = self(cur_head_inputs_dict['hidden_states'], cur_head_inputs_dict['references'])

        cur_loss_inputs = outs + (cur_head_inputs_dict['enc_outputs_class'], cur_head_inputs_dict['enc_outputs_coord'],
                              batch_gt_instances, batch_img_metas, cur_head_inputs_dict['dn_meta'], batch_gt_instances)
        
        cur_loss = self.loss_by_feat(*cur_loss_inputs)


        old_losses = []
        # prev old teacher loss
        for old_head_inputs_dict, teacher_cls_logits, teacher_reg_logits in zip(old_head_inputs_dicts, self.teacher_cls_logits, self.teacher_reg_logits):

            outs = self(old_head_inputs_dict['hidden_states'], old_head_inputs_dict['references'])

            all_cls_scores, all_bbox_preds = outs
            self.cls_logits = all_cls_scores[-1]  # shape: [bs, num_queries, num_classes]

            # 3) 构造 distill_instances：对每张图old-pseudo
            batch_distill = []

            for i, ds in enumerate(batch_data_samples):

                h, w = ds.metainfo['img_shape'][:2]  # 高、宽
                # new GT
                gt = ds.gt_instances
                gt_bboxes = gt.bboxes              # (M,4) xyxy
                gt_labels = gt.labels              # (M,)

                # old teacher

                # teacher logits 直接做筛选
                logits = teacher_cls_logits[i]            # (N, C)
                
                probs = F.softmax(logits, dim=1)
                scores, labels = probs.max(dim=1)

                # label thre
                keep = torch.zeros_like(labels, dtype=torch.bool)
                keep |= (labels < self.num_old_classes)

                if hasattr(self, 'prev_unseen_to_cur_unseen'):
                    map_keys = list(self.prev_unseen_to_cur_unseen.keys())
                    mask_mapped = torch.isin(labels, torch.tensor(map_keys, device=labels.device))
                    keep |= mask_mapped
                    # 对于被映射的 label，我们进行替换；否则保持原值
                    mapped_labels = []
                    for label in labels:
                        label_int = label.item()
                        if label_int in self.prev_unseen_to_cur_unseen:
                            mapped_labels.append(self.prev_unseen_to_cur_unseen[label_int][0])
                        else:
                            mapped_labels.append(label_int)

                    labels = torch.tensor(mapped_labels, device=labels.device)

                scores = scores[keep]
                labels = labels[keep]

                fg_mask = scores > self.score_thresh  # 生成一个布尔张量，其中scores大于0.4的位置为True
                idx_fg = fg_mask.nonzero(as_tuple=False).squeeze(1)

                # IoU 过滤
                pseudo_xy = bbox_cxcywh_to_xyxy(teacher_reg_logits[i][idx_fg])

                # 反归一化
                factor = pseudo_xy.new_tensor([w, h, w, h]).unsqueeze(0)  # [1,4]
                pseudo_xy_abs = pseudo_xy * factor

                if pseudo_xy_abs.numel() > 0 and gt_bboxes.numel() > 0:
                    iou = box_iou(pseudo_xy_abs, gt_bboxes)
                    keep = iou.max(dim=1)[0] <= self.iou_thresh
                    cand = idx_fg[keep]
                else:
                    cand = torch.empty(0, dtype=torch.long, device=self.cls_logits.device)

                pseudo_xy = bbox_cxcywh_to_xyxy(teacher_reg_logits[i][cand])
                old_pseudo_bboxes = pseudo_xy * factor
                old_pseudo_labels = labels[cand]           # old-class ids

                inst = InstanceData(bboxes=old_pseudo_bboxes, labels=old_pseudo_labels)
                batch_distill.append(inst)
            
            old_loss_inputs = outs + (old_head_inputs_dict['enc_outputs_class'], old_head_inputs_dict['enc_outputs_coord'],
                                batch_gt_instances, batch_img_metas, old_head_inputs_dict['dn_meta'], batch_distill)
            
            old_loss = self.loss_by_feat(*old_loss_inputs)

            old_losses.append(old_loss)

        losses = defaultdict()

        for k, v in cur_loss.items():
            losses[k] = v * dyq_weights[-1]

        for t in range(self.old_phases):
            old_loss = old_losses[t]
            for k, v in old_loss.items():
                losses[k] += v * dyq_weights[t]

        return losses
    
    def loss_by_feat(
        self,
        all_layers_cls_scores: Tensor,
        all_layers_bbox_preds: Tensor,
        enc_cls_scores: Tensor,
        enc_bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        dn_meta: Dict[str, int],
        batch_distill_instances = None,
        batch_gt_instances_ignore: OptInstanceList = None
    ) -> Dict[str, Tensor]:
        """Loss function.

        Args:
            all_layers_cls_scores (Tensor): Classification scores of all
                decoder layers, has shape (num_decoder_layers, bs,
                num_queries_total, cls_out_channels), where
                `num_queries_total` is the sum of `num_denoising_queries`
                and `num_matching_queries`.
            all_layers_bbox_preds (Tensor): Regression outputs of all decoder
                layers. Each is a 4D-tensor with normalized coordinate format
                (cx, cy, w, h) and has shape (num_decoder_layers, bs,
                num_queries_total, 4).
            enc_cls_scores (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_bbox_preds (Tensor): The proposal generate from the encode
                feature map, has shape (bs, num_feat_points, 4) with the last
                dimension arranged as (cx, cy, w, h).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            dn_meta (Dict[str, int]): The dictionary saves information about
                group collation, including 'num_denoising_queries' and
                'num_denoising_groups'. It will be used for split outputs of
                denoising and matching parts and loss calculation.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        # extract denoising and matching part of outputs
        (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
         all_layers_denoising_cls_scores, all_layers_denoising_bbox_preds) = \
            self.split_outputs(
                all_layers_cls_scores, all_layers_bbox_preds, dn_meta)

        loss_dict = super(DeformableDETRHead, self).loss_by_feat(
            all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
            batch_distill_instances, batch_img_metas, batch_gt_instances_ignore)
        # NOTE DETRHead.loss_by_feat but not DeformableDETRHead.loss_by_feat
        # is called, because the encoder loss calculations are different
        # between DINO and DeformableDETR.

        # loss of proposal generated from encode feature map.
        if enc_cls_scores is not None:
            # NOTE The enc_loss calculation of the DINO is
            # different from that of Deformable DETR.
            enc_loss_cls, enc_losses_bbox, enc_losses_iou = \
                self.loss_by_feat_single(
                    enc_cls_scores, enc_bbox_preds,
                    batch_gt_instances=batch_gt_instances,
                    #batch_gt_instances=batch_distill_instances,
                    batch_img_metas=batch_img_metas)
            loss_dict['enc_loss_cls'] = enc_loss_cls
            loss_dict['enc_loss_bbox'] = enc_losses_bbox
            loss_dict['enc_loss_iou'] = enc_losses_iou

        if all_layers_denoising_cls_scores is not None:
            # calculate denoising loss from all decoder layers
            dn_losses_cls, dn_losses_bbox, dn_losses_iou = self.loss_dn(
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds,
                batch_gt_instances=batch_gt_instances,
                batch_img_metas=batch_img_metas,
                dn_meta=dn_meta)
            # collate denoising loss
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            loss_dict['dn_loss_iou'] = dn_losses_iou[-1]
            for num_dec_layer, (loss_cls_i, loss_bbox_i, loss_iou_i) in \
                    enumerate(zip(dn_losses_cls[:-1], dn_losses_bbox[:-1],
                                  dn_losses_iou[:-1])):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                loss_dict[f'd{num_dec_layer}.dn_loss_iou'] = loss_iou_i
        
        
        return loss_dict
    
    def predict(self,
                head_inputs_dict_list,
                batch_data_samples: SampleList,
                rescale: bool = True) -> InstanceList:
        """Perform forward propagation and loss calculation of the detection
        head on the queries of the upstream network.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, num_queries, bs, dim).
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries, 4) when `as_two_stage` of the detector is `True`,
                otherwise (bs, num_queries, 2). Each `inter_reference` has
                shape (bs, num_queries, 4) when `with_box_refine` of the
                detector is `True`, otherwise (bs, num_queries, 2). The
                coordinates are arranged as (cx, cy) when the last dimension is
                2, and (cx, cy, w, h) when it is 4.
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool, optional): If `True`, return boxes in original
                image space. Defaults to `True`.

        Returns:
            list[obj:`InstanceData`]: Detection results of each image
            after the post process.
        """
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]

        final_cls_out, final_box_out = [], []
        total_cls_out, total_box_out = [], []


        for i, head_inputs_dict in enumerate(head_inputs_dict_list):
            outs = self(head_inputs_dict['hidden_states'], head_inputs_dict['references'])
            this_cls_out, this_box_out = outs # num_dec * num_query * bs * dim
            if i == len(head_inputs_dict_list) - 1:
                final_cls_out.append(this_cls_out)
                final_box_out.append(this_box_out)
            total_cls_out.append(this_cls_out[-1])
            total_box_out.append(this_box_out[-1])

        self.total_cls_logits = total_cls_out
        self.total_reg_logits = total_box_out

        cls_out = torch.cat(final_cls_out, dim=1)
        box_out = torch.cat(final_box_out, dim=1)

        outs = (cls_out, box_out)

        predictions = self.predict_by_feat(
            *outs, batch_img_metas=batch_img_metas, rescale=rescale)
        return predictions