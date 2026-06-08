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
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from scipy.spatial.distance import pdist, squareform
import random
from matplotlib.lines import Line2D # 用于自定义图注


@HOOKS.register_module()
class TestVisHook(Hook):
    def __init__(self, ckpt_path, num_old_classes, det_classes, prev_num_classes=None, vis_path=None):
        self.ckpt_path = ckpt_path
        self.num_old_classes = num_old_classes
        
        self.det_classes = det_classes
        #self.unseen_label = None
        # if unseen_label:
        #     with open(unseen_label, 'r') as f:
        #         self.unseen_label = json.load(f)
        self.prev_num_classes = prev_num_classes if num_old_classes > 0 else None

        if vis_path:
            os.makedirs(vis_path, exist_ok=True)
            self.vis_path = vis_path
        
        self.teacher_queries = defaultdict(list) # k: class label; v: [query,...]
        self.student_queries = defaultdict(list)

    def before_test(self, runner):

        self.device = next(runner.model.module.parameters()).device

        if self.num_old_classes > 0:
            # 💾 加载旧模型作为 teacher（只 forward，不训练）
            teacher_cfg = copy.deepcopy(runner.cfg)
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

            print(f'[TEST HOOK]: loading teacher {self.ckpt_path}')

        runner.model.module.bbox_head.det_classes = self.det_classes
    
    def before_test_iter(self, runner, batch_idx, data_batch):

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

                #breakpoint()

                runner.model.module.bbox_head.teacher_cls_logits = self.teacher.bbox_head.cls_logits
                runner.model.module.bbox_head.teacher_reg_logits = self.teacher.bbox_head.reg_logits
                runner.model.module.bbox_head.teacher_all_cls_logits = self.teacher.bbox_head.all_cls_logits
                runner.model.module.bbox_head.teacher_all_reg_logits = self.teacher.bbox_head.all_reg_logits

    
    def after_test_iter(self, runner, batch_idx, data_batch, outputs):
        """
        Args:
            runner (Runner): 运行器对象，包含了模型、数据加载器、日志记录器等。
            batch_idx (int): 当前测试迭代的索引。
            data_batch (dict or list): 模型输入的原始数据包。
            outputs (list): 模型推理后的输出结果（通常是 DetDataSample 的列表）。
        """

        student_semantic_queries = runner.model.module.bbox_head.semantic_queries # [bs, num_queries, dim]
        student_pos_label_list = runner.model.module.bbox_head.pos_label_list
        student_pos_inds_list = runner.model.module.bbox_head.pos_inds_list

        teacher_semantic_queries = runner.model.module.bbox_head.teacher_semantic_queries
        teacher_pos_label_list = runner.model.module.bbox_head.teacher_pos_label_list
        teacher_pos_inds_list = runner.model.module.bbox_head.teacher_pos_inds_list

        batch_size = student_semantic_queries.shape[0]

        for b_idx in range(batch_size):
            teacher_queries = defaultdict(list)
            student_queries = defaultdict(list)

            student_pos_labels = student_pos_label_list[b_idx]
            student_pos_inds = student_pos_inds_list[b_idx]
            teacher_pos_labels = teacher_pos_label_list[b_idx]
            teacher_pos_inds = teacher_pos_inds_list[b_idx]

            teacher_pos_semantic_queries = teacher_semantic_queries[b_idx, teacher_pos_inds, :]
            student_pos_semantic_queries = student_semantic_queries[b_idx, student_pos_inds, :]

            for teacher_pos_label, teacher_pos_semantic_query in \
                zip(teacher_pos_labels,  teacher_pos_semantic_queries):
                teacher_pos_label = teacher_pos_label.cpu().item()
                teacher_queries[teacher_pos_label].append(teacher_pos_semantic_query)
            
            for student_pos_label, student_pos_semantic_query in \
                zip(student_pos_labels,  student_pos_semantic_queries):
                student_pos_label = student_pos_label.cpu().item()
                student_queries[student_pos_label].append(student_pos_semantic_query)
            
            for label, teacher_query in teacher_queries.items():
                if len(teacher_query) > 0:
                    #teacher_query_proto = sum(teacher_query) / len(teacher_query)
                    #self.teacher_queries[label].append(teacher_query_proto)
                    self.teacher_queries[label].extend(teacher_query)
            
            for label, student_query in student_queries.items():
                if len(student_query) > 0:
                    # student_query_proto = sum(student_query) / len(student_query)
                    # self.student_queries[label].append(student_query_proto)
                    self.student_queries[label].extend(student_query)

    def after_test(self, runner):
        # start visualize
        # 1. T-sne可视化：每个类别的所有query映射到2维平面，不同类别的query赋予不同的颜色，teacher的query用叉表示，student的query用圆点表示；同时每个label能够计算出query的中心，将中心突出显示
        # 2. 距离矩阵可视化：分别为student和teacher计算每个label的query 中心，然后各自计算query_proto的欧式距离矩阵，将两个矩阵可视化在1张图里

        runner.logger.info("Generating final visualizations (Simplified Legend)...")
        
        max_n = 1000  # 每类采样点数
        
        def process_queries(query_dict, is_teacher=False):
            all_q, all_l, protos = [], [], {}
            for label, queries in query_dict.items():
                if len(queries) == 0: continue
                
                # 1. T-SNE 采样 (限制点数防止绘图崩溃)
                #sampled = random.sample(queries, min(len(queries), max_n))
                stacked_sampled = torch.stack(queries)
                normed_sampled = F.normalize(stacked_sampled, p=2, dim=-1).cpu().numpy()
                
                all_q.append(normed_sampled)
                all_l.extend([label] * len(normed_sampled))

                # 2. 计算 Prototype：先取平均(Mean)，后做正则化(Norm)
                all_queries_tensor = torch.stack(queries)  # [N, Dim]
                # 计算所有 query 的中心点 (Raw Mean)
                mean_query = torch.mean(all_queries_tensor, dim=0, keepdim=True)  # [1, Dim]
                # 对中心点进行 L2 正则化 (Norm)
                proto_normed = F.normalize(mean_query, p=2, dim=-1).cpu().numpy().flatten()
                protos[label] = proto_normed
                
            return all_q, all_l, protos

        s_q, s_l, s_protos = process_queries(self.student_queries, is_teacher=False)
        t_q, t_l, t_protos = process_queries(self.teacher_queries, is_teacher=True)

        if not s_q and not t_q:
            return

        # --- 1. T-SNE 可视化 (分为两个子图) ---
        # 必须合并后一起 fit_transform，确保两个子图的坐标系是一致的
        total_s_len = sum(len(x) for x in s_q)
        all_queries_np = np.concatenate(s_q + t_q, axis=0)
        all_labels_np = np.array(s_l + t_l)
        
        runner.logger.info("Running T-SNE on combined data...")
        tsne = TSNE(n_components=2, init='pca', random_state=42)
        queries_2d = tsne.fit_transform(all_queries_np)
        
        # 拆分坐标
        s_2d = queries_2d[:total_s_len]
        s_labels = all_labels_np[:total_s_len]
        t_2d = queries_2d[total_s_len:]
        t_labels = all_labels_np[total_s_len:]

        fig_tsne, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(20, 10))
        unique_labels = sorted(np.unique(all_labels_np))
        colors = plt.cm.get_cmap('tab20', len(unique_labels))
        color_map = {l: colors(i) for i, l in enumerate(unique_labels)}

        # 绘制 Teacher 子图
        for l in unique_labels:
            mask = (t_labels == l)
            if np.any(mask):
                ax_t.scatter(t_2d[mask, 0], t_2d[mask, 1], c=[color_map[l]], 
                             marker='x', s=20, alpha=0.6)
        ax_t.set_title("Teacher", fontsize=15)
        ax_t.axis('off')

        # 绘制 Student 子图
        for l in unique_labels:
            mask = (s_labels == l)
            if np.any(mask):
                ax_s.scatter(s_2d[mask, 0], s_2d[mask, 1], c=[color_map[l]], 
                             marker='o', s=15, alpha=0.4)
        ax_s.set_title("Student", fontsize=15)
        ax_s.axis('off')

        # 图注：仅说明 marker 含义
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='Student (o)',
                   markerfacecolor='gray', markersize=10),
            Line2D([0], [0], marker='x', color='gray', label='Teacher (x)',
                   linestyle='None', markersize=10)
        ]
        fig_tsne.legend(handles=legend_elements, loc='upper center', ncol=2, fontsize=12)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(self.vis_path, 'tsne_split.jpg'), dpi=300)
        plt.close()

        # --- 2. 距离矩阵可视化 (四周彻底去数字) ---
        sorted_labels = sorted(list(set(s_protos.keys()) & set(t_protos.keys())))
        
        # def get_dist_mat(protos_dict, labels):
        #     if not protos_dict: return np.zeros((1,1))
        #     feat_dim = list(protos_dict.values())[0].shape[0]
        #     list_feats = [protos_dict.get(l, np.zeros(feat_dim)) for l in labels]
        #     return squareform(pdist(np.array(list_feats), metric='euclidean'))

        def get_dist_mat(protos_dict, labels):
            if not protos_dict: 
                return np.zeros((1, 1))
            
            # 获取特征维度
            feat_dim = list(protos_dict.values())[0].shape[0]
            
            # 提取所有类别的原型向量 (Prototypes)
            # 注意：这些 protos 在 process_queries 中已经过 L2 归一化均值处理
            list_feats = [protos_dict.get(l, np.zeros(feat_dim)) for l in labels]
            
            # 使用 metric='cosine' 计算成对余弦距离
            # Cosine Distance = 1 - (u·v / (||u||*||v||))
            dist_vec = pdist(np.array(list_feats), metric='cosine')
            
            # 处理可能的 NaN (如果向量全为0)
            dist_vec = np.nan_to_num(dist_vec)
            
            return squareform(dist_vec)

        t_mat = get_dist_mat(t_protos, sorted_labels)
        s_mat = get_dist_mat(s_protos, sorted_labels)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # xticklabels=False, yticklabels=False 移除所有刻度文字
        sns.heatmap(t_mat, ax=ax1, annot=False, cmap='viridis', 
                    xticklabels=False, yticklabels=False)
        ax1.set_title("Teacher Distance")
        
        sns.heatmap(s_mat, ax=ax2, annot=False, cmap='viridis', 
                    xticklabels=False, yticklabels=False)
        ax2.set_title("Student Distance")

        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_path, 'distance_matrix_final.jpg'), dpi=300)
        plt.close()
