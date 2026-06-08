# 文件路径: mmdet/custom_hooks/my_hooks.py

import torch
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.registry import HOOKS
import nltk
from nltk.corpus import wordnet as wn
import pdb
# from mmdet.apis import MMDistributedDataParallel
# from torch.nn.parallel import DistributedDataParallel

def get_most_similar_seen(label, seen_categories, threshold=0.5):
    """返回与 label 最相似的 seen 类别，如果相似度超过 threshold"""
    max_sim = 0
    most_similar = None
    label_synsets = wn.synsets(label, pos=wn.NOUN)
    if not label_synsets:
        return (None, None)
    label_syn = label_synsets[0]
    for seen in seen_categories:
        seen_synsets = wn.synsets(seen, pos=wn.NOUN)
        if not seen_synsets:
            continue
        sim = label_syn.wup_similarity(seen_synsets[0])
        if sim and sim > max_sim:
            max_sim = sim
            most_similar = seen
    return (most_similar, max_sim) if max_sim >= threshold else (None, None)


@HOOKS.register_module()
class LoadPartialClsHeadHook(Hook):
    def __init__(self, num_old_classes, det_classes, use_dino=True, use_unseen = False, num_cur_gt_classes = None, num_prev_seen_classes=None, new_classes=None, prev_unseen_weights=None, prev_unseen_classes=None, unseen_thre=0.5, frozen=False,  head_name='bbox_head.cls_branches', label_embedding_name='dn_query_generator.label_embedding', dyq_params=None):
        self.num_old_classes = num_old_classes
        self.num_prev_seen_classes = num_prev_seen_classes
        self.num_cur_gt_classes = num_cur_gt_classes
        self.head_name = head_name
        self.frozen = frozen
        self.label_embedding_name = label_embedding_name
        self.prev_unseen_weights = prev_unseen_weights
        self.prev_unseen_classes2id = []
        self.unseen_thre = unseen_thre
        self.det_classes = det_classes
        self.use_unseen = use_unseen
        self.use_dino = use_dino

        if new_classes:
            self.new_id2classes = {index: value for index, value in enumerate(new_classes)}
            self.new_classes_len = len(new_classes)

        if prev_unseen_classes:
            self.prev_unseen_classes = prev_unseen_classes
            for this_prev_unseen_classes in prev_unseen_classes:
                self.prev_unseen_classes2id.append({value: index for index, value in enumerate(this_prev_unseen_classes)})
            self.phase = len(prev_unseen_classes)
        
        if num_cur_gt_classes:
            self.num_det_classes = self.num_old_classes + self.num_cur_gt_classes # 70 + 10
            self.prev_unseen_to_cur = {}
        
        self.dyq_params = dyq_params
        if self.dyq_params is not None:
            self.teacher_is_base = dyq_params['teacher_is_base']
            self.query_embeddings_name = 'query_embeddings'
            self.old_phases = dyq_params['old_phases']
            self.query_path = dyq_params['query_path']
            self.is_training = dyq_params['is_training']

    def after_load_checkpoint(self, runner: Runner, checkpoint: dict) -> None:
        model = runner.model
        state_dict = checkpoint['state_dict']

        runner.model.module.bbox_head.det_classes = self.det_classes

        if self.prev_unseen_weights:
            head_unseen_weights = []
            head_unseen_biases = []
            label_unseen_weights = []
            for t in range(self.phase):
                unseen_weight = self.prev_unseen_weights[t]
                total_weight = torch.load(unseen_weight)['state_dict']
                this_head_unseen_weights = []
                this_head_unseen_biases = []
                for i in range(7):
                    this_head_unseen_weights.append(total_weight[self.head_name + f'.{i}.weight'][self.num_prev_seen_classes[t]:])
                    this_head_unseen_biases.append(total_weight[self.head_name + f'.{i}.bias'][self.num_prev_seen_classes[t]:])
                head_unseen_weights.append(this_head_unseen_weights)
                head_unseen_biases.append(this_head_unseen_biases)
                label_unseen_weights.append(total_weight[self.label_embedding_name + '.weight'][self.num_prev_seen_classes[t]:])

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
        
        # tailored for dino cls branches, because there are six levels
        num_layers = 7 if self.use_dino else 6
        for i in range(num_layers):
            head_name = self.head_name + f'.{str(i)}'
            fc_cls = get_attr_by_path(model, head_name)
            old_weight = state_dict.get(f'{head_name}.weight', None)
            old_bias = state_dict.get(f'{head_name}.bias', None)

            if old_weight is None and old_bias is None:
                print(f'[Hook] Warning: Could not find {head_name} in checkpoint.')
                return

            num_loaded = self.num_old_classes
            print(f'[Hook] Loading first {num_loaded} classes from {head_name}.')

            fc_cls.weight.data[:num_loaded] = old_weight[:num_loaded]
            fc_cls.bias.data[:num_loaded] = old_bias[:num_loaded]

            if self.use_unseen:
                fc_cls.weight.data[num_loaded:] = old_weight[-1].expand_as(fc_cls.weight.data[num_loaded:])
                fc_cls.bias.data[num_loaded:] = old_bias[-1].expand_as(fc_cls.bias.data[num_loaded:])

            fc_cls.weight.requires_grad = True
            fc_cls.bias.requires_grad = True

            if self.prev_unseen_weights:
                for j in range(self.new_classes_len):
                    this_new_class = self.new_id2classes[j]
                    j_unseen_weight = []
                    j_unseen_bias = []
                    for t in range(self.phase):
                        t_prev_unseen_classes = self.prev_unseen_classes[t]
                        most_sim_class, _ = get_most_similar_seen(this_new_class, t_prev_unseen_classes, threshold=self.unseen_thre)
                        if most_sim_class:
                            index = self.prev_unseen_classes2id[t][most_sim_class]
                            most_sim_unseen_weight = head_unseen_weights[t][i][index]
                            most_sim_unseen_bias = head_unseen_biases[t][i][index]
                            j_unseen_weight.append(most_sim_unseen_weight)
                            j_unseen_bias.append(most_sim_unseen_bias)
                    if len(j_unseen_weight) > 0:
                        fc_cls.weight.data[num_loaded + j] = sum(j_unseen_weight) / len(j_unseen_weight)
                        fc_cls.bias.data[num_loaded + j] = sum(j_unseen_bias) / len(j_unseen_bias)
            
            if self.num_cur_gt_classes:
                for j in range(self.new_classes_len):
                    #if j >= self.num_cur_gt_classes:
                    this_new_class = self.new_id2classes[j]
                    t_prev_unseen_classes = self.prev_unseen_classes[self.phase - 1]
                    most_sim_class, max_sim = get_most_similar_seen(this_new_class, t_prev_unseen_classes, threshold=self.unseen_thre)
                    if most_sim_class:
                        index = self.prev_unseen_classes2id[self.phase - 1][most_sim_class]
                        #cur_unseen_label_index = self.num_det_classes + j - self.num_cur_gt_classes
                        cur_label_index = self.num_old_classes + j
                        prev_unseen_label_index = self.num_old_classes + index
                        if prev_unseen_label_index not in self.prev_unseen_to_cur:
                            self.prev_unseen_to_cur[prev_unseen_label_index] = (cur_label_index, max_sim)
                        else:
                            existing_cur_label_index, existing_max_sim = self.prev_unseen_to_cur[prev_unseen_label_index]
                            if max_sim > existing_max_sim:
                                self.prev_unseen_to_cur[prev_unseen_label_index] = (cur_label_index, max_sim)
                
                runner.model.module.bbox_head.prev_unseen_to_cur = self.prev_unseen_to_cur

            if self.frozen:

                fc_cls.weight.register_hook(self.freeze_partial_grad)
                fc_cls.bias.register_hook(self.freeze_partial_grad)

            print(f'[Hook] Successfully loaded weights and registered freeze hook for first {num_loaded} classes for cls_branch.')
        
        # label_embedding
        if self.use_dino:
            label_embedding_name = self.label_embedding_name
            label_embedding = get_attr_by_path(model, label_embedding_name)
            old_weight = state_dict.get(f'{label_embedding_name}.weight', None)

            if old_weight is None:
                print(f'[Hook] Warning: Could not find {label_embedding_name} in checkpoint.')
                return

            num_loaded = self.num_old_classes
            print(f'[Hook] Loading first {num_loaded} classes from {label_embedding_name}.')

            label_embedding.weight.data[:num_loaded] = old_weight[:num_loaded]
            if self.use_unseen:
                label_embedding.weight.data[num_loaded:] = old_weight[-1].expand_as(label_embedding.weight.data[num_loaded:])
            label_embedding.weight.requires_grad = True

        if self.prev_unseen_weights:
            for j in range(self.new_classes_len):
                this_new_class = self.new_id2classes[j]
                j_unseen_weight = []
                for t in range(self.phase):
                    t_prev_unseen_classes = self.prev_unseen_classes[t]
                    most_sim_class, _ = get_most_similar_seen(this_new_class, t_prev_unseen_classes, threshold=self.unseen_thre)
                    if most_sim_class:
                        index = self.prev_unseen_classes2id[t][most_sim_class]
                        most_sim_unseen_weight = label_unseen_weights[t][index]
                        j_unseen_weight.append(most_sim_unseen_weight)
                if len(j_unseen_weight) > 0:
                    label_embedding.weight.data[num_loaded + j] = sum(j_unseen_weight) / len(j_unseen_weight)

        if self.frozen:
            label_embedding.weight.register_hook(self.freeze_partial_grad)
        
        if self.dyq_params is not None:
            # for t in range(self.old_phases + 1):
            #     query_embeddings_name = self.query_embeddings_name + f'.{str(t)}'
            #     if self.teacher_is_base:
            #         old_weight = state_dict.get(f'query_embedding.weight', None)
            #         old_weight = torch.nn.Parameter(old_weight)
            #     else:
            #         if t < self.old_phases:
            #             old_weight = state_dict.get(f'{query_embeddings_name}.weight', None)
                
            #     query_embedding = get_attr_by_path(model, query_embeddings_name)

            #     if t < self.old_phases:
            #         #query_embedding.weight.requires_grad = False
            #         query_embedding.weight = old_weight
            #         #query_embedding.weight.register_hook(self.freeze_full_grad)
                
            #     query_embedding.weight.requires_grad = True

            query_embeddings_name = self.query_embeddings_name
            query_embedding = get_attr_by_path(model, query_embeddings_name)

            if self.is_training:
                if self.teacher_is_base:
                    old_weight = state_dict.get(f'query_embedding.weight', None)
                    old_weight = torch.nn.Parameter(old_weight)
                    query_embedding[0].weight = old_weight
                    
                else:
                    old_weights = torch.load(self.query_path)['query_embeddings']
                    for t in range(self.old_phases):
                        query_embedding[t].weight = old_weights[t].weight

                query_embedding[-1].weight.requires_grad = True
                for t in range(self.old_phases):
                    query_embedding[t].weight.requires_grad = False
            else:
                old_weights = torch.load(self.query_path)['query_embeddings']
                for t in range(self.old_phases+1):
                    query_embedding[t].weight = old_weights[t].weight

        print(f'[Hook] Successfully loaded weights and registered freeze hook for first {num_loaded} classes for query&label embedding.')
    
    # 屏蔽梯度（冻结）
    def freeze_partial_grad(self, grad):
        frozen = torch.zeros_like(grad[:self.num_old_classes])
        return torch.cat([frozen, grad[self.num_old_classes:]], dim=0)
    
    def freeze_full_grad(self, grad):
        frozen = torch.zeros_like(grad)
        return frozen
    


