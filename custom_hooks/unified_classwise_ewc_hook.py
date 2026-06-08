import torch
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
import os
from mmengine.dist import is_main_process

@HOOKS.register_module()
class UnifiedClasswiseEWCHook(Hook):
    def __init__(self, ewc_info_path, lambda_ewc=1.0, num_old_classes=0):
        self.ewc_info_path = ewc_info_path
        self.lambda_ewc = lambda_ewc
        self.num_old_classes = num_old_classes
        self.fisher = {}
        self.params_star = {}

    def before_train(self, runner):

        if self.ewc_info_path is not None and os.path.exists(self.ewc_info_path):
            data = torch.load(self.ewc_info_path, map_location='cpu')
            self.params_star = data['params']
            self.fisher_star = data['fisher']
            # print(f'fisher.keys = {self.fisher_star.keys()}')
            # print(f'params.keys = {self.params_star.keys()}')
            print(f'[EWC] Loaded previous EWC info from {self.ewc_info_path}')
        
        self.device = next(runner.model.module.parameters()).device
    
    def before_train_iter(self, runner, batch_idx, data_batch):
        model = runner.model
        # 📌 应用 EWC 正则项
        if self.num_old_classes > 0:
            ewc_loss = torch.tensor(0.0).to(self.device)
            for name, param in model.named_parameters():

                if name not in self.fisher_star:
                    continue

                fisher_val = self.fisher_star[name].to(param.device)
                theta_star = self.params_star[name].to(param.device)

                # 分类头参数：只对前 N 类加正则
                if 'bbox_head.cls_branches' in name or 'label_embedding' in name:
                    if param.shape[0] >= self.num_old_classes:
                        fisher_val = fisher_val[:self.num_old_classes]
                        theta_star = theta_star[:self.num_old_classes]
                        param = param[:self.num_old_classes]
                    else:
                        print(f'[EWC] Warning: fc_cls size too small, skipping {name}')
                        continue
                else:
                    # 其他层全部保留
                    if param.shape != theta_star.shape:
                        print(f'[EWC] Skipping {name} due to shape mismatch: {param.shape} vs {theta_star.shape}')
                        continue

                ewc_loss += (fisher_val * (param - theta_star).pow(2)).sum()

            ewc_loss *= self.lambda_ewc
            
            runner.model.module.bbox_head.ewc_loss = ewc_loss


@HOOKS.register_module()
class UnifiedClasswiseEWCSaveHook(Hook):
    def __init__(self, ewc_save_path):
        self.ewc_save_path = ewc_save_path
        self.count = 0
    
    def before_train(self, runner):
        model = runner.model
        # 初始化 Fisher
        self.fisher = {
            name: torch.zeros_like(p)
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self.params = {
            name: p.clone().detach().cpu()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    def after_train_iter(self, runner, batch_idx, data_batch, outputs):
        self.count += 1
        model = runner.model
        for name, param in model.named_parameters():
            if param.grad is not None and name in self.fisher:
                self.fisher[name] += (param.grad.detach() ** 2)
    
    def after_train(self, runner):
        for name in self.fisher:
            self.fisher[name] /= max(self.count, 1)
        
        if is_main_process():
            torch.save({
                'fisher': self.fisher,
                'params': self.params
            }, self.ewc_save_path)

        
        print(f'[EWC] Saved Fisher info to {self.ewc_save_path}')




        