from mmengine.registry import HOOKS
from mmengine.hooks import Hook

@HOOKS.register_module()
class FreezeBackboneHook(Hook):

    def before_train(self, runner):
        model = runner.model.module
        for param in model.backbone.parameters():
            param.requires_grad = False
        model.backbone.eval()  # 关闭 BN 的统计和梯度
        print(f"Backbone frozen (no backward, eval mode).")
