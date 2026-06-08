from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.registry import HOOKS

@HOOKS.register_module()
class UnseenHook(Hook):
    def __init__(self, unseen_only_reg=False):
        self.unseen_only_reg = unseen_only_reg
    
    def after_load_checkpoint(self, runner: Runner, checkpoint: dict) -> None:

        runner.model.module.bbox_head.unseen_only_reg = self.unseen_only_reg
