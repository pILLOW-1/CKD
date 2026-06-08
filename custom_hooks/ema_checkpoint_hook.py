from mmengine.hooks import CheckpointHook
from mmengine.registry import HOOKS

@HOOKS.register_module()
class EMACheckpointHook(CheckpointHook):
    """扩展 CheckpointHook，支持保存 ema_state_dict 到 checkpoint 中."""

    def _save_checkpoint(self, runner):
        # 标准保存
        checkpoint = super()._save_checkpoint(runner)

        # 如果使用了 EMAHook 并且模型有 .ema_model 属性，就添加进去
        if getattr(runner, 'ema_model', None) is not None:
            checkpoint['ema_state_dict'] = runner.ema_model.state_dict()
            runner.logger.info('✅ EMA weights saved to checkpoint.')

        return checkpoint
