_base_ = '../dino-4scale_r50_8xb2-12e_coco.py'
from configs.dino.metainfo.train_0_7_metainfo import train_metainfo

model = dict(
    bbox_head=dict(
        num_classes=8,
    )
)

data_root = '/home/ct/data/lwz/dataset/PIDray/'


train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        ann_file='annotations/class_incremental/8+4/train_positive_0-7.json',
        data_prefix=dict(img=data_root + 'train_imgs/'),
        test_mode=False,
))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        # ann_file='annotations/class_incremental/8+4/test_positive_0-7.json',
        # data_prefix=dict(img=data_root + 'test_imgs/'),
        ann_file='annotations/class_incremental/8+1_4/train_positive_8-8.json',
        data_prefix=dict(img=data_root + 'train_imgs/'),
        test_mode=True,
))

val_evaluator = dict(
    type='CocoMetric',
    # ann_file=data_root + 'annotations/class_incremental/8+4/test_positive_0-7.json',
    ann_file=data_root + 'annotations/class_incremental/8+1_4/train_positive_8-8.json',
    metric='bbox',
    format_only=False)

test_dataloader = val_dataloader
test_evaluator = val_evaluator

custom_imports = dict(
    imports=['custom_hooks.PartialClsHeadHook', 'custom_hooks.dkd_hook'],
    allow_failed_imports=False
)

custom_hooks = [
    dict(
        type='DKDHook',
        ckpt_path=None,  # 旧任务模型路径
        num_old_classes=0,        # 前 N 个类属于旧任务
        prev_num_classes=0,
        det_classes=8#当前模型需要检测的类别
    )
]