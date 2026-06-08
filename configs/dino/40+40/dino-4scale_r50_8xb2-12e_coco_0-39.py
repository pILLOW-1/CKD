_base_ = '../dino-4scale_r50_8xb2-12e_coco.py'
from configs.dino.metainfo.train_0_39_metainfo import train_metainfo
model = dict(
    bbox_head=dict(
        # type='CONDINOHead',
        # mode='general',
        num_classes=40
    )
)
data_root = '/home/ct/data/sjl/datasets/coco/'

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        ann_file='my_annotations/40+40/instances_train2017_0-39.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        # ann_file='my_annotations/40+40/instances_val2017_0-39.json',
        # data_prefix=dict(img=data_root + 'images/val2017/'),
        ann_file='my_annotations/40+40/instances_train2017_40-79.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=True,
)) 


val_evaluator = dict(
    type='CocoMetric',
    # ann_file=data_root + 'my_annotations/40+40/instances_val2017_0-39.json',
    ann_file=data_root + 'my_annotations/40+40/instances_train2017_40-79.json',
    metric='bbox',
    format_only=False)

test_dataloader = val_dataloader
test_evaluator = val_evaluator

custom_imports = dict(
    imports=['custom_hooks.PartialClsHeadHook', 'custom_hooks.dkd_hook'],
    allow_failed_imports=False
)

# custom_hooks = [
#     dict(
#         type='DKDHook',
#         ckpt_path=None,  # 旧任务模型路径
#         num_old_classes=0,        # 前 N 个类属于旧任务
#         det_classes=40#当前模型需要检测的类别
#     )
# ]

