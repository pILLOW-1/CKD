_base_ = '../dino-4scale_r50_8xb2-12e_coco.py'
load_from='./work_dirs/dino-4scale_r50_8xb2-12e_coco_dkd_2_6_6-7_qwen_only_hebing_soft/epoch_12.pth'
from configs.dino.metainfo.train_8_9_metainfo import train_metainfo

model = dict(
    bbox_head=dict(
        type='CONDINOHead',
        mode='general_dkd, soft, clip, cosine',
        num_classes=10
    )
)

data_root = '/home/ct/data/lwz/dataset/PIDray/'


train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        ann_file='annotations/class_incremental/2_6/train_positive_8-9_qwen_only_hebing.json',
        data_prefix=dict(img=data_root + 'train_imgs/'),
        test_mode=False,
))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        ann_file='annotations/class_incremental/2_6/test_positive_0-9.json',
        data_prefix=dict(img=data_root + 'test_imgs/'),
        # ann_file='my_annotations/70+10/instances_train2017_70-79.json',
        # data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=True,
))

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/class_incremental/2_6/test_positive_0-9.json',
    #ann_file=data_root + 'my_annotations/70+10/instances_train2017_70-79.json',
    metric='bbox',
    format_only=False)

test_dataloader = val_dataloader
test_evaluator = val_evaluator

custom_imports = dict(
    imports=['custom_hooks.PartialClsHeadHook', 'custom_hooks.dkd_hook', 'custom_hooks.dmd_hook'],
    allow_failed_imports=False
)

custom_hooks = [
    dict(
        type='LoadPartialClsHeadHook',
        num_old_classes=8,  
        det_classes=10,#当前模型需要检测的类别
        head_name='bbox_head.cls_branches'  # 默认分类头
    ),
    dict(
        type='DKDHook',
        ckpt_path='./work_dirs/dino-4scale_r50_8xb2-12e_coco_dkd_2_6_6-7_qwen_only_hebing_soft/epoch_12.pth',  # 旧任务模型路径
        num_old_classes=8,        # 前 N 个类属于旧任务
        prev_num_classes=8,
        det_classes=10#当前模型需要检测的类别
    ),
    dict(
        type='DMDHook',
        ckpt_path='./work_dirs/dino-4scale_r50_8xb2-12e_coco_dkd_2_6_6-7_qwen_only_hebing_soft/epoch_12.pth',  # 旧任务模型路径
        num_old_classes=8,        # 前 N 个类属于旧任务
        prev_num_classes=8,
        det_classes=10#当前模型需要检测的类别
    )
]