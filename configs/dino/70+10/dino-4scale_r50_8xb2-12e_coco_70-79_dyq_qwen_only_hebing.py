_base_ = '../dino-4scale_r50_8xb2-12e_coco.py'
load_from='work_dirs/dino-4scale_r50_8xb2-12e_coco_0-69/epoch_12.pth'
from configs.dino.metainfo.train_70_79_qwen_iou_test_only_hebing_metainfo import train_metainfo

model = dict(
    type='DINO_DyQ',
    num_queries=900,
    old_phases=1,
    bbox_head=dict(
        type='DyQDINOHead',
        num_classes=80,
        old_phases=1,
        class_nums=[70, 10]
    )
)
data_root = '/home/ct/data/sjl/datasets/coco/'

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        ann_file='my_annotations_new/70+10/instances_train2017_70-79_qwen_iou_test_only_hebing.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        ann_file='my_annotations/instances_val2017.json',
        data_prefix=dict(img=data_root + 'images/val2017/'),
        test_mode=True,
)) 


val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'my_annotations/instances_val2017.json',
    metric='bbox',
    format_only=False)

test_dataloader = val_dataloader
test_evaluator = val_evaluator

custom_imports = dict(
    imports=['custom_hooks.PartialClsHeadHook', 'custom_hooks.dyq_hook'],
    allow_failed_imports=False
)

custom_hooks = [
    dict(
        type='LoadPartialClsHeadHook',
        num_old_classes=70,  
        det_classes=80,
        head_name='bbox_head.cls_branches',  # 默认分类头
        dyq_params=dict(
            teacher_is_base=True,
            old_phases=1,
            query_path=None,
            is_training=True
        )
    ),
    dict(
        type='DyQHook',
        ckpt_path='work_dirs/dino-4scale_r50_8xb2-12e_coco_0-69/epoch_12.pth',  # 旧任务模型路径
        query_save_path='work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dyq/query.pth',
        num_old_classes=70,        # 前 N 个类属于旧任务
        det_classes=80,
        prev_num_classes=70,
        teacher_is_base=True
    )
]