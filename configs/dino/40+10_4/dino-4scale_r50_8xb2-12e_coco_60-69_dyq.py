_base_ = '../dino-4scale_r50_8xb2-12e_coco.py'
load_from='work_dirs/dino-4scale_r50_8xb2-12e_coco_50-59_dyq/epoch_12.pth'

model = dict(
    type='DINO_DyQ',
    old_phases=3,
    bbox_head=dict(
        type='DyQDINOHead',
        num_classes=70,
        old_phases=3,
        class_nums=[40, 10, 10, 10]
    )
)
data_root = '/home/ct/data/sjl/datasets/coco/'

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        ann_file='my_annotations/40+10_4/instances_train2017_60-69.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        ann_file='my_annotations/40+10_4/instances_val2017_0-69.json',
        data_prefix=dict(img=data_root + 'images/val2017/'),
        test_mode=True,
)) 


val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'my_annotations/40+10_4/instances_val2017_0-69.json',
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
        num_old_classes=60,  
        head_name='bbox_head.cls_branches',  # 默认分类头
        dyq_params=dict(
            teacher_is_base=False,
            old_phases=3,
            query_path='work_dirs/dino-4scale_r50_8xb2-12e_coco_50-59_dyq/query.pth'
        )
    ),
    dict(
        type='DyQHook',
        ckpt_path='work_dirs/dino-4scale_r50_8xb2-12e_coco_50-59_dyq/epoch_12.pth',  # 旧任务模型路径
        query_save_path='work_dirs/dino-4scale_r50_8xb2-12e_coco_60-69_dyq/query.pth',
        num_old_classes=60,        # 前 N 个类属于旧任务
        det_classes=70,
        prev_num_classes=60,
        teacher_is_base=False
    )
]