_base_ = '../deformable-detr_r50_16xb2-50e_coco.py'
load_from='./work_dirs/deformable-detr_r50_16xb2-50e_coco_0-69/epoch_50.pth'
from configs.dino.metainfo.train_70_79_qwen_unseen_top20_merged_metainfo import train_metainfo

model = dict(
    bbox_head=dict(
        type='CONDeformableDETRHead',
        mode='dkd, general, soft, clip, cosine, mask, recall_coarse_loc, unseen, inter_feat', # _coarse_loc
        num_classes=80,
    )
)
data_root = '/home/ct/data/sjl/datasets/coco/'

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args={{_base_.backend_args}}),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    # The radio of all image in train dataset < 7
                    # follow the original implement
                    scales=[(400, 4200), (500, 4200), (600, 4200)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(type='PackDetInputsWithBelongs')
]

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        ann_file='my_annotations_new/70+10/instances_train2017_70-79_qwen_iou_test_unseen_top20_merged.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
        pipeline=train_pipeline
))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        ann_file='annotations/instances_val2017.json',
        data_prefix=dict(img=data_root + 'images/val2017/'),
        test_mode=True,
)) 


val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val2017.json',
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
        use_dino=False,
        num_old_classes=70,  
        det_classes=80,
        head_name='bbox_head.cls_branches'  # 默认分类头
    ),
    dict(
        type='DKDHook',
        ckpt_path='work_dirs/deformable-detr_r50_16xb2-50e_coco_0-69/epoch_50.pth',  # 旧任务模型路径
        num_old_classes=70,        # 前 N 个类属于旧任务
        det_classes=80,
        prev_num_classes=70
    ),
    dict(
        type='DMDHook',
        ckpt_path='work_dirs/deformable-detr_r50_16xb2-50e_coco_0-69/epoch_50.pth',  # 旧任务模型路径
        num_old_classes=70,        # 前 N 个类属于旧任务
        prev_num_classes=70,
        det_classes=80#当前模型需要检测的类别
    )
]