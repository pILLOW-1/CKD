_base_ = '../dino-4scale_r50_8xb2-12e_coco.py'
load_from='./work_dirs/dino-4scale_r50_8xb2-12e_coco_50-59_dkd_qwen_revise_unseen_top10_inter_intra_feat/epoch_12.pth'
from configs.dino.metainfo.train_60_69_metainfo import train_metainfo

model = dict(
    bbox_head=dict(
        type='CONDINOHead',
        mode='dkd, general, soft, clip, cosine, mask, unseen, intra_feat, inter_feat',
        num_classes=70
    )
)
data_root = '/home/ct/data/sjl/datasets/coco/'

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        ann_file='my_annotations/40+10_4/instances_train2017_60-69.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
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
    imports=['custom_hooks.PartialClsHeadHook', 'custom_hooks.dkd_hook', 'custom_hooks.dmd_hook'],
    allow_failed_imports=False
)

custom_hooks = [
    dict(
        type='LoadPartialClsHeadHook',
        num_old_classes=60,  
        det_classes=70,#当前模型需要检测的类别
        # num_prev_seen_classes = [40],
        # new_classes = train_metainfo['classes'][40:],
        # prev_unseen_weights=['./work_dirs/dino-4scale_r50_8xb2-12e_coco_0-39_dkd_general_qwen_filter_hebing/epoch_12.pth'],
        # prev_unseen_classes=[prev_unseen_classes_0_39['classes'][40:]],
        head_name='bbox_head.cls_branches'  # 默认分类头
    ),
    dict(
        type='DKDHook',
        ckpt_path='work_dirs/dino-4scale_r50_8xb2-12e_coco_50-59_dkd_qwen_revise_unseen_top10_inter_intra_feat/epoch_12.pth',  # 旧任务模型路径
        num_old_classes=60,        # 前 N 个类属于旧任务
        prev_num_classes=60,
        det_classes=70#当前模型需要检测的类别
    ),
    dict(
        type='DMDHook',
        ckpt_path='work_dirs/dino-4scale_r50_8xb2-12e_coco_50-59_dkd_qwen_revise_unseen_top10_inter_intra_feat/epoch_12.pth',  # 旧任务模型路径
        unseen_label=data_root+'my_annotations_new/40+10_4/instances_train2017_60-69_qwen_unseen_top10_merged.json',
        num_old_classes=60,        # 前 N 个类属于旧任务
        prev_num_classes=60,
        det_classes=70#当前模型需要检测的类别
    )
]

