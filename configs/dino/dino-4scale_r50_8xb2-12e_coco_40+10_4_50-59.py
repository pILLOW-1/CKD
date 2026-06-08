_base_ = './dino-4scale_r50_8xb2-12e_coco.py'
load_from='./work_dirs/dino-4scale_r50_8xb2-12e_coco_40+10_4_40-49/epoch_12.pth'
model = dict(
    bbox_head=dict(
        num_classes=60,
    )
)

dataset_type = 'CocoIncDataset'
data_root = '/home/ct/data/sjl/datasets/coco/'

start=50
end=60

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/40+10_4/instances_train2017_40-79_50-59.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
        start=start,
        end=end,
        setting='cur'))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/40+10_4/instances_val2017_0-59.json',
        data_prefix=dict(img=data_root + 'images/val2017/'),
        test_mode=True,
        start=start,
        end=end,
        setting='full')) 

val_evaluator = dict(
    type='IncCocoMetric',
    ann_file=data_root + 'annotations/40+10_4/instances_val2017_0-59.json',
    metric='bbox',
    format_only=False)

test_dataloader = val_dataloader
test_evaluator = val_evaluator

custom_hooks = [
    dict(
        type='LoadPartialClsHeadHook',
        num_old_classes=50,  
        frozen=True,
        head_name='bbox_head.cls_branches'  # 默认分类头
    )
]