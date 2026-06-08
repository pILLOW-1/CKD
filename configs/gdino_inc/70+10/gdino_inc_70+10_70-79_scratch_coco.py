_base_ = '../_base_/gdino_inc_base_coco.py'
load_from = './checkpoints/gdino_inc_70+10_0-69_scratch_coco/epoch_12.pth'

dataset_type = 'CocoIncDataset'
data_root = '/home/ct/data/sjl/datasets/coco/'
start = 70
end = 80

model = dict(
    type='GroundingDINO_inc',
    num_queries=900,
    bbox_head=dict(
        trunc_class=[start, end]),
    dn_cfg=None,
)

train_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        ann_file='gcd_annotations/70+10/instances_train2017_70-79.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
        setting='full_text',     
        start=start,
        end=end))

val_dataloader = dict(
    dataset=dict(
        ann_file='annotations/instances_val2017.json',
        data_prefix=dict(img=data_root + 'images/val2017/'),
        test_mode=True,
        setting='full_text',
        start=start,
        end=end))

val_evaluator = dict(ann_file=data_root + 'annotations/instances_val2017.json')

test_dataloader = val_dataloader
test_evaluator = val_evaluator

optim_wrapper = dict(optimizer=dict(type='AdamW', lr=0.00005, weight_decay=0.0001))
# learning policy
max_epochs = 12

custom_hooks = [
    dict(type='LoadPartialClsHook',
    num_old_classes=70),
    
]
