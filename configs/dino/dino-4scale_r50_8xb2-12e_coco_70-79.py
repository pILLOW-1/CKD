_base_ = './dino-4scale_r50_8xb2-12e_coco.py'


model = dict(
    bbox_head=dict(
        num_classes=80,
    )
)
data_root = '/home/ct/data/sjl/datasets/coco/'

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        ann_file='annotations/70+10/instances_train2017_70-79.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        #ann_file='annotations/instances_val2017.json',
        ann_file='annotations/70+10/instances_val2017_70-79.json',
        data_prefix=dict(img=data_root + 'images/val2017/'),
        test_mode=True,
)) 


val_evaluator = dict(
    type='CocoMetric',
    #ann_file=data_root + 'annotations/instances_val2017.json',
    ann_file=data_root + 'annotations/70+10/instances_val2017_70-79.json',
    metric='bbox',
    format_only=False)

test_dataloader = val_dataloader
test_evaluator = val_evaluator

custom_imports = dict(
    imports=['custom_hooks.PartialClsHeadHook'],
    allow_failed_imports=False
)

# custom_hooks = [
#     dict(
#         type='LoadPartialClsHeadHook',
#         num_old_classes=70,  
#         frozen=True,
#         head_name='bbox_head.cls_branches'  # 默认分类头
#     )
# ]