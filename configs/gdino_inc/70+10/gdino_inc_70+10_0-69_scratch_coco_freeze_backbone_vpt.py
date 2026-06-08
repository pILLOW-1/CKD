_base_ = '../_base_/gdino_inc_base_coco.py'
#pretrained = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth'
pretrained = '/home/ct/.cache/torch/hub/checkpoints/swin_tiny_patch4_window7_224.pth'

dataset_type = 'CocoIncDataset'
data_root = '/home/ct/data/sjl/datasets/coco/'
start = 0
end = 70

model = dict(
    type='GroundingDINO_inc',
    num_queries=900,
    backbone=dict(
        type='SwinTransformerVPT',
        prompt_cfg=dict(
            NUM_TOKENS=5,
            LOCATION='prepend',  # 'add' or 'prepend'
            DROPOUT=0.1,
            PROJECT=-1,
            DEEP=True,
            INITIATION='random'
        ),
        convert_weights=True,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)),
    bbox_head=dict(trunc_class=[start, end]),   #  only used in CdnQueryGenerator for training
    frozen_cfg=dict(
        backbone_frozen=False,
        language_model_frozen=True,
        neck_frozen=False,
        encoder_frozen=False,
        decoder_frozen=False,
        head_frozen=False)
    )

train_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        ann_file='annotations/70+10/instances_train2017_0-69.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
        start=start,
        end=end))

val_dataloader = dict(
    dataset=dict(
        ann_file='annotations/70+10/instances_val2017_0-69.json',
        data_prefix=dict(img=data_root + 'images/val2017/'),
        test_mode=True,
        start=start,
        end=end)) 

val_evaluator = dict(ann_file=data_root + 'annotations/70+10/instances_val2017_0-69.json')

test_dataloader = val_dataloader
test_evaluator = val_evaluator

#optim_wrapper = dict(optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001))

# learning policy
max_epochs = 12

auto_scale_lr = dict(base_batch_size=32)


