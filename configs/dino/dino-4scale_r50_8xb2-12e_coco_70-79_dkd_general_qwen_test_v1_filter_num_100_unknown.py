_base_ = './dino-4scale_r50_8xb2-12e_coco.py'
load_from='./work_dirs/dino-4scale_r50_8xb2-12e_coco_0-69/epoch_12.pth'
from configs.dino.train_70_10_qwen_test_v1_filter_num_100_unknown_metainfo import train_metainfo

model = dict(
    bbox_head=dict(
        type='CONDINOHead',
        mode='general_dkd',
        num_classes=81
    )
)
data_root = '/home/ct/data/sjl/datasets/coco/'

ori_metainfo = {
        'classes':
        ('person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
         'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
         'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
         'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
         'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
         'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
         'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
         'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
         'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
         'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
         'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
         'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
         'scissors', 'teddy bear', 'hair drier', 'toothbrush'),
        # palette is a list of color tuples, which is used for visualization.
        'palette':
        [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228),
         (0, 60, 100), (0, 80, 100), (0, 0, 70), (0, 0, 192), (250, 170, 30),
         (100, 170, 30), (220, 220, 0), (175, 116, 175), (250, 0, 30),
         (165, 42, 42), (255, 77, 255), (0, 226, 252), (182, 182, 255),
         (0, 82, 0), (120, 166, 157), (110, 76, 0), (174, 57, 255),
         (199, 100, 0), (72, 0, 118), (255, 179, 240), (0, 125, 92),
         (209, 0, 151), (188, 208, 182), (0, 220, 176), (255, 99, 164),
         (92, 0, 73), (133, 129, 255), (78, 180, 255), (0, 228, 0),
         (174, 255, 243), (45, 89, 255), (134, 134, 103), (145, 148, 174),
         (255, 208, 186), (197, 226, 255), (171, 134, 1), (109, 63, 54),
         (207, 138, 255), (151, 0, 95), (9, 80, 61), (84, 105, 51),
         (74, 65, 105), (166, 196, 102), (208, 195, 210), (255, 109, 65),
         (0, 143, 149), (179, 0, 194), (209, 99, 106), (5, 121, 0),
         (227, 255, 205), (147, 186, 208), (153, 69, 1), (3, 95, 161),
         (163, 255, 0), (119, 0, 170), (0, 182, 199), (0, 165, 120),
         (183, 130, 88), (95, 32, 0), (130, 114, 135), (110, 129, 133),
         (166, 74, 118), (219, 142, 185), (79, 210, 114), (178, 90, 62),
         (65, 70, 15), (127, 167, 115), (59, 105, 106), (142, 108, 45),
         (196, 172, 0), (95, 54, 80), (128, 76, 255), (201, 57, 1),
         (246, 0, 122), (191, 162, 208)]
    }

# train_metainfo = dict(
#     classes=ori_metainfo['classes'] + ('bucket', 'stove'),
#     palette=ori_metainfo['palette'] + [(191, 162, 209), (191, 162, 210)]
# )
train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        metainfo=train_metainfo,
        ann_file='annotations/70+10/instances_train2017_70-79_qwen_test_v1_filter_num_100_unknown.json',
        data_prefix=dict(img=data_root + 'images/train2017/'),
        test_mode=False,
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
    imports=['custom_hooks.PartialClsHeadHook', 'custom_hooks.dkd_hook', 'custom_hooks.truncate_cls_hook'],
    allow_failed_imports=False
)

custom_hooks = [
    dict(
        type='LoadPartialClsHeadHook',
        num_old_classes=70,  
        head_name='bbox_head.cls_branches'  # 默认分类头
    ),
    # dict(
    #     type='TruncateClsBranchHook',
    #     num_classes=80
    # ),
    dict(
        type='DKDHook',
        ckpt_path='work_dirs/dino-4scale_r50_8xb2-12e_coco_0-69/epoch_12.pth',  # 旧任务模型路径
        num_old_classes=70,        # 前 N 个类属于旧任务
        det_classes=80#当前模型需要检测的类别
        # external_teacher_ckpt_path='configs/grounding_dino/groundingdino_swint_ogc_mmdet-822d7e9d.pth', # grounding dino
        # use_caption=True,
        #external_teacher_ckpt_path='/home/ct/sjl/research/diffusers/examples/controlnet/sam-pipeline/sam_vit_h_4b8939.pth' # SAM
        #external_teacher_ckpt_path='configs/dino/FastSAM-x.pt' # FstSAM
    )
]

# lang_model_name = 'bert-base-uncased'

# external_teacher_cfg = dict(
# model = dict(
#     type='GroundingDINO',
#     num_queries=900,
#     with_box_refine=True,
#     as_two_stage=True,
#     data_preprocessor=dict(
#         type='DetDataPreprocessor',
#         mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,
#         pad_mask=False,
#     ),
#     language_model=dict(
#         type='BertModel',
#         name=lang_model_name,
#         pad_to_max=False,
#         use_sub_sentence_represent=True,
#         special_tokens_list=['[CLS]', '[SEP]', '.', '?'],
#         add_pooling_layer=False,
#     ),
#     backbone=dict(
#         type='SwinTransformer',
#         embed_dims=96,
#         depths=[2, 2, 6, 2],
#         num_heads=[3, 6, 12, 24],
#         window_size=7,
#         mlp_ratio=4,
#         qkv_bias=True,
#         qk_scale=None,
#         drop_rate=0.,
#         attn_drop_rate=0.,
#         drop_path_rate=0.2,
#         patch_norm=True,
#         out_indices=(1, 2, 3),
#         with_cp=True,
#         convert_weights=False),
#     neck=dict(
#         type='ChannelMapper',
#         in_channels=[192, 384, 768],
#         kernel_size=1,
#         out_channels=256,
#         act_cfg=None,
#         bias=True,
#         norm_cfg=dict(type='GN', num_groups=32),
#         num_outs=4),
#     encoder=dict(
#         num_layers=6,
#         num_cp=6,
#         # visual layer config
#         layer_cfg=dict(
#             self_attn_cfg=dict(embed_dims=256, num_levels=4, dropout=0.0),
#             ffn_cfg=dict(
#                 embed_dims=256, feedforward_channels=2048, ffn_drop=0.0)),
#         # text layer config
#         text_layer_cfg=dict(
#             self_attn_cfg=dict(num_heads=4, embed_dims=256, dropout=0.0),
#             ffn_cfg=dict(
#                 embed_dims=256, feedforward_channels=1024, ffn_drop=0.0)),
#         # fusion layer config
#         fusion_layer_cfg=dict(
#             v_dim=256,
#             l_dim=256,
#             embed_dim=1024,
#             num_heads=4,
#             init_values=1e-4),
#     ),
#     decoder=dict(
#         num_layers=6,
#         return_intermediate=True,
#         layer_cfg=dict(
#             # query self attention layer
#             self_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
#             # cross attention layer query to text
#             cross_attn_text_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
#             # cross attention layer query to image
#             cross_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
#             ffn_cfg=dict(
#                 embed_dims=256, feedforward_channels=2048, ffn_drop=0.0)),
#         post_norm_cfg=None),
#     positional_encoding=dict(
#         num_feats=128, normalize=True, offset=0.0, temperature=20),
#     bbox_head=dict(
#         type='GroundingDINOHead',
#         num_classes=80,
#         sync_cls_avg_factor=True,
#         contrastive_cfg=dict(max_text_len=256, log_scale=0.0, bias=False),
#         loss_cls=dict(
#             type='FocalLoss',
#             use_sigmoid=True,
#             gamma=2.0,
#             alpha=0.25,
#             loss_weight=1.0),  # 2.0 in DeformDETR
#         loss_bbox=dict(type='L1Loss', loss_weight=5.0),
#         loss_iou=dict(type='GIoULoss', loss_weight=2.0)),
#     dn_cfg=dict(  # TODO: Move to model.train_cfg ?
#         label_noise_scale=0.5,
#         box_noise_scale=1.0,  # 0.4 for DN-DETR
#         group_cfg=dict(dynamic=True, num_groups=None,
#                        num_dn_queries=100)),  # TODO: half num_dn_queries
#     # training and testing settings
#     train_cfg=dict(
#         assigner=dict(
#             type='HungarianAssigner',
#             match_costs=[
#                 dict(type='BinaryFocalLossCost', weight=2.0),
#                 dict(type='BBoxL1Cost', weight=5.0, box_format='xywh'),
#                 dict(type='IoUCost', iou_mode='giou', weight=2.0)
#             ])),
#     test_cfg=dict(max_per_img=300))
# )