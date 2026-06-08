# -*- coding: utf-8 -*-
import json
import random
import os

'''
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
'''


ori_metainfo = {
    'classes': ["Baton", "Pliers", "Hammer", "Powerbank", "Scissors", "Wrench", "Gun", "Bullet", "Sprayer", "HandCuffs", "Knife", "Lighter"],
    'palette':
        [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228),
         (0, 60, 100), (0, 80, 100), (0, 0, 70), (0, 0, 192), (250, 170, 30),
         (100, 170, 30), (220, 220, 0),]
}


if __name__ == '__main__':

    # input_anno_file = f"/home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/instances_train2017_60-69_qwen_unseen_top30_merged.json"
    # output_metainfo_file = f"/home/ct/data/sjl/GCD/configs/dino/metainfo/train_60_69_qwen_unseen_top30_merged_metainfo.json"

    input_anno_file = '/home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+1_4/train_positive_11-11_qwen_unseen_top5_merged.json'
    output_metainfo_file = f"/home/ct/data/sjl/GCD/configs/dino/metainfo/train_11_qwen_unseen_top5_merged_metainfo.json"
    
    seen_num = 12

    with open(input_anno_file, "r") as f:
        coco = json.load(f)

    existing_classes = set(ori_metainfo['classes'][:seen_num])
    new_classes = []

    for cat in coco["categories"]:
        name = cat["name"]
        if name not in existing_classes and name not in new_classes:
            new_classes.append(name)

    print(f'发现新增类别 {len(new_classes)}...')

    # 给新类别生成 palette（不重复）
    used_colors = set(ori_metainfo['palette'][:seen_num])
    new_palette = []

    while len(new_palette) < len(new_classes):
        color = tuple(random.randint(0, 255) for _ in range(3))
        if color not in used_colors:
            used_colors.add(color)
            new_palette.append(color)

    all_classes = list(ori_metainfo['classes'][:seen_num]) + new_classes
    all_palette = list(ori_metainfo['palette'][:seen_num]) + new_palette

    metainfo = {
        "classes": tuple(all_classes),
        "palette": [tuple(c) for c in all_palette]
    }

    with open(output_metainfo_file, "w") as f:
        json.dump(metainfo, f, indent=2)

    print(f"✅ 已生成 metainfo 文件：{output_metainfo_file}")
