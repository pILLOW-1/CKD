import os
import re
import json
import torch
from PIL import Image
from tqdm import tqdm
import os
import pdb
from collections import defaultdict
from openai import OpenAI
import base64
import cv2
import argparse
import pickle

IMAGE_ROOT      = '/home/ct/data/lwz/dataset/PIDray/train_imgs'


def encode_img(img_path):
    with open(img_path, 'rb') as img_file:  
        img_base = base64.b64encode(img_file.read()).decode('utf-8')  
    return img_base

'''
ori_metainfo = {
        'classes':
        ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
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
         'scissors', 'teddy bear', 'hair drier', 'toothbrush'],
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
    'classes': ["Baton", "Pliers", "Hammer", "Powerbank", "Scissors", "Wrench", "Gun", "Bullet", "Sprayer", "HandCuffs", "Knife", "Lighter"]
}

def compute_iou(boxA, boxB):
    """计算两个 bbox 的 IoU"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]

    if boxAArea == 0 or boxBArea == 0:
        return 0.0
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


def accept(new_bbox, label, existing_boxes, iou_thre=0.7):
    if len(existing_boxes) == 0:
        return True
        
    for existing_box in existing_boxes:
        bbox, ref_label = existing_box
        if label == ref_label:
            iou = compute_iou(new_bbox, bbox)
            if iou > iou_thre:
                return False
    
    return True
        



def anno(args):
    
    # 加载 COCO 标注
    with open(args.input_json, 'r') as f:
        coco = json.load(f)
    
    catid2name = {cat['id']:cat['name'] for cat in coco['categories']}

    # 假设 coco['categories'] 是你加载的 categories 列表
    coco_categories = coco['categories']

    # 从前 70 个 category dict 中，提取它们的真实 category_ids
    old_categories = coco_categories[:args.old_num]
    actual_ids = [c['id'] for c in old_categories]

    # 创建映射：
    # idx2catid: 0–69 → 实际 category_id
    idx2catid = {idx: cid for idx, cid in enumerate(actual_ids)}
    
    # 加载teacher在当前阶段的预测
    preds = pickle.load(open(args.input_pred, 'rb'))

    img2pred = defaultdict()

    for pred in preds:
        img_name = pred['img_path'].split('/')[-1]
        pred_bboxes = pred['pred_instances']['bboxes']
        pred_scores = pred['pred_instances']['scores']
        pred_labels = pred['pred_instances']['labels']

        keep = pred_scores > args.score_thre
        pred_bboxes = pred_bboxes[keep]
        pred_labels = pred_labels[keep]
        pred_labels = [idx2catid[int(label)] for label in pred_labels]

        pred_categories = [catid2name[label] for label in pred_labels]

        #pdb.set_trace()

        img2pred[img_name] = {
            'pred_bboxes': pred_bboxes,
            'pred_labels': pred_labels,
            'pred_categories': pred_categories
        }


    # 初始化下一个 annotation id
    next_ann_id = max([ann['id'] for ann in coco['annotations']]) + 1

    client = OpenAI(
        base_url = 'http://localhost:8000/v1/',
        api_key = 'xxx'
    )


    # 遍历每张图
    for img_info in tqdm(coco['images']):
        img_id   = img_info['id']
        img_path = os.path.join(IMAGE_ROOT, img_info['file_name'])
        if not os.path.exists(img_path):
            continue

        prediction = img2pred[img_name]
        pred_bboxes = prediction['pred_bboxes']
        pred_labels = prediction['pred_labels']
        pred_categories = prediction['pred_categories']

        base64_img = encode_img(img_path)

        # Build descriptions for all bounding boxes
        bbox_descriptions = []
        for i, (bbox, label, category) in enumerate(zip(pred_bboxes, pred_labels, pred_categories)):
            x1, y1, x2, y2 = list(bbox)
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
            bbox_descriptions.append(f"Region {i}: bbox [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}], category: {category}")
        
        #pdb.set_trace()

        bboxes_text = "\n".join(bbox_descriptions)

        sys_prompt = f"""
                    You are an AI assistant. You MUST follow these rules strictly for every image:

                    The image contains {len(pred_bboxes)} candidate regions: 
                    {bboxes_text}

                    1. Output a valid JSON array only. Do not include any extra text, explanation, or Markdown formatting.
                    2. Each element in the array represents one object, maintaining the original order (Region 0, Region 1, ...):
                        a. "classify": If you are absolutely certain the region contains an object of the corresponding category, set "classify" to "yes", otherwise "no".
                        b. "bbox": [x1, y1, x2, y2] — if "classify" is 'yes', refine the bounding box for the object
                    3. Rules:
                        - Do not include any keys other than these two.
                        - No trailing commas.
                        - Output all objects in a single JSON array.
                        - Ensure adjusted bounding boxes remain within image boundaries
                        
                    4. Example output format:
                        [
                            {{"classify": "yes", "bbox": [10.5, 20.3, 30.1, 40.2]}},
                            {{"classify": "no", "bbox": [100.0, 150.0, 200.0, 250.0]}},
                        ]
        """
        

        messages = [
            {
                "role": "system",
                "content": sys_prompt
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Generate the JSON output for the objects in the image."
                    },
                    {
                        "type": "image_url",  
                        "image_url": {  
                            "url": f"data:image/jpeg;base64,{base64_img}"
                        }  
                    }
                ]
            }
        ]

        try:
            model_name = client.models.list().data[0].id
            response = client.chat.completions.create(  
                model=model_name,
                messages=messages,
                # If API supports, you can add response format constraint
                # response_format={"type": "json_object"}
            )  
            response_text = response.choices[0].message.content
            
            # Parse response
            results = json.loads(response_text)
            
            # Check if result count matches
            if len(results) != len(pred_bboxes):
                print(f"Warning: Returned results count ({len(results)}) doesn't match candidate regions count ({len(pred_bboxes)})")
                continue
            
            existing_boxes = []
            for i, result in enumerate(results):
                classify = result.get("classify", "").lower()
                new_bbox = result.get("bbox", [])
                
                # Get corresponding original label information
                original_bbox = pred_bboxes[i]
                label = pred_labels[i]
                
                if 'yes' in classify and len(new_bbox) == 4 and accept(new_bbox, label, existing_boxes):
                    existing_boxes.append([new_bbox, label])
                    print(f'Region {i}: old_box = {original_bbox}, new_box = {new_bbox}')
                    
                    x1, y1, x2, y2 = new_bbox
                    w, h = x2 - x1, y2 - y1
                    
                    # Add to COCO annotations
                    coco["annotations"].append({
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": label,
                        "bbox": [x1, y1, w, h],
                        "area": w * h,
                        "iscrowd": 0
                    })
                    next_ann_id += 1
                    
        except Exception as e:
            print(f"Error processing image {img_id}: {e}")
            print(f'failure......')
            continue

        '''
        existing_boxes = []
        for bbox, label, category in zip(pred_bboxes, pred_labels, pred_categories):
            x1,y1,x2,y2 = list(bbox)
            x1,y1,x2,y2 = float(x1), float(y1), float(x2), float(y2)
            #prompt = f"Considering the region [{x1}, {y1}, {x2}, {y2}] of the image, would you classify it as a {category} category without any doubt? Respond with only 'yes' or 'no'."

            prompt = f"""
            Given the image region with bounding box [{x1}, {y1}, {x2}, {y2}]:
            - If you are absolutely certain this region contains a {category}, set 'classify' to 'yes' and adjust the bounding box to more accurately fit the object. Output the corrected box as 'bbox'.
            - If you are not certain, set 'classify' to 'no' and use the original bounding box for 'bbox'.
            Output only a JSON object with the exact structure: 
            {{
                "classify": "yes" or "no",
                "bbox": [x1, y1, x2, y2]
            }}
            Do not include any other text or explanations.
            Example valid output: {{"classify": "yes", "bbox": [10, 20, 30, 40]}}
            """

            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]

            messages[0]['content'].append(
                {
                    "type": "image_url",  
                    "image_url": {  
                        "url": f"data:image/jpeg;base64,{base64_img}"
                    }  
                },
            )

            try:
                model_name = client.models.list().data[0].id
                response = client.chat.completions.create(  
                    model=model_name,  # Enter the model name to call  
                    messages=messages,
                )  
                response = response.choices[0].message.content

                #print(prompt)
                #print(response)

                data = json.loads(response)  # 将字符串解析为字典
        
                classify = data.get("classify", "").lower()
                new_bbox = data.get("bbox", [])
                
                #if "yes" in response:
                if "yes" in classify and len(new_bbox) == 4 and accept(new_bbox, label, existing_boxes):
                    existing_boxes.append([new_bbox, label])
                    print(f'old_box = {bbox}, new_box = {new_bbox}')
                    x1, y1, x2, y2 = new_bbox
                    # 将该 pred_box 添加到 COCO 注释里作为伪标签
                    w, h = x2 - x1, y2 - y1
                    coco["annotations"].append({
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": label,
                        "bbox": [x1, y1, w, h],
                        "area": w*h,
                        "iscrowd": 0
                    })
                    next_ann_id += 1
            except Exception as e:
                print(e)
                print(f'failure......')
                continue
        '''
        

    # 保存结果
    with open(os.path.join(args.output_path, args.output_json), 'w') as f:
        json.dump(coco, f, indent=2)

    print(f"Saved updated annotations to {os.path.join(args.output_path, args.output_json)}")



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_json', type=str)
    parser.add_argument('--input_pred', type=str)
    parser.add_argument('--output_json', type=str)
    parser.add_argument('--output_path', type=str)
    parser.add_argument('--score_thre', default=0.2)
    parser.add_argument('--old_num', type=int)

    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)
    anno(args)
