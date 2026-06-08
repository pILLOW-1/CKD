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
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import cv2
import argparse

IMAGE_ROOT      = '/home/ct/data/lwz/dataset/PIDray/train_imgs'


def encode_img(img_path):
    with open(img_path, 'rb') as img_file:  
        img_base = base64.b64encode(img_file.read()).decode('utf-8')  
    return img_base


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

def is_low_iou_with_all_gt(box, gt_boxes, threshold=0.3):
    """判断是否与所有 gt box 的 IoU 都低于某阈值"""
    for gt_box in gt_boxes:
        if compute_iou(box, gt_box) >= threshold:
            return False
    return True

def check_in(category, category_set):
    category = category.lower()
    category_set = [cat.lower() for cat in category_set]

    return category in category_set


def anno(args):
    
    # 加载 COCO 标注
    with open(args.input_json, 'r') as f:
        coco = json.load(f)
    
    cat2id = {cat['name'].lower() : cat['id'] for cat in coco['categories']}

    # 准备新类别映射
    next_cat_id = max([c['id'] for c in coco['categories']]) + 1
    new_cat_name_to_id = {}

    # 初始化下一个 annotation id
    next_ann_id = max([ann['id'] for ann in coco['annotations']]) + 1

    category_str = ", ".join(ori_metainfo['classes'][:args.seen_num])

    if args.model == 'qwen':
        client = OpenAI(
            # base_url = 'https://api-inference.modelscope.cn/v1/',
            # api_key = 'ms-62e9d925-980e-4509-a182-cb1a87694d27'
            #base_url = 'http://localhost:8000/v1/',
            base_url = 'http://localhost:8000/v1',
            api_key = 'xxx'
        )
        # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        #     "/home/ct/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-7B-Instruct", torch_dtype="auto", device_map="auto"
        # )
        # processor = AutoProcessor.from_pretrained("/home/ct/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-7B-Instruct")
    else:
        pass


    # 遍历每张图
    for img_info in tqdm(coco['images']):
        img_id   = img_info['id']
        img_path = os.path.join(IMAGE_ROOT, img_info['file_name'])
        if not os.path.exists(img_path):
            continue

        ori_img = cv2.imread(img_path)
        ori_img_h, ori_img_w = ori_img.shape[:2]

        base64_img = encode_img(img_path)

        # 获取当前图中的 GT boxes
        gt_boxes = [
            ann['bbox'] for ann in coco['annotations'] if ann['image_id'] == img_id
        ]

        messages = [
            {
                "role": "system",
                "content": f"""
                    You are an AI assistant. You MUST follow these rules strictly for every image:

                    1. Output a valid JSON array only. Do not include any extra text, explanation, or Markdown formatting.
                    2. Each element in the array represents one object detected in the image and MUST have exactly the following four fields:
                        a. "object_name": string — the name of the object in English.
                        b. "box": [x1, y1, x2, y2] — integers, the coordinates of the bounding box (top-left x, top-left y, bottom-right x, bottom-right y).
                        c. "belongs": "yes" or "no" — "yes" if the object category is the same as or a subclass of any category in the set: [{category_str}], otherwise "no".
                        d. "match": string — If 'belongs' is "yes", 'match' must be exactly one of the categories in the set [{category_str}]. If 'belongs' is "no", 'match' must be "none".
                    3. Rules:
                        - Do not include any keys other than these four.
                        - No trailing commas.
                        - Output all objects in a single JSON array.
                        - Some objects may not belong to any category in the set [{category_str}]. For those objects, you MUST output "belongs": "no" and "match": "none".
                    4. Example output:
                    [
                        {{
                            "object_name": "person",
                            "box": [107, 130, 318, 554],
                            "belongs": "yes",
                            "match": "person"
                        }},
                        {{
                            "object_name": "cat",
                            "box": [246, 182, 332, 329],
                            "belongs": "no",
                            "match": "none"
                        }}
                    ]
                """
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Generate the JSON output for the objects in the image."
                    }
                ]
            }
        ]

        if args.model == 'qwen':
            # messages[1]['content'].append(
            #     {
            #         "type": "image",
            #         "image": img_path
            #     }
            # )
            messages[1]['content'].append(
                {
                    "type": "image_url",  
                    "image_url": {  
                        "url": f"data:image/jpeg;base64,{base64_img}"
                    }  
                },
            )
        else:
            messages[1]['content'].append(
                {
                    "type": "image_url",  
                    "image_url": {  
                        "url": base64_img
                    }  
                },
            )


        if args.model == 'glm':
            try:
                response = client.chat.completions.create(  
                    model="glm-4.1v-thinking-flash",  # Enter the model name to call  
                    messages=messages,
                    # response_format = {
                    #     'type': 'json_object'
                    # }  
                )  
                response = response.choices[0].message.content
            except:
                continue
        
        elif args.model == 'qwen':
            '''
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")

            # Inference: Generation of the output
            generated_ids = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            response = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            response = response[0]
            '''

            model_name = client.models.list().data[0].id
            response = client.chat.completions.create(  
                model=model_name,  # Enter the model name to call  
                messages=messages,
                # response_format = {
                #     'type': 'json_object'
                # }  
            )  
            response = response.choices[0].message.content

        try:
            response = json.loads(response)
        
            print(response)
            #pdb.set_trace()
            
            for m in response:
                label = m['object_name'].strip().lower()
                label = label.split(' ')[-1]
                x1, y1, x2, y2 = m["box"]  # 这里假设是 [x1, y1, x2, y2]
                belongs_flag = m["belongs"].strip().lower()
                matched_category = m.get("match", "").strip().lower()

                if args.model == 'glm':
                    x1, y1, x2, y2 = (x1 / 1000) * ori_img_w, (y1 / 1000) * ori_img_h, (x2 / 1000) * ori_img_w, (y2 / 1000) * ori_img_h
                
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(x2, ori_img_w - 1), min(y2, ori_img_h - 1)

                # double check
                if not check_in(matched_category, ori_metainfo['classes'][:args.seen_num]) and not check_in(label, ori_metainfo['classes'][:args.seen_num]):
                    belongs_flag = 'no'
                elif not check_in(matched_category, ori_metainfo['classes'][:args.seen_num]) and check_in(label, ori_metainfo['classes'][:args.seen_num]):
                    matched_category = label
                    belongs_flag = 'yes'

                w = x2 - x1
                h = y2 - y1
                area = w * h
                box = [x1, y1, w, h]

                if belongs_flag == 'yes':
                    matched_cat_id = cat2id[matched_category]
                else:
                    matched_cat_id = None
                
                #if is_low_iou_with_all_gt(box, gt_boxes, threshold=0.3): # 应放在后处理环节
                # 新类别注册
                #if belongs_flag != 'yes':
                if label not in new_cat_name_to_id:
                    new_cat_name_to_id[label] = next_cat_id
                    coco['categories'].append({
                        'id': next_cat_id,
                        'name': label,
                        'supercategory': 'unseen'
                    })
                    next_cat_id += 1

                cat_id = new_cat_name_to_id[label] #if belongs_flag != 'yes' else matched_cat_id
                # 追加 annotation
                coco['annotations'].append({
                    'id': next_ann_id,
                    'image_id': img_id,
                    'category_id': cat_id,
                    'bbox': [x1, y1, w, h],
                    'area': area,
                    'iscrowd': 0,
                    'belongs': belongs_flag,  # 非标准 COCO 字段
                    'matched_category': matched_category,
                    'matched_cat_id': matched_cat_id
                })
                next_ann_id += 1
        except:
            print(f'failure......')
            continue
        

    # 保存结果
    with open(os.path.join(args.output_path, args.output_json), 'w') as f:
        json.dump(coco, f, indent=2)
    print(f"total categories: {len(coco['categories'])}, unseen_categories: {len(coco['categories']) - args.seen_num}")
    print(f"Saved updated annotations to {os.path.join(args.output_path, args.output_json)}")



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_json', type=str)
    parser.add_argument('--output_json', type=str)
    parser.add_argument('--output_path', type=str)
    parser.add_argument('--seen_num', type=int)
    parser.add_argument('--model', type=str, default='glm')
    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)
    anno(args)

