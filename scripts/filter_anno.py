import os
import json
#import nltk
# from nltk.corpus import wordnet as wn
import argparse
from collections import defaultdict, Counter
import pdb
import copy
from pycocotools.coco import COCO
import cv2
import matplotlib.pyplot as plt

def is_unseen_wordnet(label, seen_categories, threshold=0.5):
    label_synsets = wn.synsets(label, pos=wn.NOUN)
    if not label_synsets:
        return True  # 如果 label 在 wordnet 中找不到，认为是 unseen
    
    max_sim = 0.0
    for seen_cat in seen_categories:
        seen_synsets = wn.synsets(seen_cat, pos=wn.NOUN)
        for syn1 in label_synsets:
            for syn2 in seen_synsets:
                sim = syn1.path_similarity(syn2)
                if sim and sim > max_sim:
                    max_sim = sim
    
    return max_sim < threshold

def get_most_similar_seen(label, seen_categories, threshold=0.5):
    """返回与 label 最相似的 seen 类别，如果相似度超过 threshold"""
    max_sim = 0
    most_similar = None
    label_synsets = wn.synsets(label, pos=wn.NOUN)
    if not label_synsets:
        return None
    label_syn = label_synsets[0]
    for seen in seen_categories:
        seen_synsets = wn.synsets(seen, pos=wn.NOUN)
        if not seen_synsets:
            continue
        sim = label_syn.wup_similarity(seen_synsets[0])
        if sim and sim > max_sim:
            max_sim = sim
            most_similar = seen
    return most_similar if max_sim >= threshold else None

def count_unseen(input_json):
    with open(input_json, 'r') as f:
        coco = json.load(f)

    # 获取所有 unseen 类别的 id 和名称
    unseen_cat_ids = set()
    cat_id2name = {}
    for cat in coco['categories']:
        if cat.get('supercategory') == 'unseen':
        #if True: 
            unseen_cat_ids.add(cat['id'])
            cat_id2name[cat['id']] = cat['name']

    # 统计每个 unseen 类别的目标数量
    unseen_counts = defaultdict(int)
    for ann in coco['annotations']:
        cat_id = ann['category_id']
        if cat_id in unseen_cat_ids:
            unseen_counts[cat_id2name[cat_id]] += 1

    return unseen_counts

def filter_coco(input_json, output_json, seen_num, hebing_seen, no_num_limit, unseen_thre=0.5):
    with open(input_json, 'r') as f:
        coco = json.load(f)

    # 1. 分别获取seen类别&unseen类别

    all_categories = coco['categories']
    seen_categories = all_categories[:seen_num]
    seen_categories_names = [cat['name'] for cat in seen_categories]
    all_seen_categories = [cat['name'] for cat in seen_categories] + [cat['supercategory'] for cat in seen_categories]

    unseen_categories = all_categories[seen_num:]
    unseen_categories_id = [cat['id'] for cat in unseen_categories]
    unseen_categories_id_name = {cat['id']:cat['name'] for cat in unseen_categories}

    selected_unseen_categories = []

    # 2. 筛选unseen类别

    # 相似度&数量筛选
    unseen_counts = count_unseen(input_json)
    unseen_categories_list = []
    for cls_name, count in sorted(unseen_counts.items(), key=lambda x: -x[1]):
        print(f'processing {cls_name}...')
        is_unseen = is_unseen_wordnet(cls_name, all_seen_categories, unseen_thre)
        if no_num_limit:
            if cls_name not in all_seen_categories and is_unseen and cls_name != 'people':
                unseen_categories_list.append(cls_name)
                all_seen_categories.append(cls_name)
        else:
            if count > 100 and cls_name not in all_seen_categories and is_unseen and cls_name != 'people': # 加入数量限制
                unseen_categories_list.append(cls_name)
                all_seen_categories.append(cls_name)
            

    selected_unseen_categories = [cat  for cat in unseen_categories if cat['name'] in unseen_categories_list]

    print(f'after filter, unseen categories: {len(selected_unseen_categories)}')

    if hebing_seen: # 将相似度高于0.7的unseen合并到seen
        for ann in coco['annotations']:
            if ann['category_id'] in unseen_categories_id:
                cls_name = unseen_categories_id_name[ann['category_id']]
                print(f'processing {cls_name} for hebing...')
                mapped_seen = get_most_similar_seen(cls_name, seen_categories_names, threshold=0.7)
                if mapped_seen:
                    # 归入 seen 类别
                    for cat in coco['categories']:
                        if cat['name'] == mapped_seen:
                            cat_id = cat['id']
                            break
                    ann['category_id'] = cat_id
                    
    # 3. 合并seen与unseen类别

    selected_categories = seen_categories + selected_unseen_categories
    selected_cat_ids = [cat['id'] for cat in selected_categories]

    # 2. 过滤 annotation 和 image
    filtered_annotations = [
        ann for ann in coco['annotations'] if ann['category_id'] in selected_cat_ids
    ]
    used_image_ids = set(ann['image_id'] for ann in filtered_annotations)
    filtered_images = [
        img for img in coco['images'] if img['id'] in used_image_ids
    ]

    # 3. 构造新的 COCO 结构
    new_coco = {
        'images': filtered_images,
        'annotations': filtered_annotations,
        'categories': selected_categories
    }

    with open(output_json, 'w') as f:
        json.dump(new_coco, f, indent=2)
    print(f"✅ Saved filtered COCO annotations to {output_json}")
    print(f"Images: {len(filtered_images)}, Annotations: {len(filtered_annotations)}, Categories: {len(selected_categories)}")

def stat_unseen_count(input_anno, output_anno_hebing_file, output_anno_unseen_file, output_anno_total_file, unseen_topk, seen_num):
    # 读取 anno.json
    with open(input_anno, 'r') as f:
        data = json.load(f)

    # 构建 category_id -> category_name 的映射
    category_id_to_name = {
        cat['id']: cat['name'] for cat in data['categories'][seen_num:]
    }

    # 统计每个unseen类别的出现次数
    category_counts = defaultdict(int)
    total_objects = 0

    for annotation in data['annotations']:
        category_id = annotation['category_id']
        if category_id in category_id_to_name:
            category_counts[category_id] += 1
            total_objects += 1

    # 计算比例并关联类别名称
    results = []
    for category_id, count in category_counts.items():
        category_name = category_id_to_name.get(category_id, f"Unknown_{category_id}")
        proportion = count / total_objects
        results.append({
            'category_id': category_id,
            'category_name': category_name,
            'count': count,
            'proportion': proportion
        })

    # 按比例从高到低排序
    results.sort(key=lambda x: x['proportion'], reverse=True)

    # 构造输出数据
    output = {
        'total_objects': total_objects,
        'categories': results
    }

    # 保存到 category_stats.json
    with open(output_stat_file, 'w') as f:
        json.dump(output, f, indent=4, ensure_ascii=False)  # ensure_ascii=False 支持中文类别名
    
    print('done')

    print("统计结果已保存到 category_stats.json")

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

def process_coco(anno_file, old_num, seen_num, topks, output_path, out_prefix="output"):
    with open(anno_file, "r") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    annotations = coco["annotations"]
    categories = {cat["id"]: cat for cat in coco["categories"]}
    cat_id2name = {cat["id"]: cat['name'] for cat in coco["categories"]}
    cur_categories = [cat['name'] for cat in coco["categories"][old_num:seen_num]]

    ann_seen = []

    # ---------- 1. only_belongs ----------
    ann_yes = []
    no_anns = []
    for ann in annotations:
        img_id = ann['image_id']
        category_name = cat_id2name[ann['category_id']]
        gt_boxes = [
            ann['bbox'] for ann in coco['annotations'] if ann['image_id'] == img_id
        ]
        if "belongs" not in ann:  # 无 belongs -> 全部保留
            ann_seen.append(copy.deepcopy(ann))
        elif ann.get("belongs") == "yes":
            ann_new = copy.deepcopy(ann)
            ann_new["category_id"] = ann_new["matched_cat_id"]
            pred_box = ann_new["bbox"]
            #if is_low_iou_with_all_gt(pred_box, gt_boxes, threshold=0.9):
            category_name = cat_id2name[ann_new['category_id']]
            if not check_in(category_name, cur_categories):
                ann_yes.append(ann_new)
        elif ann.get("belongs") == "no":
            ann_new = copy.deepcopy(ann)
            pred_box = ann_new["bbox"]
            #if is_low_iou_with_all_gt(pred_box, gt_boxes, threshold=0.9):
            if not check_in(category_name, cur_categories):
                no_anns.append(ann_new)
    
    counter = Counter([ann["category_id"] for ann in ann_yes])
    num_yes_classes = len(counter)
    print(f"共有 {num_yes_classes} 个 合并的类别, 挑选了全部")

    #pdb.set_trace()

    ann_yes_save = ann_seen + ann_yes

    cats_yes = {ann["category_id"] for ann in ann_yes_save}
    imgs_yes = {ann["image_id"] for ann in ann_yes_save}
    coco_yes = {
        "images": [images[iid] for iid in imgs_yes],
        "annotations": ann_yes_save,
        "categories": coco["categories"][:seen_num]
    }
    with open(os.path.join(output_path, f"{out_prefix}_only_hebing.json"), "w") as f:
        json.dump(coco_yes, f, indent=2)

    # ---------- 2. topk_no_belongs ----------

    # 挑选 belongs == "no" 的 topk 类别

    for topk in topks:

        counter = Counter([ann["category_id"] for ann in no_anns])
        topk_cats = set([cid for cid, _ in counter.most_common(topk)])
        ann_no_topk = [ann for ann in no_anns if ann["category_id"] in topk_cats]
        unseen_categories = [cat for cat in coco["categories"] if cat['id'] in topk_cats]

        num_no_classes = len(counter)
        print(f"共有 {num_no_classes} 个 unseen 的类别, 挑选了{topk}个")

        ann_no_save = ann_no_topk + ann_seen

        cats_no = {ann["category_id"] for ann in ann_no_save}
        imgs_no = {ann["image_id"] for ann in ann_no_save}

        coco_no = {
            "images": [images[iid] for iid in imgs_no],
            "annotations": ann_no_save,
            "categories": coco["categories"][:seen_num] + unseen_categories
        }
        with open(os.path.join(output_path, f"{out_prefix}_only_unseen_top{topk}.json"), "w") as f:
            json.dump(coco_no, f, indent=2)

        # ---------- 3. merged ----------
        merged_annotations = ann_yes + ann_no_topk + ann_seen
        cats_merged = {ann["category_id"] for ann in merged_annotations}
        imgs_merged = {ann["image_id"] for ann in merged_annotations}

        coco_merged = {
            "images": [images[iid] for iid in imgs_merged],
            "annotations": merged_annotations,
            "categories": coco["categories"][:seen_num] + unseen_categories
        }
        with open(os.path.join(output_path, f"{out_prefix}_unseen_top{topk}_merged.json"), "w") as f:
            json.dump(coco_merged, f, indent=2)

        print(f"✅ 处理完成！")

def modify_coco_categories(input_json_path, output_json_path, class_threshold=80):
    """
    修改COCO标注文件，将前N个类别之后的类别统一归为一个新类别（第N+1类），新类别的ID为第N类ID+1。

    Args:
        input_json_path (str): 输入的COCO JSON文件路径
        output_json_path (str): 修改后输出的JSON文件路径
        class_threshold (int): 类别阈值，前N个类别（默认80）之后的类别将被修改
    """
    
    # 读取原始JSON文件
    with open(input_json_path, 'r') as f:
        coco_data = json.load(f)
    
    # 获取原始类别列表并按ID排序
    original_categories = sorted(coco_data['categories'], key=lambda x: x['id'])
    
    if len(original_categories) <= class_threshold:
        print("警告：数据集的类别数量少于或等于阈值，无需修改。")
        return
    
    # 获取前80个类别
    preserved_categories = original_categories[:class_threshold]
    
    # 获取第80个类别的ID，并计算新类别的ID（第80类ID + 1）
    last_preserved_id = preserved_categories[-1]['id']
    new_category_id = last_preserved_id + 1
    
    # 创建新类别（第81类）
    new_category = {
        "id": new_category_id,
        "name": "unseen",
        "supercategory": "unseen"
    }
    
    # 构建最终的类别列表（前80类 + 新类别）
    final_categories = preserved_categories + [new_category]
    
    # 处理annotations：修改所有不在前80类中的标注的类别ID
    modified_count = 0
    preserved_category_ids = [cat['id'] for cat in preserved_categories]
    
    for annotation in coco_data['annotations']:
        if annotation['category_id'] not in preserved_category_ids:
            annotation['category_id'] = new_category_id
            modified_count += 1
    
    # 更新数据
    coco_data['categories'] = final_categories
    coco_data['annotations'] = coco_data['annotations']
    
    # 写入修改后的数据到新文件
    with open(output_json_path, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"处理完成！")
    print(f"保留的前{class_threshold}个类别ID范围: {[cat['id'] for cat in preserved_categories]}")
    print(f"新类别ID: {new_category_id}")
    print(f"共修改了 {modified_count} 个标注。")
    print(f"新的类别数量: {len(final_categories)}")
    print(f"修改后的文件已保存至: {output_json_path}")

def filter_images_by_belongs(anno_json_path):
    """
    筛选包含belongs字段为'yes'和'no'的标注的图像
    
    Args:
        anno_json_path (str): COCO标注JSON文件的路径
        
    Returns:
        list: 符合条件的图像文件名列表
    """
    # 加载标注文件
    with open(anno_json_path, 'r') as f:
        data = json.load(f)
    
    # 创建图像ID到标注的映射
    image_annotations = defaultdict(list)
    for annotation in data['annotations']:
        image_id = annotation['image_id']
        image_annotations[image_id].append(annotation)
    
    # 存储符合条件的图像名
    valid_image_names = []
    
    # 遍历每张图像
    for image in data['images']:
        image_id = image['id']
        annotations = image_annotations.get(image_id, [])
        
        # 检查标注中是否同时包含belongs为'yes'和'no'
        has_yes = False
        has_no = False
        
        for ann in annotations:
            if 'belongs' in ann:
                if ann['belongs'] == 'yes':
                    has_yes = True
                elif ann['belongs'] == 'no':
                    has_no = True
        
        # 如果同时满足条件，记录图像名
        if has_yes and has_no:
            valid_image_names.append(image['file_name'])
    
    return valid_image_names

def visualize_bbox_by_filename(filenames, coco_anno_path, image_dir, output_dir=None):
    """
    根据文件名可视化COCO格式标注中的边界框
    
    Args:
        filename (str): 图像文件名（如"image_001.jpg"）
        coco_anno_path (str): COCO标注JSON文件路径
        image_dir (str): 图像文件所在目录
        output_dir (str, optional): 可视化结果保存目录，None则只显示不保存
    """
    # 加载COCO标注数据
    coco = COCO(coco_anno_path)

    for filename in filenames:
    
        # 根据文件名查找图像ID
        image_id = None
        for img_info in coco.dataset['images']:
            if img_info['file_name'] == filename:
                image_id = img_info['id']
                break
        
        if image_id is None:
            print(f"错误: 未找到文件名为 '{filename}' 的图像")
            return False
        
        # 加载图像
        image_path = os.path.join(image_dir, filename)
        if not os.path.exists(image_path):
            print(f"错误: 图像文件 '{image_path}' 不存在")
            return False
            
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 转换颜色空间
        
        # 获取该图像的所有标注
        ann_ids = coco.getAnnIds(imgIds=image_id)
        annotations = coco.loadAnns(ann_ids)
        
        if len(annotations) == 0:
            print(f"提示: 图像 '{filename}' 没有标注信息")
        
        # 创建图形
        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(image)
        ax.axis('off')  # 不显示坐标轴
        #ax.set_title(f"图像: {filename}\n标注数量: {len(annotations)}")
        
        # 绘制每个边界框
        for i, ann in enumerate(annotations):
            # 获取边界框坐标 [x, y, width, height]
            bbox = ann['bbox']
            x, y, w, h = bbox
            
            edgecolor='red'

            if 'belongs' in ann and ann['belongs'] == 'yes':
                edgecolor = 'blue'
            elif 'belongs' in ann and ann['belongs'] == 'no':
                edgecolor = 'yellow'
            
            # 创建矩形框
            rect = plt.Rectangle((x, y), w, h, fill=False, 
                            edgecolor=edgecolor, linewidth=4)
            ax.add_patch(rect)
            
            # 添加类别标签
            category_id = ann['category_id']
            category_name = coco.loadCats(category_id)[0]['name']
            
            # 在框上方添加标签
            # ax.text(x, y-5, category_name, 
            #        fontsize=10, color='red', weight='bold',
            #        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        
        # 去除图形周围的空白区域
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 设置边距为0[6](@ref)
        
        # 显示或保存结果
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"vis_{filename}")
            plt.savefig(output_path, bbox_inches='tight', pad_inches=0.0, dpi=150)
            print(f"可视化结果已保存至: {output_path}")
        else:
            plt.show()
        
        print(f'{filename} done.')
    
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_json', type=str)
    parser.add_argument('--output_json', type=str)
    parser.add_argument('--seen_num', type=int)
    parser.add_argument('--unseen_thre', type=float, default=0.5)
    parser.add_argument('--hebing_seen', action='store_true')
    parser.add_argument('--no_num_limit', action='store_true')
    args = parser.parse_args()


    #filter_coco(args.input_json, args.output_json, args.seen_num, args.hebing_seen, args.no_num_limit, args.unseen_thre)
    #stat_unseen_count(input_anno, output_stat_file, seen_num)

    anno_file = '/home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/instances_train2017_70-79_qwen.json'
    output_path = '/home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/'
    
    old_num = 70
    seen_num = 80
    topks = [5, 10, 20, 30, 40, 50, 100, 200, 400, 800]
    out_prefix = f'instances_train2017_70-79_qwen'
    process_coco(anno_file, old_num, seen_num, topks, output_path, out_prefix)

    # anno_file = '/home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+4/train_positive_8-11_qwen.json'
    # output_path = '/home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+4/'
    # out_prefix = 'train_positive_8-11_qwen'
    # seen_num = 12
    # old_num = 8
    # topks = [5, 10, 20, 30, 40, 50, 100, 200, 400, 800]
    # process_coco(anno_file, old_num, seen_num, topks, output_path, out_prefix)