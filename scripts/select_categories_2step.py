# coding=utf-8
import os
import time
import json

def sel_cat(anno_file, sel_num, output_dir, mode='train'):
    print('Loading annotations into memory...')
    tic = time.time()
    
    # Load the dataset
    dataset = json.load(open(anno_file, 'r'))
    assert isinstance(dataset, dict), 'Annotation file format {} not supported'.format(type(dataset))
    print('Done (t={:0.2f}s)'.format(time.time() - tic))

    # Create the output directory if it does not exist
    os.makedirs(output_dir, exist_ok=True)

    # Sort categories by ID
    dataset['categories'] = sorted(dataset['categories'], key=lambda k: k['id'])

    # Select the first sel_num categories
    sel_cats = dataset['categories'][:sel_num]
    sel_cats_ids = [cat['id'] for cat in sel_cats]

    # Filter annotations and images for the selected categories
    sel_anno, sel_image_ids = [], []
    for anno in dataset['annotations']:
        if anno['category_id'] in sel_cats_ids:
            sel_anno.append(anno)
            sel_image_ids.append(anno['image_id'])

    sel_images = [image for image in dataset['images'] if image['id'] in sel_image_ids]

    # Save the first part of the dataset
    sel_dataset = {'categories': sel_cats, 'annotations': sel_anno, 'images': sel_images}
    output_path = os.path.join(output_dir, os.path.basename(anno_file).replace('.json', '_0-{}.json'.format(sel_num - 1)))
    # with open(output_path, 'w') as fp:
    #     json.dump(sel_dataset, fp, indent=4)
    print(f"Saved {output_path}")

    #if mode == 'train':

    # Select the remaining categories
    sel_cats = dataset['categories'][sel_num:]
    sel_cats_ids = [cat['id'] for cat in sel_cats]

    # Filter annotations and images for the remaining categories
    sel_anno, sel_image_ids = [], []
    for anno in dataset['annotations']:
        if anno['category_id'] in sel_cats_ids:
            sel_anno.append(anno)
            sel_image_ids.append(anno['image_id'])

    sel_images = [image for image in dataset['images'] if image['id'] in sel_image_ids]

    # Ensure the full category list is retained
    #sel_dataset = {'categories': sel_cats, 'annotations': sel_anno, 'images': sel_images}
    sel_dataset = {'categories': dataset['categories'], 'annotations': sel_anno, 'images': sel_images}
    output_path = os.path.join(output_dir, os.path.basename(anno_file).replace('.json', '_{}-79.json'.format(sel_num)))
    with open(output_path, 'w') as fp:
        json.dump(sel_dataset, fp, indent=4)
    print(f"Saved {output_path}")

if __name__ == "__main__":
    sel_num = 70
    #output_dir = '/home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+4/'

    # anno_file_train = '/home/ct/data/lwz/dataset/PIDray/annotations/train_positive.json'
    # sel_cat(anno_file_train, sel_num, output_dir, 'train')

    #anno_file_val = '/home/ct/data/lwz/dataset/PIDray/annotations/test_positive.json'
    
    output_dir = '/home/ct/data/sjl/datasets/coco/annotations/70+10/'
    anno_file_val = '/home/ct/data/sjl/datasets/coco/annotations/instances_val2017.json'
    sel_cat(anno_file_val, sel_num, output_dir, 'val')
