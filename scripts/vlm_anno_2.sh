# CUDA_VISIBLE_DEVICES=0 python vlm_anno.py \
# --input_json /home/ct/data/sjl/datasets/coco/my_annotations/70+10/instances_train2017_70-79.json \
# --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/70+10/ \
# --output_json instances_train2017_70-79_qwen.json \
# --seen_num 80 \
# --model 'qwen'

# python vlm_anno.py \
# --input_json /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+1_4/train_positive_8-8.json \
# --output_path /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+1_4 \
# --output_json train_positive_8-8_qwen.json \
# --seen_num 9 \
# --model 'qwen'

python vlm_pl.py \
    --input_json /home/ct/data/sjl/datasets/coco/annotations/40+10_4/instances_train2017_40-49.json \
    --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/ \
    --output_json instances_train2017_40-49_qwen_revise.json \
    --input_pred /home/ct/data/sjl/GCD/dino-4scale_r50_8xb2-12e_coco_40-49_pred.pkl \
    --old_num=40