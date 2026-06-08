# CUDA_VISIBLE_DEVICES=5 python vlm_anno.py \
# --input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+10_4/instances_train2017_50-59.json \
# --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/ \
# --output_json instances_train2017_50-59_qwen.json \
# --seen_num 60 \
# --model 'qwen'

# CUDA_VISIBLE_DEVICES=5 python vlm_anno.py \
# --input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+10_4/instances_train2017_60-69.json \
# --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/ \
# --output_json instances_train2017_60-69_qwen.json \
# --seen_num 70 \
# --model 'qwen'

python vlm_pl_xray.py \
    --input_json /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/6+2_3/train_positive_6-7.json \
    --output_path /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/6+2_3/ \
    --output_json train_positive_6-7_qwen_revise.json \
    --input_pred /home/ct/data/sjl/GCD/dino-4scale_r50_8xb2-12e_coco_6-7_pred.pkl \
    --old_num=6
