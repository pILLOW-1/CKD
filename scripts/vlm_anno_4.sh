# CUDA_VISIBLE_DEVICES=2 python vlm_anno.py \
# --input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+20_2/instances_train2017_40-59.json \
# --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+20_2/ \
# --output_json instances_train2017_40-59_qwen.json \
# --seen_num 60 \
# --model 'qwen'

# python vlm_anno.py \
# --input_json /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+1_4/train_positive_10-10.json \
# --output_path /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+1_4 \
# --output_json train_positive_10-10_qwen.json \
# --seen_num 11 \
# --model 'qwen'

python vlm_pl.py \
    --input_json /home/ct/data/sjl/datasets/coco/annotations/8+4/instances_train2017_40-59.json \
    --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+20_2/ \
    --output_json instances_train2017_40-59_qwen_revise.json \
    --input_pred /home/ct/data/sjl/GCD/dino-4scale_r50_8xb2-12e_coco_40-59_pred.pkl \
    --old_num=40