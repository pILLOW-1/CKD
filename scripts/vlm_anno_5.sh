# CUDA_VISIBLE_DEVICES=3 python vlm_anno.py \
# --input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+20_2/instances_train2017_60-79.json \
# --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+20_2/ \
# --output_json instances_train2017_60-79_qwen.json \
# --seen_num 80 \
# --model 'qwen'

# python vlm_anno.py \
# --input_json /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+1_4/train_positive_11-11.json \
# --output_path /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+1_4 \
# --output_json train_positive_11-11_qwen.json \
# --seen_num 12 \
# --model 'qwen'

python vlm_pl_xray.py \
    --input_json /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+4/train_positive_8-11.json \
    --output_path /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+4/ \
    --output_json train_positive_8-11_qwen_revise.json \
    --input_pred /home/ct/data/sjl/GCD/dino-4scale_r50_8xb2-12e_coco_8-11_pred.pkl \
    --old_num=8