# python vlm_anno.py \
# --input_json /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+4/train_positive_8-11.json \
# --output_path /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+4 \
# --output_json train_positive_8-11_qwen.json \
# --seen_num 12 \
# --model 'qwen'

python vlm_pl.py \
    --input_json /home/ct/data/sjl/datasets/coco/annotations/40+40/instances_train2017_40-79.json \
    --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+40/ \
    --output_json instances_train2017_40-79_qwen_revise.json \
    --input_pred /home/ct/data/sjl/GCD/dino-4scale_r50_8xb2-12e_coco_40-79_pred.pkl \
    --old_num=40