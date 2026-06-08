# CUDA_VISIBLE_DEVICES=4 python vlm_anno.py \
# --input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+10_4/instances_train2017_40-49.json \
# --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/ \
# --output_json instances_train2017_40-49_qwen.json \
# --seen_num 50 \
# --model 'qwen'

python vlm_pl_xray.py \
    --input_json /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/6+6/train_positive_6-11.json \
    --output_path /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/6+6/ \
    --output_json train_positive_6-11_qwen_revise.json \
    --input_pred /home/ct/data/sjl/GCD/dino-4scale_r50_8xb2-12e_coco_6-11_pred.pkl \
    --old_num=6