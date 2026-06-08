# CUDA_VISIBLE_DEVICES=1 python vlm_anno.py \
# --input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+40/instances_train2017_40-79.json \
# --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+40/ \
# --output_json instances_train2017_40-79_qwen.json \
# --seen_num 80 \
# --model 'qwen'

# # python filter_anno.py \
# # --input_json /home/ct/data/sjl/datasets/coco/annotations/70+10/instances_train2017_0-69_qwen_test.json \
# # --output_json /home/ct/data/sjl/datasets/coco/annotations/70+10/instances_train2017_0-69_qwen_filter_hebing.json \
# # --seen_num 70 \
# # --hebing_seen true

# # python filter_anno.py \
# # --input_json /home/ct/data/sjl/datasets/coco/annotations/70+10/instances_train2017_0-69_qwen_test.json \
# # --output_json /home/ct/data/sjl/datasets/coco/annotations/70+10/instances_train2017_0-69_qwen_filter.json \
# # --seen_num 70 \
# # --hebing_seen false

# python vlm_anno.py \
# --input_json /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+1_4/train_positive_9-9.json \
# --output_path /home/ct/data/lwz/dataset/PIDray/annotations/class_incremental/8+1_4 \
# --output_json train_positive_9-9_qwen.json \
# --seen_num 10 \
# --model 'qwen'

python vlm_pl.py \
    --input_json /home/ct/data/sjl/datasets/coco/annotations/40+20_2/instances_train2017_40-59.json \
    --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+20_2/ \
    --output_json instances_train2017_40-59_qwen_revise.json \
    --input_pred /home/ct/data/sjl/GCD/dino-4scale_r50_8xb2-12e_coco_40-59_pred.pkl \
    --old_num=40