python vlm_pl.py \
    --input_json /home/ct/data/sjl/datasets/coco/annotations/70+10/instances_train2017_70-79.json \
    --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/70+10/ \
    --output_json instances_train2017_70-79_qwen_revise.json \
    --input_pred /home/ct/data/sjl/GCD/dino-4scale_r50_8xb2-12e_coco_70-79_pred.pkl \
    --old_num=70