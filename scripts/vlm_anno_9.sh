# python vlm_anno.py \
# --input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+20_2/instances_train2017_60-79.json \
# --output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+20_2/ \
# --output_json instances_train2017_60-79_glm.json \
# --seen_num 80 \
# --model 'glm'

python vlm_anno.py \
--input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+10_4/instances_train2017_40-49.json \
--output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/ \
--output_json instances_train2017_40-49_glm.json \
--seen_num 50 \
--model 'glm'

python vlm_anno.py \
--input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+10_4/instances_train2017_50-59.json \
--output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/ \
--output_json instances_train2017_50-59_glm.json \
--seen_num 60 \
--model 'glm'