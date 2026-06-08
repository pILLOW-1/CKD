
python vlm_anno.py \
--input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+10_4/instances_train2017_60-69.json \
--output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/ \
--output_json instances_train2017_60-69_glm.json \
--seen_num 70 \
--model 'glm'

python vlm_anno.py \
--input_json /home/ct/data/sjl/datasets/coco/my_annotations/40+10_4/instances_train2017_70-79.json \
--output_path /home/ct/data/sjl/datasets/coco/my_annotations_new/40+10_4/ \
--output_json instances_train2017_70-79_glm.json \
--seen_num 80 \
--model 'glm'