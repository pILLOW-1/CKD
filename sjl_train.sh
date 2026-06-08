# assume that you are under the root directory of this project,

# reproduction

# Two-step(70+10)
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_0-69_scratch_coco.py 4   # train first 70 cats
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_70-79_gcd_scratch_coco.py 4 --amp # train last 10 cats incrementally

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_0-69_scratch_coco_mona.py 4 --amp
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_70-79_gcd_scratch_coco_mona.py 4 --amp

# gdino_inc_40+40_40-79_gcd_scratch_coco
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/40+40/gdino_inc_40+40_40-79_gcd_scratch_coco.py 4 # train last 40 cats incrementally

# freeze backbone
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_0-69_scratch_coco_freeze_backbone.py 4 --resume /home/ct/data/sjl/GCD/work_dirs/gdino_inc_70+10_0-69_scratch_coco_freeze_backbone/epoch_6.pth
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_70-79_gcd_scratch_coco_freeze_backbone.py 4 --resume /home/ct/data/sjl/GCD/work_dirs/gdino_inc_70+10_70-79_gcd_scratch_coco_freeze_backbone/epoch_10.pth

# freeze vision backbone
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_0-69_scratch_coco_freeze_vision_backbone.py 4 --amp
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_70-79_gcd_scratch_coco_freeze_vision_backbone.py 4

# freeze text backbone
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_0-69_scratch_coco_freeze_text_backbone.py 4 --amp
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_70-79_gcd_scratch_coco_freeze_text_backbone.py 4 --amp

# Multi-step(40+10*4)
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/40+40/gdino_inc_40+40_0-39_scratch_coco.py 4   
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/40+10_4/gdino_inc_40+10_4_40-49_gcd_scratch_coco.py 4 --amp
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/40+10_4/gdino_inc_40+10_4_50-59_gcd_scratch_coco.py 4 --amp
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/40+10_4/gdino_inc_40+10_4_60-69_gcd_scratch_coco.py 4 --amp
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/40+10_4/gdino_inc_40+10_4_70-79_gcd_scratch_coco.py 4 --amp 

# dino 70+10 SeqF
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_0-69.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79.py 4 

# # # dino 70+10 dkd
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd.py 4 

# # # # dino 70+10 dkd+contrastive
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_contrastive.py 4 

# G-DINO with pretrained weights SeqF
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_0-69_scratch_coco.py 4 --resume ./work_dirs/gdino_inc_70+10_0-69_scratch_coco/epoch_3.pth
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_70-79_scratch_coco.py 4
# # G-DINO + GCD
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/gdino_inc/70+10/gdino_inc_70+10_70-79_gcd_scratch_coco.py 4

# # dino 40+40 SeqF
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_0-39.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_40-79.py 4

# # dino 40+10_4 SeqF
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_40+10_4_40-49.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_40+10_4_50-59.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_40+10_4_60-69.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79.py 4

# # dino 40+20_2 SeqF
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_40+20_2_40-59.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_40+20_2_60-79.py 4 

# # DINO-SwinL-pretrained 70+10 SeqF
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-5scale_swin-l_8xb2-12e_coco_0-69.py 4 
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-5scale_swin-l_8xb2-12e_coco_70-79.py 4

# # DINO-SwinL-pretrained 70+10 contrastive
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-5scale_swin-l_8xb2-12e_coco_70-79_contrastive.py 4

# # DINO-SwinL-pretrained 70+10 freeze_all
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-5scale_swin-l_8xb2-12e_coco_0-69_freeze_all.py 4 
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-5scale_swin-l_8xb2-12e_coco_70-79_freeze_all.py 4

# # DINO-SwinL-pretrained 70+10 freeze_backbone
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-5scale_swin-l_8xb2-12e_coco_0-69_freeze_backbone.py 4 
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-5scale_swin-l_8xb2-12e_coco_70-79_freeze_backbone.py 4

# # DINO-SwinL-pretrained 70+10 DKD
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-5scale_swin-l_8xb2-12e_coco_70-79_dkd.py 4

# # DINO-SwinL-pretrained 70+10 DKD+contrastive
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-5scale_swin-l_8xb2-12e_coco_70-79_dkd_contrastive.py 4

# # # dino 70+10 dkd
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd.py 4 

# # # dino 70+10 dkd_general
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general.py 4

# # # dino 70+10 dkd_general 
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter.py 4

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_160.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_120.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_num_100.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_num_100_unknown.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_unknown.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_unknown.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_100.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_90.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_85.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_num_200.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_num_300.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_num_400.py 4

# cd scripts
# bash Qwen_anno.sh

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v2_filter_num_100.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v3.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v3_no_dkd.py 4

# cd scripts
# bash Qwen_anno.sh

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v4_filter_num_100.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_num_100.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_num_100.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v2_filter_num_100.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_test_v1_filter_num_100.py 4

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0.9.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0.5.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_0.4_hebing.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_0.3_hebing.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_0.2_hebing.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_0-69_dkd_general_qwen_filter_hebing.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_thre_0.7.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_old.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_0-69_dkd_general_qwen_filter_0.2.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.2.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.2.py 4
#
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_0-39.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_weight_0.7_0-69_0.2.py 4


#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_0-69_dkd_general_qwen_filter_0.2_hebing.py 4

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_0-69_dkd_general_qwen_filter_0.3.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general.py 4 
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.3.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.2.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_hebing_0.2.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0.2_0-69_0.2.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.2_only_old.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.3_top10.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.3_top20.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.3_top30.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_0-69_dkd_general_qwen_filter_0.4.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.4_top20.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.4_top10.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.4_top30.py 4

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_general_qwen_filter_hebing_0-69_0.4_top10_no_dkd.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd.py 4 
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_0-39_qwen_filter_0.3.py 4

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_dkd.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_dkd.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_dkd.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_dkd.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_dkd.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_dkd.py 4 

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_unseen_top20.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_unseen_top20_merged.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_qwen_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_qwen_only_unseen_top20.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_qwen_unseen_top20_merged.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_glm_only_unseen_top20.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_glm_unseen_top20_merged.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_glm_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_glm_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_glm_only_unseen_top20.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_glm_unseen_top20_merged.py 4

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_unseen_top5_merged.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_unseen_top10_merged.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_unseen_top30_merged.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_unseen_top40_merged.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_unseen_top50_merged.py 4

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_only_unseen_top5.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_unseen_top5_merged.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_only_unseen_top10.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_unseen_top10_merged.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_only_unseen_top20.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_unseen_top20_merged.py 4

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_dkd_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_dkd_qwen_only_hebing.py 4 
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_dkd_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_dkd_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_dkd_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_dkd_qwen_only_hebing.py 4 

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_dyq_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_dyq_qwen_only_hebing.py 4 
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_dyq_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_dyq_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_dyq_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_dyq_qwen_only_hebing.py 4 

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dyq.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dyq_qwen_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dyq_qwen_only_hebing.py 4

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_lwf_qwen_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_lwf_qwen_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_lwf_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_lwf_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_lwf_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_lwf_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_lwf_qwen_only_hebing.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_lwf_qwen_only_hebing.py 4 

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_qwen_vlm_pl.py 4 --resume work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_qwen_vlm_pl/epoch_4.pth
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_qwen_vlm_pl_only_hebing.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_qwen_vlm_pl.py 4
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_qwen_vlm_pl_only_hebing.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing_soft.py 4
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_only_hebing_soft.py 4

# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_0-39.py 8
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_0-69.py 8
#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd.py 8
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd.py 8
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_dkd.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_dkd.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_dkd.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_dkd.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_dkd.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_dkd.py 8 

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_lwf.py 8
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_lwf.py 8
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_lwf.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_lwf.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_lwf.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_lwf.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_lwf.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_lwf.py 8 

#PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_qwen_vlm_pl.py 8
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_qwen_vlm_pl.py 8
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_qwen_vlm_pl.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_qwen_vlm_pl.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_qwen_vlm_pl.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_qwen_vlm_pl.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_qwen_vlm_pl.py 8 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_qwen_vlm_pl.py 8 

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_dkd_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_dkd_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_dkd_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_dkd_qwen_only_hebing_soft.py 4

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing_soft.py 4

# PORT=28602 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_unseen_top20_merged_only_reg.py 4
# PORT=28602 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_dkd_qwen_unseen_top20_merged_only_reg.py 4
# PORT=28602 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_dkd_qwen_unseen_top20_merged_only_reg.py 4

# PORT=28602 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_dkd_qwen_unseen_top50_merged_only_reg.py 4
# PORT=28602 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_dkd_qwen_unseen_top50_merged_only_reg.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing_soft.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing_soft.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_0-5.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_dkd_6-11.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_6-7.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_8-9.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_0-1.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_2-3.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_4-5.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_2_6_6-7.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_2_6_8-9.py 4
#



# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_dkd_6-11_qwen_only_hebing_soft.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_2-3_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_4-5_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_2_6_6-7_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_2_6_8-9_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_2_6_10-11_qwen_only_hebing_soft.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/2_6/dino-4scale_r50_8xb2-12e_coco_dkd_2_6_10-11.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_6-7_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_8-9_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_10-11_qwen_only_hebing_soft.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing_soft.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing_soft_loss_mask.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_qwen_only_hebing_soft.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_unseen_top20_merged.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_unseen_top5_merged.py 4

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing_soft.py 4


# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_lwf_qwen_only_hebing_soft.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_lwf_qwen_only_hebing_soft.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_lwf_qwen_only_hebing_soft.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_lwf_qwen_only_hebing_soft.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_lwf_qwen_only_hebing_soft.py 4 
# PORT=28502 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_lwf_qwen_only_hebing_soft.py 4 

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+4/dino-4scale_r50_8xb2-12e_coco_0-7.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+4/dino-4scale_r50_8xb2-12e_coco_dkd_8-11.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_dkd_8.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_dkd_9.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_dkd_10.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_dkd_11.py 4


#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+4/dino-4scale_r50_8xb2-12e_coco_dkd_8-11_qwen_only_hebing_soft.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_inter_clip.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_inter_softclip.py 4

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_inter_feat.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_intra_feat.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_intra_feat.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top5_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_dkd_qwen_revise_unseen_top20_inter_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_dkd_qwen_revise_unseen_top20_inter_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_dkd_qwen_revise_unseen_top20_inter_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_dkd_qwen_revise_unseen_top20_inter_intra_feat.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_dkd_qwen_revise_unseen_top10_inter_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_dkd_qwen_revise_unseen_top10_inter_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_dkd_qwen_revise_unseen_top10_inter_intra_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_dkd_qwen_revise_unseen_top10_inter_intra_feat.py 4



#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_4.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_3.py 4

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2.py 4 
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_3.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_exp.py 4


#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2.py 4

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_0-69.py 8 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_0-69/epoch_2.pth
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd.py 8 # bs8
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd.py 8 # bs16
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_inter_clip.py 4 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_inter_clip/epoch_2.pth #bs8
# #PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_inter_clip.py 4 #bs8
# #PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_cosine.py 8
# #PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_edu.py 8 
# #PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_cosine_mask.py 8
# #PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft.py 8 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft/epoch_7.pth # 0 
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft.py 4 # 0.3
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2.py 4

# #PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat.py 8 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat/epoch_2.pth
# #PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_exp.py 8
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat.py 8
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2.py 8
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2.py 8
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_exp_knowledge_recall_mode_2.py 8 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_exp_knowledge_recall_mode_2/epoch_1.pth
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3,0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2.py 8

# # lwf
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_lwf_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_40-59_lwf_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+20_2/dino-4scale_r50_8xb2-12e_coco_60-79_lwf_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_dkd_6-11_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_dkd_6-11_qwen_revise_knowledge_recall_mode_2.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_lwf_6-11.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+4/dino-4scale_r50_8xb2-12e_coco_lwf_8-11.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_lwf_6-7.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_lwf_8-9.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_lwf_10-11.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_lwf_8.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_lwf_9.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_lwf_10.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_lwf_11.py 4

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_6-7_qwen_revise_unseen_top40_inter_feat_knowledge_recall_mode_2.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_8-9_qwen_revise_unseen_top40_inter_feat_knowledge_recall_mode_2.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_10-11_qwen_revise_unseen_top40_inter_feat_knowledge_recall_mode_2.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_6-7_qwen_revise_knowledge_recall_mode_2.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_8-9_qwen_revise_knowledge_recall_mode_2.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_10-11_qwen_revise_knowledge_recall_mode_2.py 4

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_0.3.py 4
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_0.5.py 4
# # inherit(0.3)
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # recall 40.3（score=0.3）
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # recall (score=0.2)
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen
# upper
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/dino-4scale_r50_8xb2-12e_coco.py 4

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_inter_clip_ablation.py 4 # 0.2

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_ablation.py 4 # 0.4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_ablation.py 4 # 0.5
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # recall 40.6(score=0.5)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # recall 40.3(score=0.4)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # recall (score=0.6)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_ablation.py 4 # 0.6
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_ablation.py 4 # 0.7
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_ablation.py 4 # 0.8
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_cosine_ablation.py 4 # 0.5
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # 41.1 recall + unseen (score=0.5, soft_score=0)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # 40.7 recall + unseen (score=0.5, soft_score=0.05)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen (score=0.5, soft_score=0.04)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen (score=0.5, inherit)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen (score=0.5, soft_score=0)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen (score=0.5, soft_score=0.04)

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_inter_clip_ablation.py 4 # 0.5 inherit
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_cosine_ablation.py 4 # 0.5 inherit
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_edu.py 4 # 0.5 inherit

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation.py 4 # 40.9 recall + unseen (score=0.5, inherit)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top40_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen (score=0.5, inherit)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_cosine_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # 40.7 recall + unseen (score=0.5, soft=0) + cosine
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_edu_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen (score=0.5, soft=0) + edu
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen (score=0.5, soft_score=0) + soft

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation.py 4 # 40.4 recall + unseen (score=0.5, soft=0)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation.py 4 # 40.9 recall + unseen (score=0.5, soft=0)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top40_inter_feat_knowledge_recall_mode_2_ablation.py 4 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top40_inter_feat_knowledge_recall_mode_2_ablation/epoch_1.pth # 40.6 recall + unseen (score=0.5, soft=0)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen (score=0.5, soft=0)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_exp.py 4 # 40.7 recall + unseen (score=0.5, soft=0) exp
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_ablation.py 4 # 0.5
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # recall 40.6(score=0.5)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 #  40.3 recall + unseen (score=0.5, inherit, ukm) + siglip(temp=0.07)
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_edu_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation.py 4 # recall + unseen (score=0.5, inherit, ukm) + edu
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation_0.3.py 4 # 40.3 iou=0.3

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight.py 4
# exp

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_inherit.py 4 # 40.9 recall + unseen (score=0.5, inherit) weight_1
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight.py 4 #recall + unseen (score=0.5, inherit, ukm, weight_0.5) + clip weight=1
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_siglip.py 4 #40.4 recall + unseen (score=0.5, inherit, ukm, weight_0.5) + siglip weight=1
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight.py 4 # 40.5 recall + unseen (score=0.5, inherit, ukm, weight_0.5) + clip weight=2
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight.py 4 # 40.6 recall + unseen (score=0.5, inherit, ukm, weight_0.5) + clip weight=1
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight.py 4 # recall + unseen (score=0.5, inherit, ukm, weight_0.5) + clip weight=5
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation_0.5.py 4 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation_0.5/epoch_1.pth # 41.2 iou=0.5
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation_0.7.py 4 # iou=0.7 40.9
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou.py 4 # 40.5 recall + unseen (score=0.5, inherit， weight_0.5)) iou=0.5

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou.py 4 # 40.1 recall + unseen (score=0.5, inherit， weight_1)) iou=0.5

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou.py 4 # 40.3 recall + unseen (score=0.5, inherit， weight_0.2)) iou=0.5
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_filter.py 4 #  recall + unseen (score=0.5, inherit， weight_0.5, filter) exp iou=0.5

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_single.py 4 # 41.1 recall + unseen (score=0.5, inherit， weight_0.5, single) exp iou=0.5
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_filter.py 4 # 41.1 recall + unseen (score=0.5, inherit， weight_0.5, filter) exp iou=0.5
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp.py 4 # 40.4 recall + unseen (score=0.5, inherit， weight_0.5, Inherit)) exp iou=0.5
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation_weight_iou.py 4 # 40.9 recall + unseen (score=0.5, inherit， weight_0.5)) iou=0.5
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp.py 4 # 40.7 recall + unseen (score=0.5, inherit， weight_0.5)) exp iou=0.5 
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp.py 4 #  recall + unseen (score=0.5, inherit， weight_0.5)) exp iou=0.5 single_push
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp.py 4 #  recall + unseen (score=0.5, inherit， weight_0.5)) exp iou=0.5
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_edu_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # 40.9 SKR + SQD(edu) intra_weight=1
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_cosine_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # 40.5 SKR + SQD(cosine) intra_weight=1
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # 40.7 SKR + SQD(clip)
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_edu_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # 39.7 SKR + SQD(edu) inherit intra_weight=1 +recall
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_cosine_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # 39.9 SKR + SQD(cosine) inherit intra_weight=1 +recall
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # SKR + SQD(clip) inherit +recall

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_edu_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # 41.0 SKR + SQD(edu) intra_weight=1 + rerecall soft_score_thre_0.5
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_cosine_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # SKR + SQD(cosine) intra_weight=1 + rerecall soft_score_thre_0.5
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # SKR + SQD(clip) + rerecall soft_score_thre_0.5
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp.py 4 # 41.2 recall + unseen (score=0.5， weight_0.5)) exp iou=0.7
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp.py 4 # 40.4 recall + unseen (score=0.5， weight_0.5)) exp iou=0.4

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_edu_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # 41.4 SKR + SQD(edu), inherit intra_weight=1 iou=0.7
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_knowledge_recall_mode_2_ablation.py 4  # 41.6 SKR + SQD(clip), inherit inter_weight=10 iou=0.7
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_cosine_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # 41.8 SKR + SQD(cosine), inherit intra_weight=1 iou=0.7
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_qwen_revise_knowledge_recall_mode_2_ablation.py 4 # 42.1 SKR + SQD(cosine, clip), inherit intra_weight=1 inter_weight=10 iou=0.7
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp.py 4 # 41.1 recall + unseen (score=0.5， weight_0.5)) exp iou=0.7 rerun
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd.py 4 # 42.2 CKD weight_0.5
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd.py 4 # 42.0 CKD weight_0.5
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd.py 4 # 41.9 CKD weight_1
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_sqd.py 4 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_sqd/epoch_7.pth # 41.9 CKD weight_0.5 no_exp
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd.py 4 # 42.1 CKD weight_0.2
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd_weight.py 4 # 42.2 CKD weight_0.1
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd_weight.py 4 # 41.9 CKD weight_0.5 global_unseen
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd_weight.py 4 # 42.1 CKD weight_0.5 ukm+recall
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd_weight_2.py 4 # 42.1 CKD weight_0.5 temp_0.1
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd_weight_2.py 4 # 42.1 CKD weight_0.5 temp_0.3
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd_weight_2.py 4 #  CKD weight_0.5 temp_inter_0.04 
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd_weight_2.py 4 # CKD weight_0.3
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd.py 4 # CKD weight_1
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd.py 4 # CKD weight_1
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top40_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd.py 4 # CKD weight_1、

# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_ckd.py 4 #CKD

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_qwen_vlm_pl.py 4 #VLM-PL


# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40-49_ckd.py 4 #CKD(w/o UKM)
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_50-59_ckd.py 4 #CKD(w/o UKM)
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_60-69_ckd.py 4 #CKD(w/o UKM)
# PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/40+10_4/dino-4scale_r50_8xb2-12e_coco_40+10_4_70-79_ckd.py 4 #CKD(w/o UKM)

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/deformable_detr/70+10/deformable-detr_r50_16xb2-50e_coco_70-79_dkd.py 4
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_dkd_6-11_ckd.py 4 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_dkd_6-11_ckd/epoch_9.pth # 46.8 top30
#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_dkd_6-11_ckd_top5.py 4 # 47.7 top5

#PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_dkd_6-11_ckd_top10_weight_inter_1.py 4 --resume /home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_dkd_6-11_ckd_top10_weight_inter_1/epoch_6.pth # 47.2  top10 weight_inter_1

PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+4/dino-4scale_r50_8xb2-12e_coco_dkd_8-11_ckd.py 4 
PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_dkd_8_ckd.py 4 
PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_dkd_9_ckd.py 4
PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_dkd_10_ckd.py 4
PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/8+1_4/dino-4scale_r50_8xb2-12e_coco_dkd_11_ckd.py 4
PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_6-7_ckd.py 4
PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_8-9_ckd.py 4
PORT=28302 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/dist_train.sh ./configs/dino/6+2_3/dino-4scale_r50_8xb2-12e_coco_dkd_10-11_ckd.py 4