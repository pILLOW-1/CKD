# checkpoint_path='./work_dirs/dino-4scale_r50_8xb2-12e_coco_0-7/epoch_12.pth'
# CUDA_VISIBLE_DEVICES=4 bash ./tools/sjl_dist_test.sh configs/dino/8+4/dino-4scale_r50_8xb2-12e_coco_0-7.py ${checkpoint_path} 1 --out dino-4scale_r50_8xb2-12e_coco_8-11_pred.pkl
# checkpoint_path='./work_dirs/dino-4scale_r50_8xb2-12e_coco_0-5/epoch_12.pth'
# CUDA_VISIBLE_DEVICES=4 bash ./tools/sjl_dist_test.sh configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_0-5.py ${checkpoint_path} 1 --out dino-4scale_r50_8xb2-12e_coco_6-7_pred.pkl

# checkpoint_path='./work_dirs/dino-4scale_r50_8xb2-12e_coco_0-5/epoch_12.pth'
# CUDA_VISIBLE_DEVICES=4 bash ./tools/sjl_dist_test.sh configs/dino/6+6/dino-4scale_r50_8xb2-12e_coco_0-5.py ${checkpoint_path} 1 --out dino-4scale_r50_8xb2-12e_coco_6-11_pred.pkl

# checkpoint_path='./work_dirs/dino-4scale_r50_8xb2-12e_coco_0-7/epoch_12.pth'
# CUDA_VISIBLE_DEVICES=4 bash ./tools/sjl_dist_test.sh configs/dino/8+4/dino-4scale_r50_8xb2-12e_coco_0-7.py ${checkpoint_path} 1 --out dino-4scale_r50_8xb2-12e_coco_8_pred.pkl



# checkpoint_path='./work_dirs/dino-4scale_r50_8xb2-12e_coco_0-39/epoch_12.pth'
# CUDA_VISIBLE_DEVICES=4 bash ./tools/sjl_dist_test.sh configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_0-39.py ${checkpoint_path} 1 --out dino-4scale_r50_8xb2-12e_coco_40-49_pred.pkl

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2/epoch_12.pth'
# PORT=28402 CUDA_VISIBLE_DEVICES=4,5,6,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79/epoch_12.pth'
# PORT=28402 CUDA_VISIBLE_DEVICES=4,5,6,7 bash ./tools/sjl_dist_test.sh configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd/epoch_12.pth'
# PORT=28402 CUDA_VISIBLE_DEVICES=4,5,6,7 bash ./tools/sjl_dist_test.sh configs/dino/dino-4scale_r50_8xb2-12e_coco_70-79_dkd.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft/epoch_12.pth'
# PORT=28402 CUDA_VISIBLE_DEVICES=4,5,6,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_edu/epoch_12.pth'
# PORT=28402 CUDA_VISIBLE_DEVICES=4,5,6,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_edu.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_cosine_mask/epoch_12.pth'
# PORT=28402 CUDA_VISIBLE_DEVICES=4,5,6,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_intra_cosine_mask.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top40_inter_feat_knowledge_recall_mode_2_ablation/epoch_12.pth'
# PORT=28902 CUDA_VISIBLE_DEVICES=2,3,4 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top40_inter_feat_knowledge_recall_mode_2_ablation.py ${checkpoint_path} 3

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_only_hebing/epoch_12.pth'
# PORT=28902 CUDA_VISIBLE_DEVICES=2,3,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_ablation.py ${checkpoint_path} 3

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation/epoch_12.pth'
# PORT=28902 CUDA_VISIBLE_DEVICES=2,3,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation.py ${checkpoint_path} 3

checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd/epoch_12.pth'
PORT=28902 CUDA_VISIBLE_DEVICES=5,6,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top30_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp_sqd.py ${checkpoint_path} 3
