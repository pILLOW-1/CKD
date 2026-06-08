# # checkpoint_path='./work_dirs/dino-4scale_r50_8xb2-12e_coco_0-69/epoch_12.pth'
# # CUDA_VISIBLE_DEVICES=4 bash ./tools/sjl_dist_test.sh configs/dino/dino-4scale_r50_8xb2-12e_coco_0-69.py ${checkpoint_path} 1 

# checkpoint_path='./work_dirs/dino-4scale_r50_8xb2-12e_coco_0-39/epoch_12.pth'
# PORT=29110 CUDA_VISIBLE_DEVICES=5 bash ./tools/sjl_dist_test.sh configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_0-39.py ${checkpoint_path}  1 --out dino-4scale_r50_8xb2-12e_coco_40-79_pred.pkl

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft/epoch_12.pth'
# PORT=28502 CUDA_VISIBLE_DEVICES=4,5,6,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco/epoch_12.pth'
# PORT=28502 CUDA_VISIBLE_DEVICES=4,5,6,7 bash ./tools/sjl_dist_test.sh configs/dino/dino-4scale_r50_8xb2-12e_coco.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation/epoch_12.pth'
# PORT=27902 CUDA_VISIBLE_DEVICES=2,3,4 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_knowledge_recall_mode_2_ablation.py ${checkpoint_path} 3

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_edu_qwen_revise_knowledge_recall_mode_2_ablation/epoch_12.pth'
# PORT=27902 CUDA_VISIBLE_DEVICES=1,2,3,4,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_edu_qwen_revise_knowledge_recall_mode_2_ablation.py ${checkpoint_path} 5

checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_qwen_revise_knowledge_recall_mode_2_ablation/epoch_12.pth'
PORT=27902 CUDA_VISIBLE_DEVICES=0,1,4,7 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_qwen_revise_knowledge_recall_mode_2_ablation.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_knowledge_recall_mode_2_ablation/epoch_12.pth'
# PORT=27902 CUDA_VISIBLE_DEVICES=1,2,3 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_clip_qwen_revise_knowledge_recall_mode_2_ablation.py ${checkpoint_path} 3

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp/epoch_12.pth'
# PORT=27902 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top10_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp.py ${checkpoint_path} 4

# checkpoint_path='/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp/epoch_12.pth'
# PORT=27902 CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./tools/sjl_dist_test.sh configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation_weight_iou_exp.py ${checkpoint_path} 4