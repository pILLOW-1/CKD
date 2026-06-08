# Integrating LMM and Visual Expert for Incremental Object Detection via Collaborative Knowledge Distillation

## 1. Environment Setup

Refer to [Never-wx/GCD](https://github.com/Never-wx/GCD) for environment configuration.

## 2. Dataset

COCO dataset is used. Dataset splitting scripts are located in the `scripts/` directory:

- `select_categories_2step.py` - Two-step splitting (70+10, 40+40)
- `select_categories_nstep_train.py` - Multi-step training set splitting
- `select_categories_nstep_val.py` - Multi-step validation set splitting

### 2.1 Annotation

Annotation files are available on Hugging Face: [Link](https://huggingface.co/datasets/Pillow-1/ckd_resource/tree/master/annotation)

## 3. Checkpoints

Checkpoints are available on Hugging Face: [Link](https://huggingface.co/datasets/Pillow-1/ckd_resource/tree/master/checkpoints)

- `checkpoints/0_69/checkpoint.pth` - Teacher weights for classes 0-69 (for 70+10 incremental setting)
- `checkpoints/0_39/checkpoint.pth` - Teacher weights for classes 0-39 (for 40+40, 40+10_4, 40+20_2 incremental settings)


## 4. Training

### 4.1 Training Launch Script

Refer to `sjl_train.sh` for training launch commands.

### 4.2 Config Files

#### 70+10 Incremental Setting
- Config: `configs/dino/70+10/dino-4scale_r50_8xb2-12e_coco_70-79_ckd.py`

#### 40+40 Incremental Setting
- Config: `configs/dino/40+40/dino-4scale_r50_8xb2-12e_coco_40-79_ckd.py`

#### 40+10*4 Incremental Setting
- Config: `configs/dino/40+10_4/xxx`

#### 40+20*2 Incremental Setting
- Config: `configs/dino/40+20_2/xxx`

### 4.3 Config Description

The `CONDINOHead` in config files is defined in `mmdet/models/dense_heads/dino_head.py`.

#### Mode Parameter Description

The `mode` field contains the following strategy configurations (comma-separated):

| Parameter | Description |
|-----------|-------------|
| `dkd` | Method is built upon DKD (Decoupled Knowledge Distillation) |
| `general` | Legacy field, can be removed |
| `soft` | Enable CKD (Collaborative Knowledge Distillation) |
| `cosine` | Distance selection method in SQD strategy |
| `clip` | Alignment method in SQD strategy |
| `weight_intra_1` | Intra-class distance coefficient in SQD |
| `weight_inter_10` | Inter-class distance coefficient in SQD |
| `recall_coarse_loc` | SKR strategy setting: consider only IoU recall |
| `recall_0.7` | SKR strategy setting: recall threshold is 0.7 |
| `unseen` | Enable UKM (Unseen Knowledge Mining) strategy |
| `inter_feat` | Perform UKM at feature level |
| `weight_0.5` | UKM loss coefficient |
| `exp` | Use cross-entropy loss |
| `score_0.5` | DKD method parameter: predictions with confidence > 0.5 are considered high-confidence |
| `inherit` | Strategy inherits pre-computed teacher predictions |

### 4.4 Custom Hooks

Custom hooks are located in the `custom_hooks/` directory:

| Hook | Description |
|------|-------------|
| `LoadPartialClsHeadHook` | Load teacher weights to student model's classification head |
| `DKDHook` | Load DKD method (provides teacher prediction results) |
| `DMDHook` | Enable CKD method |

## 5. Testing

Refer to `sjl_test.sh` for testing commands.

## 6. Notes

### VLM Annotation File Generation

VLM annotation file generation scripts are located in the `scripts/` directory:

- `vlm_anno.py` - Main VLM annotation generation script
- `filter_anno.py` - Annotation filtering script
- `save_metainfo.py` - Metainfo saving script

## 7. Acknowledgement

Thanks to [Never-wx/GCD](https://github.com/Never-wx/GCD) for providing dataset splitting script reference and codebase reference.