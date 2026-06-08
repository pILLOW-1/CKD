import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import pdb
import umap
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.manifold import TSNE
from scipy.stats import gaussian_kde
import numpy as np
from matplotlib import font_manager as fm

import os
cache_dir = os.path.expanduser('~/.cache/matplotlib')
if os.path.exists(cache_dir):
    for f in os.listdir(cache_dir):
        if f.startswith('fontlist'):
            os.remove(os.path.join(cache_dir, f))

# FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
# fm._load_fontmanager(try_read_cache=False)
# fm.fontManager.addfont(FONT_PATH)
# font_prop = fm.FontProperties(fname=FONT_PATH)

FONT_PATH = './SimSun.ttf'  # 或者 './SimHei.ttf'
font_prop = fm.FontProperties(fname=FONT_PATH)

# plt.rcParams['font.family'] = ['Noto Sans CJK JP']

#plt.rcParams['font.family'] = ['sans-serif']
#plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'SimHei', 'WenQuanYi Micro Hei'] # 优先使用SC，备用黑体或文泉驿

plt.rcParams.update({
    'font.size': 15,
    'axes.labelsize': 19,
    'axes.titlesize': 19,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 15,
    'axes.unicode_minus': False,
})

'''
all_scores = [41.5, 41.2, 41.6, 41.5]
    old_scores = [42.1, 41.8, 41.9, 42.0]
    new_scores = [34.9, 34.7, 36.6, 36.0]
'''

def vis_unseen():
    # x-axis
    beta = [10, 20, 30, 40]

    # y-axis values (from the figure)
    all_scores = [41.5, 41.2, 41.6, 41.5]
    old_scores = [42.1, 41.8, 41.9, 42.0]
    new_scores = [34.9, 34.7, 36.6, 36.0]

    plt.figure(figsize=(7, 4))

    # Plot lines
    plt.plot(beta, all_scores, marker='s', linewidth=2, label='全部')
    plt.plot(beta, old_scores, marker='o', linewidth=2, label='旧类')
    plt.plot(beta, new_scores, marker='^', linewidth=2, label='新类')

    # Annotate "All" values
    for x, y in zip(beta, all_scores):
        plt.text(x, y - 1, f'{y:.1f}', ha='center', va='bottom', fontsize=12)

    # Axis settings
    plt.xlabel('未知类数量', fontsize=15, fontproperties=font_prop)
    plt.ylim(34, 45)
    plt.yticks([35, 40, 45])
    plt.xticks([10, 20, 30, 40])
    plt.grid(True, linestyle='-', linewidth=0.5, alpha=0.5)

    # Legend
    plt.legend(loc='upper center', ncol=4, frameon=True, prop=font_prop)

    plt.tight_layout()
    plt.show()
    plt.savefig('unseen_ablation.jpg', dpi=300, bbox_inches='tight')

def get_query(ckpt_path):
    ckpt = torch.load(ckpt_path)['state_dict']

    query_embedding = ckpt['query_embedding.weight'] # [900, 256]

    label_embedding = ckpt['dn_query_generator.label_embedding.weight'] # [70, 256]

    for k in ckpt.keys():
        print(k)

    pdb.set_trace()

    return query_embedding, label_embedding

def scatter_with_density(ax, feat, title):
    x, y = feat[:, 0], feat[:, 1]
    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)  # density

    idx = z.argsort()  # 低密度先画
    x, y, z = x[idx], y[idx], z[idx]

    sc = ax.scatter(
        x, y,
        c=z,
        cmap='viridis',
        s=12
    )

    ax.set_title(title, fontsize=18)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    return sc

def umap_query_vis_all_plain(teacher_q, expert_q, ckd_q):
    """
    teacher_q / expert_q / ckd_q: [900, 256]
    纯 UMAP 降维，不做任何高亮
    """

    # teacher_q = l2_normalize(teacher_q)
    # expert_q = l2_normalize(expert_q)
    # ckd_q = l2_normalize(ckd_q)

    # concat → 保证三者在同一 UMAP 空间
    all_q = torch.cat([teacher_q, expert_q, ckd_q], dim=0)
    all_q = all_q.cpu().numpy()   # [2700, 256]

    # reducer = umap.UMAP(
    #     n_components=2,
    #     n_neighbors=15,
    #     min_dist=0.1,
    #     metric='cosine',
    #     random_state=0
    # )

    reducer = TSNE(
        n_components=2,
        perplexity=30,
        metric='cosine',
        init='pca',
        random_state=0
    )
    emb_2d = reducer.fit_transform(all_q)

    t_q = emb_2d[:900]
    e_q = emb_2d[900:1800]
    c_q = emb_2d[1800:]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, feat, title in zip(
        axes,
        [t_q, e_q, c_q],
        ['Teacher', 'Expert-only', 'CKD']
    ):
        ax.scatter(
            feat[:, 0], feat[:, 1],
            s=12,
            #c='black',
            c=np.arange(len(feat)),
            cmap='viridis',
            alpha=0.6
        )

        ax.set_title(title, fontsize=18)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal')

        for spine in ax.spines.values():
            spine.set_linewidth(2)

    # scatter_with_density(axes[0], t_q, 'Teacher')
    # scatter_with_density(axes[1], e_q, 'Expert-only')
    # scatter_with_density(axes[2], c_q, 'CKD')

    plt.tight_layout()
    plt.savefig('query_vis.jpg', dpi=300, bbox_inches='tight')

def l2_normalize(x, dim=-1, eps=1e-8):
    return x / (x.norm(p=2, dim=dim, keepdim=True) + eps)

def label_distance_vis_l2(teacher_l, expert_l, ckd_l):
    """
    label embedding: [70, 256]
    使用欧式距离
    """

    teacher_l = teacher_l.cpu().numpy()
    expert_l  = expert_l.cpu().numpy()
    ckd_l     = ckd_l.cpu().numpy()

    d_teacher = euclidean_distances(teacher_l)
    d_expert  = euclidean_distances(expert_l)
    d_ckd     = euclidean_distances(ckd_l)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    vmin = min(d_teacher.min(), d_expert.min(), d_ckd.min())
    vmax = max(d_teacher.max(), d_expert.max(), d_ckd.max())

    for ax, dist, title in zip(
        axes,
        [d_teacher, d_expert, d_ckd],
        ['Teacher', 'Expert', 'CKD']
    ):
        im = ax.imshow(dist, cmap='viridis',  interpolation='nearest') # vmin=vmin, vmax=vmax,
        ax.set_title(title, fontsize=18)
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_linewidth(2)

    plt.tight_layout()
    plt.savefig('label_vis.jpg', dpi=300, bbox_inches='tight')

def vis_quali():
    teacher_ckpt_path = '/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_0-69/epoch_12_bs8.pth'
    #expert_ckpt_path = '/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_ablation/epoch_12.pth'
    expert_ckpt_path = '/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79/epoch_12.pth'
    ckd_ckpt_path = '/home/ct/data/sjl/GCD/work_dirs/dino-4scale_r50_8xb2-12e_coco_70-79_dkd_soft_edu_qwen_revise_unseen_top20_inter_feat_knowledge_recall_mode_2_ablation/epoch_12.pth'

    teacher_query, teacher_label = get_query(teacher_ckpt_path)
    expert_query, expert_label = get_query(expert_ckpt_path)
    ckd_query, ckd_label = get_query(ckd_ckpt_path)

    

    #1. umap vis: query, 3个子图排列从左到右：teacher、expert、ckd
    umap_query_vis_all_plain(teacher_query, expert_query, ckd_query)

    #2. distance vis: label, 3个子图排列从左到右：teacher、expert、ckd
    #label_distance_vis_l2(teacher_label, expert_label[:70], ckd_label[:70])

if __name__ == '__main__':
    #vis_quali()
    vis_unseen()