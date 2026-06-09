import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# 1. 加载数据并识别 Patch
df = pd.read_csv('dataset/IndPensim/IndPensim.csv')
# 通过 hh (时间) 是否重置来自动识别 Patch
df['patch_id'] = (df['hh'].diff() < 0).cumsum()

# 定义要分析的数字列 (排除时间 hh 和 patch_id)
data_cols = [col for col in df.columns if col not in ['hh', 'patch_id']]

def get_sorted_abs_zscore(data):
    """计算归一化绝对值并排序"""
    # Z-score 归一化
    z = (data - np.mean(data)) / (np.std(data) + 1e-8)
    return np.sort(np.abs(z))[::-1]

# 2. 准备绘图
plt.figure(figsize=(15, 7))

# 我们选取两个代表性的变量进行对比：例如 'Fw' (进料量) 和 'OUR' (氧利用率)
target_cols = ['V','Wt','O2','CO2','OUR','CER'] 

for i, col in enumerate(target_cols):
    plt.subplot(1, len(target_cols), i+1)
    
    # --- 方式A: 全局分析 ---
    global_sorted = get_sorted_abs_zscore(df[col].values)
    
    # --- 方式B: Patch内分析 ---
    # 在每个 patch 内部归一化后合并
    patch_normalized_list = []
    for pid in df['patch_id'].unique():
        patch_data = df[df['patch_id'] == pid][col].values
        if len(patch_data) > 1:
            z_patch = (patch_data - np.mean(patch_data)) / (np.std(patch_data) + 1e-8)
            patch_normalized_list.extend(z_patch)
    
    within_patch_sorted = np.sort(np.abs(patch_normalized_list))[::-1]
    
    # 绘图对比
    x_axis = np.linspace(0, 1, len(global_sorted))
    plt.plot(x_axis, global_sorted, label='Global Normalization', color='red', alpha=0.7)
    plt.plot(x_axis, within_patch_sorted, label='Within-patch Normalization', color='blue', linestyle='--', alpha=0.7)
    
    plt.title(f'Variable: {col}')
    plt.xlabel('Sample Percentage')
    plt.ylabel('|Z-score|')
    plt.legend()
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('indpensim_patch_analysis.png')
plt.show()