import numpy as np

# 替换为你的文件路径
file_path = 'test_results/long_term_forecast_IndPensim_672_96_KIBR_Gpt2_IndPensim_sl672_ll576_tl96_lr0.0001_bt256_wd0_hd256_hl3_cosFalse_mixTrue_test_0/pred.npy'

# 加载数据
data = np.load(file_path)

# 查看基本信息
print(f"数据形状 (Shape): {data.shape}")
print(f"数据类型 (Dtype): {data.dtype}")

# 打印前几行数据看看
print("数据内容预览:")
print(data[:5])