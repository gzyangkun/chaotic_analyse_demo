import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
import matplotlib
import os
import pandas as pd

# 确保 xlsxwriter 已安装
try:
    import xlsxwriter
except ImportError:
    import sys
    print("正在安装 xlsxwriter...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "xlsxwriter"])
    import xlsxwriter

# 设置字体，确保支持中文
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 黑体（适用于 Windows）
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 需要处理的文件列表
file_list = ["../2_calculating_single_pulsar_width/W10_data.txt", "../2_calculating_single_pulsar_width/W50_data.txt", "../2_calculating_single_pulsar_width/W75_data.txt", "../2_calculating_single_pulsar_width/Weq_data.txt"]
identifiers = ["w10", "w50", "w75", "weq"]

# 创建 Excel Writer 对象，存储所有数据到不同的 sheet
excel_filename = "smoothed_data_all_windows.xlsx"
with pd.ExcelWriter(excel_filename, engine='xlsxwriter') as writer:
    
    # 创建子图
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    axes = axes.flatten()
    
    for idx, file_path in enumerate(file_list):
        if not os.path.exists(file_path):
            print(f"文件未找到: {file_path}")
            continue

        # 读取数据
        data = np.loadtxt(file_path, skiprows=1)
        time = data[:, 0]  # 时间列
        integrals = data[:, 1]  # 积分值列

        # 定义滑动平均函数
        def moving_average_optimized(data, window_size):
            return uniform_filter1d(data, size=window_size, mode='nearest')

        # 计算窗口大小（对数间隔选择）
        data_length = len(integrals)
        min_window_size = max(1, int(0.001 * data_length))  # 0.1%
        max_window_size = int(0.1 * data_length)  # 10%
        window_sizes = np.unique(np.round(np.logspace(np.log10(min_window_size), np.log10(max_window_size), num=20)).astype(int))

        # 计算所有窗口的平滑结果
        smoothed_results = np.column_stack([time] + [moving_average_optimized(integrals, w) for w in window_sizes])

        # 生成带有文件标识的 sheet 名称
        identifier = identifiers[idx]
        sheet_name = identifier.upper()

        # 存储数据到 Excel 不同 sheet
        df = pd.DataFrame(smoothed_results, columns=["Time"] + list(window_sizes))
        df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"平滑数据已存储至 Excel 表格 {sheet_name} 页")

        # 绘制子图
        ax = axes[idx]
        ax.plot(time, integrals, label="原始数据", color='black', linestyle='--', alpha=0.4)
        for w in window_sizes[::5]:  # 仅绘制部分窗口
            ax.plot(time, moving_average_optimized(integrals, w), label=f"窗口 {w}", alpha=0.5)
        
        ax.set_xlabel("时间 (s)", fontsize=14)
        ax.set_ylabel("单脉冲宽度", fontsize=14)
        ax.set_title(f"{identifier.upper()} 不同窗口大小的平滑效果", fontsize=16)
        ax.legend()
        ax.grid(True)

    # 调整布局并保存总图
    plt.tight_layout()
    combined_image_filename = "comparison_of_smoothing_windows_all.png"
    plt.savefig(combined_image_filename, dpi=300)
    plt.show()
    print(f"所有图像已合并保存至 {combined_image_filename}\n")
