import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.stats import LombScargle  # Import Lomb-Scargle
from scipy.optimize import curve_fit
import platform

# 提示用户安装必要库
required_packages = ["openpyxl", "scipy", "matplotlib", "pandas", "numpy", "astropy"]
missing_packages = [pkg for pkg in required_packages if not __import__(pkg, fromlist=[''])]

if missing_packages:
    print(f"⚠️ 缺少以下库，请手动安装: {', '.join(missing_packages)}")
    sys.exit(1)

# 设置 Matplotlib 中文字体
if platform.system() == "Windows":
    plt.rcParams["font.sans-serif"] = ["SimHei"]
elif platform.system() == "Darwin":  # macOS
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 读取 Excel 数据
excel_filename = "../3_smoothing_width_data/smoothed_data_all_windows.xlsx"

# 确保 Excel 文件存在
if not os.path.exists(excel_filename):
    print(f"❌ 错误：文件 {excel_filename} 未找到，请检查路径！")
    sys.exit(1)

excel_data = pd.ExcelFile(excel_filename, engine="openpyxl")

# 结果存储
lomb_scargle_results = []

# 创建存储 lomb_scargle图像的文件夹
output_dir = "lomb_scargle_plots"
os.makedirs(output_dir, exist_ok=True)

print("📊 开始处理数据...\n")

# Step 2: 设置分析频率范围
min_frequency = 0.1  # 最小频率 (Hz)
max_frequency = 200  # 最大频率 (Hz)
num_frequencies = 50000  # 频率点数
frequencies = np.linspace(min_frequency, max_frequency, num_frequencies)

# 遍历所有 sheet
for sheet_idx, sheet_name in enumerate(excel_data.sheet_names):
    print(f"📄 处理数据集 {sheet_idx+1}/{len(excel_data.sheet_names)}: {sheet_name} ...")
    
    df = pd.read_excel(excel_filename, sheet_name=sheet_name, engine="openpyxl")
    time = df["Time"]
    window_sizes = [col for col in df.columns if col != "Time"]

    for win_idx, window in enumerate(window_sizes):
        print(f"  - ({win_idx+1}/{len(window_sizes)}) 计算窗口 {window} 的Lomb-Scargle Power Spectrum...")

        x = df[window].values
        
        # Lomb-Scargle 分析
        power = LombScargle(time, x).power(frequencies)
        
        # 获取频率峰值
        peak_frequency = frequencies[np.argmax(power)]  
        
        # 保存结果
        lomb_scargle_results.append([sheet_name, window, peak_frequency])

        # 绘图
        fig, axs = plt.subplots(2, 1, figsize=(10, 8))

        # 上半部分图：时间 vs 信号值
        axs[0].plot(time, x, label="Intensity", color='blue')
        axs[0].set_title(f"Intensity vs Time ({window})")
        axs[0].set_xlabel("Time")
        axs[0].set_ylabel("Intensity")
        axs[0].grid()

        # 下半部分图：Lomb-Scargle 功率谱
        axs[1].plot(frequencies, power, label="Lomb-Scargle Power Spectrum", color='black')
        axs[1].annotate(f"Peak Frequency: {peak_frequency:.3f} Hz",
                        xy=(peak_frequency, np.max(power)),  # 坐标位置 (频率, 最大功率)
                        xytext=(peak_frequency + 0.5, np.max(power) * 0.8),  # 箭头位置
                        arrowprops=dict(facecolor='red', shrink=0.05),
                        color='red')
        axs[1].set_title(f"Lomb-Scargle Power Spectrum ({window})")
        axs[1].set_xlabel("Frequency (Hz)")
        axs[1].set_ylabel("Power")
        axs[1].grid()

        # 调整布局并保存
        plt.tight_layout()
        plot_filename = os.path.join(output_dir, f"{sheet_name}_{window}_lomb_scargle.png")
        plt.savefig(plot_filename, dpi=300)  # 保存为清晰的图片文件
        plt.close(fig)

        print(f"    ✔ Lomb-Scargle 图像已保存: {plot_filename}")

# 保存结果到 Excel
result_df = pd.DataFrame(lomb_scargle_results, columns=["数据集", "窗口大小", "Dominant Frequency (Hz)"])
result_df.to_excel("lomb_scargle_results.xlsx", index=False, engine="xlsxwriter")

print("\n✅ Lomb-Scargle 分析完成，结果已保存至 lomb_scargle_results.xlsx")
print(f"✅ 所有图像已保存至 {output_dir} 文件夹")
