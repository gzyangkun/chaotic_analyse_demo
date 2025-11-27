import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import platform

# 提示用户安装必要库
required_packages = ["openpyxl", "scipy", "matplotlib", "pandas", "numpy"]
missing_packages = [pkg for pkg in required_packages if not __import__(pkg, fromlist=[''])]

if missing_packages:
    print(f"⚠️ 缺少以下库，请手动安装: {', '.join(missing_packages)}")
    sys.exit(1)

# 重新导入必要库
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# 设置 Matplotlib 中文字体
if platform.system() == "Windows":
    plt.rcParams["font.sans-serif"] = ["SimHei"]
elif platform.system() == "Darwin":  # macOS
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 计算自相关函数（ACF）
def autocorrelation(x):
    n = len(x)
    x_mean = np.mean(x)
    autocorr = np.correlate(x - x_mean, x - x_mean, mode='full') / np.var(x) / n
    return autocorr[n-1:]

# 抛物线拟合函数（保证 a < 0，即向下开口）
def quadratic(tau, a, b, c):
    return -abs(a) * tau**2 + b * tau + c  # 这里取 -abs(a) 确保 a 为负

# 读取 Excel 数据
excel_filename = "../3_smoothing_width_data/smoothed_data_all_windows.xlsx"

# 确保 Excel 文件存在
if not os.path.exists(excel_filename):
    print(f"❌ 错误：文件 {excel_filename} 未找到，请检查路径！")
    sys.exit(1)

excel_data = pd.ExcelFile(excel_filename, engine="openpyxl")

# 结果存储
acf_results = []

# 创建存储 ACF 图像的文件夹
output_dir = "acf_plots"
os.makedirs(output_dir, exist_ok=True)

print("📊 开始处理数据...\n")

# 遍历所有 sheet
for sheet_idx, sheet_name in enumerate(excel_data.sheet_names):
    print(f"📄 处理数据集 {sheet_idx+1}/{len(excel_data.sheet_names)}: {sheet_name} ...")
    
    df = pd.read_excel(excel_filename, sheet_name=sheet_name, engine="openpyxl")
    time = df["Time"]
    window_sizes = [col for col in df.columns if col != "Time"]

    for win_idx, window in enumerate(window_sizes):
        print(f"  - ({win_idx+1}/{len(window_sizes)}) 计算窗口 {window} 的自相关函数...")

        x = df[window].values

        # 计算 ACF
        autocorr = autocorrelation(x)
        time_lags = np.arange(len(autocorr)) * (time[1] - time[0])  # 计算时间间隔 dt

        # 设置 tau_max，避免过大导致拟合不稳定
        tau_max = min(int(window), 50)  # 限制最大 tau_max = 50
        mask = time_lags <= tau_max
        time_lags_short = time_lags[mask]
        autocorr_short = autocorr[mask]

        # 进行拟合前检查数据点数量
        if len(autocorr_short) > 2:  # 至少需要 3 个数据点来进行拟合
            try:
                params, _ = curve_fit(quadratic, time_lags_short, autocorr_short)
                a, b, c = params
                a = -abs(a)  # 确保 a < 0
                params = (a, b, c)

                # 计算正根 λ
                roots = np.roots([a, b, c])
                positive_roots = roots[roots > 0]
                lambda_time = np.min(positive_roots) if len(positive_roots) > 0 else np.nan  # 取最小正根

                # 存储结果（仅存储拟合成功的数据）
                if not np.isnan(lambda_time):  
                    acf_results.append([sheet_name, window, a, b, c, lambda_time, lambda_time / 2])

                # 绘制 ACF 及拟合曲线
                plt.figure(figsize=(8, 6))
                plt.plot(time_lags_short, autocorr_short, 'o', label="ACF 数据", color="blue")
                plt.plot(time_lags_short, quadratic(time_lags_short, *params), '--', label="二次拟合", color="orange")
                if not np.isnan(lambda_time):
                    plt.axvline(lambda_time, color='red', linestyle='--', label=f"λ = {lambda_time:.4f} s")
                plt.axhline(0, color='gray', linestyle='--')
                plt.xlabel("时间滞后 τ (秒)")
                plt.ylabel("自相关函数 ρ(τ)")
                plt.title(f"{sheet_name} - 窗口 {window}")
                plt.legend()
                plt.grid()

                plot_filename = os.path.join(output_dir, f"ACF_{sheet_name}_window_{window}.png")
                plt.savefig(plot_filename, dpi=300)
                plt.close()

                print(f"    ✔ ACF 图像已保存: {plot_filename}")

            except RuntimeError:
                print(f"⚠️ 拟合失败，跳过窗口 {window}")
        else:
            print(f"⚠️ 数据点不足，跳过窗口 {window} 的拟合")

# 仅当存在有效数据时才保存 Excel 结果
if acf_results:
    result_df = pd.DataFrame(acf_results, columns=["数据集", "窗口大小", "a", "b", "c", "λ", "λ/2"])
    result_df.to_excel("acf_results.xlsx", index=False, engine="xlsxwriter")
    print("\n✅ 自相关函数计算完成，结果已保存至 acf_results.xlsx")
else:
    print("\n⚠️ 没有可保存的数据，未生成 acf_results.xlsx")

print(f"✅ 所有 ACF 图像已保存至 {output_dir} 文件夹")
