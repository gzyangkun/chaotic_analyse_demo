import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import matplotlib
from matplotlib.animation import FuncAnimation

matplotlib.rcParams["font.sans-serif"] = ["SimHei"]  # 使用黑体
matplotlib.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


def load_acf_data(acf_file):
    """
    加载 ACF 计算出的 λ/2 数据，并返回一个字典，键为数据集名，值为 λ/2。
    """
    if not os.path.exists(acf_file):
        raise FileNotFoundError(f"❌ 错误: {acf_file} 未找到，请检查路径！")
    
    acf_data = pd.read_excel(acf_file, engine="openpyxl")
    acf_dict = {row["数据集"]: row["λ/2"] for _, row in acf_data.iterrows()}
    return acf_dict


def load_smoothed_data(data_file):
    """
    加载平滑数据 Excel 文件，返回数据对象。
    """
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"❌ 错误: {data_file} 未找到，请检查路径！")
    
    excel_data = pd.ExcelFile(data_file, engine="openpyxl")
    return excel_data


def reconstruct_attractor(df, time, dt, tau, m, window, interp_func):
    """
    对每个窗口数据进行吸引子重构，返回重构矩阵。
    """
    # 计算有效长度
    N = len(time) - (m - 1) * int(tau / dt)
    if N <= 0:
        print(f"⚠️ 数据长度不足，无法进行吸引子重构。")
        return None
    
    # 构建重构矩阵
    reconstructed = np.zeros((N, m))
    for i in range(m):
        t_shifted = time[:N] + i * tau
        reconstructed[:, i] = interp_func(t_shifted)
    
    return reconstructed


def plot_attractor(reconstructed, sheet_name, window, output_dir):
    """
    绘制静态吸引子图并保存为PNG文件。
    """
    plt.figure(figsize=(8, 6))
    plt.plot(reconstructed[:, 0], reconstructed[:, 1], lw=0.5, label="Trajectory", color="blue")
    plt.scatter(reconstructed[:, 0], reconstructed[:, 1], color='red', s=2, label="Points")
    plt.title(f"吸引子重构 ({sheet_name} - 窗口 {window})")
    plt.xlabel(r"$X(t)$")
    plt.ylabel(r"$X(t + \tau)$")
    plt.legend()
    plt.grid(True)

    plot_filename = os.path.join(output_dir, f"Attractor_{sheet_name}_window_{window}.png")
    plt.savefig(plot_filename, dpi=300)
    plt.close()
    print(f"    ✔ 吸引子图像已保存: {plot_filename}")


def plot_attractor_dynamic(reconstructed, sheet_name, window, output_dir):
    """
    绘制动态图并保存为 mp4 格式，轨迹点之间有线条连接。
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlim(np.min(reconstructed[:, 0]), np.max(reconstructed[:, 0]))
    ax.set_ylim(np.min(reconstructed[:, 1]), np.max(reconstructed[:, 1]))
    ax.set_title(f"吸引子重构 ({sheet_name} - 窗口 {window})")
    ax.set_xlabel(r"$X(t)$")
    ax.set_ylabel(r"$X(t + \tau)$")
    
    # 初始化散点图和线条
    scatter = ax.scatter([], [], color='red', s=2)
    line, = ax.plot([], [], color='blue', lw=0.5)  # 初始空的线
    
    # 动画更新函数
    def update(frame):
        # 更新散点图
        scatter.set_offsets(reconstructed[:frame, :2])
        
        # 更新轨迹线
        line.set_data(reconstructed[:frame, 0], reconstructed[:frame, 1])
        
        return scatter, line

    # 创建动画
    ani = FuncAnimation(fig, update, frames=len(reconstructed), interval=50, blit=True)

    # 保存为 mp4 文件
    video_filename = os.path.join(output_dir, f"Attractor_{sheet_name}_window_{window}.mp4")
    ani.save(video_filename, writer='ffmpeg', dpi=300)
    print(f"    ✔ 吸引子动态图已保存: {video_filename}")
    plt.close()

def main(acf_file, data_file, output_dir):
    """
    主函数，负责整个吸引子重构的流程。
    """
    # 加载 ACF 数据
    acf_dict = load_acf_data(acf_file)
    
    # 加载平滑数据
    excel_data = load_smoothed_data(data_file)
    
    # 创建结果存储目录
    os.makedirs(output_dir, exist_ok=True)

    print("📊 开始吸引子重构...\n")

    # 遍历 Excel 表格中的每个工作表（数据集）
    for sheet_idx, sheet_name in enumerate(excel_data.sheet_names):
        print(f"📄 处理数据集 {sheet_idx+1}/{len(excel_data.sheet_names)}: {sheet_name} ...")
        
        df = pd.read_excel(data_file, sheet_name=sheet_name, engine="openpyxl")
        if "Time" not in df.columns:
            print(f"⚠️ {sheet_name} 缺少 'Time' 列，跳过此数据集。")
            continue

        time = df["Time"].values
        dt = (time[-1] - time[0]) / (len(time) - 1)  # 计算平均时间间隔
        window_sizes = [col for col in df.columns if col != "Time"]

        if sheet_name not in acf_dict or np.isnan(acf_dict[sheet_name]):
            print(f"⚠️ {sheet_name} 缺少 λ/2 数据，跳过此数据集。")
            continue

        tau = acf_dict[sheet_name]
        if tau <= 0:
            print(f"⚠️ {sheet_name} 的 λ/2 = {tau} 无效，跳过。")
            continue

        step_tau = int(tau / dt)  # tau 对应的步数
        m = 2  # 嵌入维数

        for win_idx, window in enumerate(window_sizes):
            print(f"  - ({win_idx+1}/{len(window_sizes)}) 处理窗口 {window} 的吸引子重构...")

            x = df[window].values
            interp_func = interp1d(time, x, kind='cubic', fill_value="extrapolate")

            reconstructed = reconstruct_attractor(df, time, dt, tau, m, window, interp_func)
            if reconstructed is None:
                continue

            # 生成静态吸引子图
            plot_attractor(reconstructed, sheet_name, window, output_dir)

            # 生成动态图
            plot_attractor_dynamic(reconstructed, sheet_name, window, output_dir)

    print("\n✅ 吸引子重构完成，所有图像和视频已保存至", output_dir)


# 执行主程序
acf_file = "../4_calculating_acf/acf_results.xlsx"
data_file = "../3_smoothing_width_data/smoothed_data_all_windows.xlsx"
output_dir = "attractor_plots"
main(acf_file, data_file, output_dir)
