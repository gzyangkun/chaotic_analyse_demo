import numpy as np
import os
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count

# 使用无 GUI 后端，加速图片保存
import matplotlib
matplotlib.use('Agg')

# 获取上一级目录中的 .npy 文件
def get_npy_files():
    parent_folder = os.path.dirname(os.getcwd())  # 获取当前工作目录的上一级目录
    npy_files = [f for f in os.listdir(parent_folder) if f.endswith('.npy')]
    return npy_files

# 提示用户选择文件
def select_file(files):
    if len(files) == 0:
        print("在上一级目录中没有找到 .npy 数据文件。")
        exit(1)
    elif len(files) == 1:
        print(f"发现 1 个文件: {files[0]}，将自动处理该文件。")
        return files[0]
    else:
        print("发现多个 .npy 数据文件，请选择一个文件进行处理：")
        for i, file in enumerate(files):
            print(f"{i + 1}. {file}")
        choice = int(input("请输入要处理的文件编号：")) - 1
        if 0 <= choice < len(files):
            return files[choice]
        else:
            print("无效的选择。")
            exit(1)

# 加载数据文件
def load_data(file):
    file_path = os.path.join(os.path.dirname(os.getcwd()), file)
    if not os.path.isfile(file_path):  # 检查文件是否存在
        print(f"文件 {file} 不存在，请检查文件路径。")
        exit(1)
    data = np.load(file_path)
    return data

# 获取用户输入的 bin_beg 和 bin_end
def get_bin_range():
    try:
        bin_beg = int(input(f"请输入 bin_beg 的值 (默认 1500): ") or 1500)
        bin_end = int(input(f"请输入 bin_end 的值 (默认 1750): ") or 1750)
        return bin_beg, bin_end
    except ValueError:
        print("输入无效，使用默认值 1500 和 1750。")
        return 1500, 1750

# 创建存储图像的文件夹
output_folder = "plot_all_single_pulsar_profile"
os.makedirs(output_folder, exist_ok=True)

# 定义单张图片的保存函数
def save_frame(frame, bin_beg, bin_end, bins, data):
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    ax.plot(bins, data[frame, bin_beg:bin_end], marker='o', linestyle='-', color='r')
    ax.set_xlim(bin_beg, bin_end)
    ax.set_ylim(np.min(data), np.max(data))
    ax.set_xlabel('Phase Bin', fontsize=15)
    ax.set_ylabel('Intensity', fontsize=15)
    ax.set_title(f'Row {frame}: Intensity vs Phase Bin', fontsize=18)
    ax.grid(True)
    
    # 保存文件
    filename = f"{output_folder}/frame_{frame:04d}.png"
    fig.savefig(filename, format='png', dpi=100, bbox_inches='tight')
    
    # 释放内存
    plt.close(fig)

# 并行加速
if __name__ == "__main__":
    npy_files = get_npy_files()
    selected_file = select_file(npy_files)

    # 加载数据
    data = load_data(selected_file)
    n_end = data.shape[0]  # 获取数据的行数

    # 获取 bin_beg 和 bin_end 的值
    bin_beg, bin_end = get_bin_range()

    # 生成 x 轴数据
    bins = np.arange(bin_beg, bin_end)

    # 并行处理图像生成
    num_workers = max(1, cpu_count() // 2)  # 使用 CPU 核心数的一半，避免过载
    print(f"使用 {num_workers} 核心并行生成图像...")

    # 修正：传递 bins 和其他参数
    with Pool(processes=num_workers) as p:
        p.starmap(save_frame, [(frame, bin_beg, bin_end, bins, data) for frame in range(n_end)])

    print(f"所有图像已保存至 {output_folder} 文件夹。")