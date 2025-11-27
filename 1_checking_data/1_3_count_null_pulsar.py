import numpy as np
import matplotlib.pyplot as plt

# 加载数据
data = np.load("../j1909+0122_dat_i1.npy")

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

n_beg = 0
n_end = data.shape[0]  # 获取数据的行数
# 获取 bin_beg 和 bin_end 的值
bin_beg, bin_end = get_bin_range()

# 生成从0到0.1的阈值列表（步长为0.01）
thresholds = np.linspace(0, 0.05, 11)  # 0 到 0.1 之间的 11 个点

# 用于存储每个阈值对应的行数和比例
counts = []
proportions = []

# 遍历每个阈值
for threshold in thresholds:
    count = 0  # 初始化计数器
    
    # 遍历每一行
    for row in range(n_beg, n_end):
        intensity = data[row, bin_beg:bin_end]  # 获取该行的强度数据
        if np.all(intensity < threshold):  # 判断该行所有数据是否都小于阈值
            count += 1
    
    # 计算比例
    total_rows = n_end - n_beg
    proportion = count / total_rows
    
    # 存储结果
    counts.append(count)
    proportions.append(proportion)

# 创建子图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 绘制行数图
ax1.plot(thresholds, counts, marker='o', linestyle='-', color='b')
ax1.set_xlabel('Threshold Value', fontsize=14)
ax1.set_ylabel('Number of Rows', fontsize=14)
ax1.set_title('Number of Rows vs Threshold', fontsize=16)
ax1.grid(True)

# 绘制比例图
ax2.plot(thresholds, proportions, marker='o', linestyle='-', color='r')
ax2.set_xlabel('Threshold Value', fontsize=14)
ax2.set_ylabel('Proportion of Rows', fontsize=14)
ax2.set_title('Proportion of Rows vs Threshold', fontsize=16)
ax2.grid(True)

# 调整布局以避免重叠
plt.tight_layout(pad=3.0)  # pad 参数可以增加子图之间的空隙

# 保存图像为 null_pulsar_counts.png
plt.savefig('null_pulsar_counts.png')

# 显示图形
plt.show()

