import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 获取上一级目录路径
parent_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))

# 查找 .npy 文件（包含完整路径）
try:
    npy_files = [os.path.join(parent_dir, f) for f in os.listdir(parent_dir) if f.endswith(".npy")]
except FileNotFoundError:
    print("错误：无法访问目录！请检查文件路径。")
    exit()

# 如果没有找到 .npy 文件
if not npy_files:
    print("没有找到 .npy 数据文件！")
    exit()

# 让用户选择文件
if len(npy_files) > 1:
    print("找到多个 .npy 数据文件，请选择一个处理：")
    for idx, file in enumerate(npy_files, start=1):
        print(f"{idx}. {os.path.basename(file)}")
    try:
        selected_idx = int(input("请输入选择的文件编号: ")) - 1
        selected_file = npy_files[selected_idx]
    except (ValueError, IndexError):
        print("输入无效，程序退出！")
        exit()
else:
    selected_file = npy_files[0]

# 加载数据
try:
    data = np.load(selected_file)
except Exception as e:
    print(f"错误：无法加载 .npy 文件！详细信息：{e}")
    exit()

# 安全获取用户输入
def get_int_input(prompt, default):
    user_input = input(f"{prompt}（默认 {default}）: ")
    try:
        return int(user_input)
    except ValueError:
        return default

bin_beg = get_int_input("请输入 bin_beg 的值", 1500)
bin_end = get_int_input("请输入 bin_end 的值", 1750)

bin_beg = max(0, min(bin_beg, data.shape[1] - 1))
bin_end = max(bin_beg + 1, min(bin_end, data.shape[1]))

print(f"选中的文件: {os.path.basename(selected_file)}")
print(f"bin_beg: {bin_beg}, bin_end: {bin_end}")

# 定义高斯函数
def gaussian(x, A, mu, sigma):
    return A * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))

# 计算 FWHM
def calculate_fwhm(sigma):
    return 2 * np.sqrt(2 * np.log(2)) * sigma

# 计算特定阈值的宽度
def calculate_width(fitted_x, fitted_y, threshold):
    peak_value = np.max(fitted_y)
    cutoff = peak_value * threshold
    above_threshold = fitted_x[fitted_y >= cutoff]

    if len(above_threshold) < 2:
        return 0, 0, 0  # Start, End, Width 全设为 0

    left, right = above_threshold[0], above_threshold[-1]
    width = round(right - left, 6)
    return left, right, 0 if width > 50 else width

# 创建保存图片的文件夹
output_folder = "gaussian_fit_png"
os.makedirs(output_folder, exist_ok=True)

# 保存计算结果
output_files = {
    "W10_data.txt": 0.1,
    "W50_data.txt": 0.5,
    "W75_data.txt": 0.75,
    "Weq_data.txt": 1.0
}

file_handlers = {name: open(name, "w") for name in output_files}
for f in file_handlers.values():
    f.write("Row_Index\tStart\tEnd\tWidth\n")

# 颜色配置
width_colors = {
    "W10_data.txt": "blue",
    "W50_data.txt": "green",
    "W75_data.txt": "orange",
    "Weq_data.txt": "purple"
}

# 进行拟合并绘制图形
for row in range(data.shape[0]):
    intensity = data[row, bin_beg:bin_end]
    x_data = np.arange(bin_beg, bin_end, dtype=np.float64)

    if np.max(intensity) < 0.025:
        for filename in output_files.keys():
            if filename == "Weq_data.txt":
                # 仅写入 Weq 数据为 0（没有 Start 和 End）
                file_handlers[filename].write(f"{row}\t0\n")
            else:
                # 写入 W10、W50 和 W75 为 0
                file_handlers[filename].write(f"{row}\t0\t0\t0\n")

        plt.figure(figsize=(10, 6))
        plt.plot(x_data, intensity, label='Original Data', color='black', linewidth=2)
        plt.title(f"Row {row} - Original Data (No Fit)")
        plt.xlabel('Bin')
        plt.ylabel('Intensity')
        plt.legend(loc='upper right')
        plt.grid(True)
        plt.savefig(os.path.join(output_folder, f"{row+1}_fit.png"))
        plt.close()
        continue

    guess = [np.max(intensity), x_data[np.argmax(intensity)], 10]

    try:
        popt, _ = curve_fit(gaussian, x_data, intensity, p0=guess)
    except RuntimeError:
        print(f"第 {row} 行数据拟合失败！")
        continue

    A, mu, sigma = popt
    fitted_x = np.linspace(bin_beg, bin_end, 500)
    fitted_y = gaussian(fitted_x, *popt)

    max_fitted_y = np.max(fitted_y)
    weq = np.trapz(fitted_y, fitted_x) / max_fitted_y if max_fitted_y > 0 else 0

    results = {}
    plt.figure(figsize=(10, 6))
    plt.plot(x_data, intensity, label='Original Data', color='black', linewidth=2)
    plt.plot(fitted_x, fitted_y, label='Fitted Gaussian', color='red', linestyle='--')

    legend_labels = ["Original Data", "Fitted Gaussian"]
    legend_handles = [plt.Line2D([0], [0], color="black", linewidth=2),
                      plt.Line2D([0], [0], color="red", linestyle="--")]

    for filename, threshold in output_files.items():
        if filename == "Weq_data.txt":
            if np.max(intensity) >= 0.025:
                file_handlers[filename].write(f"{row}\t{weq:.6f}\n")
            else:
                file_handlers[filename].write(f"{row}\t0\n")
        else:
            start, end, width = calculate_width(fitted_x, fitted_y, threshold)
            file_handlers[filename].write(f"{row}\t{start:.2f}\t{end:.2f}\t{width:.6f}\n")
            results[filename] = (start, end, width)

            plt.hlines(y=gaussian(mu, *popt) * threshold, xmin=start, xmax=end, 
                       linewidth=3, color=width_colors[filename])

            legend_labels.append(f"{filename.split('_')[0]}: {width:.2f}")
            legend_handles.append(plt.Line2D([0], [0], color=width_colors[filename], linewidth=3))

    legend_labels.append(f"Weq: {weq:.6f}")
    legend_handles.append(plt.Line2D([0], [0], color=width_colors["Weq_data.txt"], linewidth=3))

    plt.legend(legend_handles, legend_labels, loc='upper right')
    plt.title(f"Row {row} - Gaussian Fit and Widths")
    plt.xlabel('Bin')
    plt.ylabel('Intensity')
    plt.grid(True)

    plt.savefig(os.path.join(output_folder, f"{row+1}_fit.png"))
    plt.close()

# 关闭文件
for f in file_handlers.values():
    f.close()

print("计算完成，数据已保存，图形已生成！")
print("请手动检查所有 png 图片，查看高斯拟合是否有问题！！！")
