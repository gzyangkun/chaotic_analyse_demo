import numpy as np
import os

# **获取当前脚本所在的目录，而不是运行 Python 的目录**
script_dir = os.path.dirname(os.path.abspath(__file__))

# **获取脚本所在目录的上一级目录**
parent_dir = os.path.abspath(os.path.join(script_dir, ".."))

# **搜索上一级目录的所有 .npy 文件**
npy_files = [os.path.abspath(os.path.join(parent_dir, f)) for f in os.listdir(parent_dir) if f.endswith(".npy")]

# 如果没有找到 .npy 文件
if not npy_files:
    print(f"未找到 .npy 数据文件，请检查上一级文件夹：{parent_dir}")
    exit(1)

# 选择 .npy 文件
if len(npy_files) > 1:
    print("找到多个 .npy 数据文件：")
    for idx, file in enumerate(npy_files):
        print(f"{idx + 1}: {os.path.basename(file)}")
    
    while True:
        try:
            choice = int(input("请输入要处理的文件编号：")) - 1
            if 0 <= choice < len(npy_files):
                selected_file = npy_files[choice]
                break
            else:
                print("输入错误，请输入有效的编号！")
        except ValueError:
            print("无效输入，请输入数字编号！")
else:
    selected_file = npy_files[0]

print(f"正在处理文件：{selected_file}")

# 加载 .npy 文件
try:
    data = np.load(selected_file)
except Exception as e:
    print(f"加载 .npy 文件失败: {e}")
    exit(1)

# 获取原始文件名（不带路径和扩展名）
filename_without_ext = os.path.splitext(os.path.basename(selected_file))[0]

# **确保 .txt 文件保存在脚本所在目录，而不是 `os.getcwd()`**
output_file = os.path.abspath(os.path.join(script_dir, f"{filename_without_ext}.txt"))

# 打印数据形状和部分内容
print("Shape of data:", data.shape)
if data.size > 0:
    print("Sample data:", data[:5])  # 仅显示前 5 行/元素
else:
    print("警告：数据为空！")

# 保存数据到文本文件
try:
    with open(output_file, "w") as f:
        if data.ndim == 1:  # 一维数组
            for i, val in enumerate(data):
                f.write(f"{i}: {val}\n")
        elif data.ndim == 2:  # 二维数组
            for i, row in enumerate(data):
                f.write(f"{i}: " + " ".join(map(str, row)) + "\n")
        else:
            print("不支持的数组维度:", data.shape)

    print(f"数据已成功保存到 {output_file}")

except Exception as e:
    print(f"写入 .txt 文件失败: {e}")

# 确认文件是否存在
if os.path.exists(output_file):
    print(f"文件已成功创建：{output_file}")
else:
    print("⚠️ 文件未正确生成，请检查代码和文件路径！")
