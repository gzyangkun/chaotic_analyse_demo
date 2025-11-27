import numpy as np
import matplotlib.pyplot as plt

# 文件名列表
filenames = ['W10_data.txt', 'W50_data.txt', 'W75_data.txt', 'Weq_data.txt']
labels = ['W10', 'W50', 'W75', 'Weq']
colors = ['blue', 'green', 'red', 'purple']  # 不同的颜色

# 图形设置
plt.figure(figsize=(20, 24), dpi=300)  # 增加DPI提高分辨率

# 遍历文件读取数据并绘图
for i, filename in enumerate(filenames):
    # 如果是 Weq_data.txt，直接读取两列
    if filename == 'Weq_data.txt':
        data = np.loadtxt(filename, skiprows=1)  # 直接读取所有数据（两列）
    else:
        # 其他文件选择需要的列（第一列和第四列）
        data = np.loadtxt(filename, skiprows=1)[:, [0, 3]]  # 选择第一列和第四列

    # 分离时间和功率谱数值
    time = data[:, 0]
    power = data[:, 1]

    # 在子图中绘制
    ax = plt.subplot(len(filenames), 1, i + 1)
    ax.plot(time, power, label=labels[i], color=colors[i], linewidth=0.5, marker='o', markersize=1)  # 添加标记和调整线宽
    
    # 设置标签字体和大小
    ax.set_xlabel('Time', fontsize=16)
    ax.set_ylabel(labels[i], fontsize=16)
    
    # 设置网格和背景
    ax.grid(True, which='both', linestyle='--', linewidth=0.7)  # 更细的网格线
    ax.set_facecolor('white')  # 背景色
    
    # 设置图例
    ax.legend(fontsize=14)
    
    # 设置刻度字体和大小
    ax.tick_params(axis='both', which='major', labelsize=12)

# 调整布局并显示图像
plt.tight_layout()
plt.savefig('drawing_w10_w50_w75_weq.png', dpi=300)  # 保存时设置DPI提高分辨率
plt.show()
