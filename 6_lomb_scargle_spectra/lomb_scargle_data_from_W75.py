import numpy as np
import matplotlib.pyplot as plt
from astropy.timeseries import LombScargle

# Step 1: 读取数据
filename = '../2_calculating_single_pulsar_width/W75_data.txt'
data = np.loadtxt(filename, skiprows=1)  # 丢弃第一行
print(data.shape)
time = data[:, 0]  # 第一列是时间
time = time - np.min(time)  # 归一化时间轴
x = data[:, 1]     # 第二列是信号值

# Step 2: 设置分析频率范围
min_frequency = 0.01  # 最小频率 (Hz)
max_frequency = 7.5  # 最大频率 (Hz)
num_frequencies = 50000  # 频率点数
frequencies = np.linspace(min_frequency, max_frequency, num_frequencies)
nyquist_frequency = 0.5 / np.median(np.diff(time))
print(f"max_frequency: {max_frequency:.3f} Hz")
print(f"nyquist_frequency: {nyquist_frequency:.3f} Hz")
print("Warning：如果 max_frequency > nyquist_frequency，可能会遇到混叠问题（aliasing）") 

# Step 3: Lomb-Scargle 分析
power = LombScargle(time, x).power(frequencies)


# Step 4: 创建子图
fig, axs = plt.subplots(2, 1, figsize=(10, 12))

# 上半部分图：时间 vs 信号值
axs[0].plot(time, x, label="Internsity", color='blue')
axs[0].set_title("Internsity vs Time")
axs[0].set_xlabel("Time")
axs[0].set_ylabel("Internsity")
axs[0].grid()

# 下半部分图：Lomb-Scargle 功率谱
axs[1].plot(frequencies, power, label="Lomb-Scargle Power Spectrum", color='black')
peak_frequency = frequencies[np.argmax(power)]  # 找到峰值对应的频率
# 标注最大功率的频率，并用红色箭头指示
axs[1].annotate(f"Peak Frequency: {peak_frequency:.3f} Hz",
                xy=(peak_frequency, np.max(power)),  # 坐标位置 (频率, 最大功率)
                xytext=(peak_frequency + 0.5, np.max(power) * 0.8),  # 箭头位置
                arrowprops=dict(facecolor='red', shrink=0.05),
                color='red')
axs[1].set_title("Lomb-Scargle Power Spectrum")
axs[1].set_xlabel("Frequency (Hz)")
axs[1].set_ylabel("Power")
axs[1].grid()

# 调整布局并保存
plt.tight_layout()
plt.savefig("lomb_scargle_combined.png", dpi=300)  # 保存为清晰的图片文件
plt.show()

# 输出结果
best_period = 1 / peak_frequency
print(f"Dominant frequency: {peak_frequency:.3f} Hz")
print(f"Dominant period: {best_period:.3f} seconds")
