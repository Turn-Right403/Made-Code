import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

R_wheel = 64  # mm
l = 0.4
omega = 2

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

t_start = 0
t_end = 3.2
num_points = 1000

V1 = 80  # V1V2具体由电控代码给定
V2 = 30
Vc = (V1 + V2) / 2
R = Vc / omega
a=0.4

t = np.linspace(t_start, t_end, num_points)

# 理论轨迹
x_theory =-R*((l-np.cos(t))*np.cos(t)+(1-l))
y_theory = R * (l - np.cos(t))*np.sin(t)


theta = omega * t
x_circle = R * np.sin(theta)
y_circle = R * (1 - np.cos(theta))

# fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# axes[0, 0].plot(x, y, 'b-', linewidth=2, label='x=0.3960(2.65(t+1.4))\ny=0.99sin(t+1.4)')
# axes[0, 0].scatter(x[0], y[0], color='green', s=100, label=f'起点 (t={t_start})')
# axes[0, 0].scatter(x[-1], y[-1], color='red', s=100, label=f'终点 (t={t_end})')
# axes[0, 0].set_xlabel('x')
# axes[0, 0].set_ylabel('y')
# axes[0, 0].set_title('运动轨迹曲线')
# axes[0, 0].grid(True, alpha=0.3)
# axes[0, 0].legend()

vx = np.gradient(x_theory, t)
vy = np.gradient(y_theory, t)
speed = np.sqrt(vx ** 2 + vy ** 2)

# axes[0, 1].plot(t, vx, 'r-', linewidth=2, label='x方向速度')
# axes[0, 1].plot(t, vy, 'g-', linewidth=2, label='y方向速度')
# axes[0, 1].plot(t, speed, 'b-', linewidth=2, label='合速度')
# axes[0, 1].set_xlabel('时间 t (s)')
# axes[0, 1].set_ylabel('速度')
# axes[0, 1].set_title('速度分量随时间变化')
# axes[0, 1].grid(True, alpha=0.3)
# axes[0, 1].legend()

# axes[1, 0].plot(x_circle, y_circle, 'g-', linewidth=2, label=f'圆弧运动: R={R:.1f}mm')
# axes[1, 0].scatter(x_circle[0], y_circle[0], color='green', s=100, label='起点')
# axes[1, 0].scatter(x_circle[-1], y_circle[-1], color='red', s=100, label='终点')
# axes[1, 0].set_xlabel('x (mm)')
# axes[1, 0].set_ylabel('y (mm)')
# axes[1, 0].set_title(f'差速驱动小车圆弧运动\nVc={Vc}mm/s, ω={omega}rad/s, R={R:.1f}mm')
# axes[1, 0].grid(True, alpha=0.3)
# axes[1, 0].legend()
# axes[1, 0].set_aspect('equal')

x_prime = np.gradient(x_theory, t)
y_prime = np.gradient(y_theory, t)

x_double_prime = np.gradient(x_prime, t)
y_double_prime = np.gradient(y_prime, t)

numerator = (x_prime ** 2 + y_prime ** 2) ** 1.5
denominator = np.abs(x_prime * y_double_prime - y_prime * x_double_prime)
curvature_radius = numerator / denominator
curvature_radius = np.where(denominator != 0, curvature_radius, np.inf)

# axes[1, 1].plot(t, curvature_radius, color='purple', linewidth=2)
# axes[1, 1].set_xlabel('时间 t (s)')
# axes[1, 1].set_ylabel('曲率半径')
# axes[1, 1].set_title('运动轨迹的曲率半径变化')
# axes[1, 1].grid(True, alpha=0.3)
# axes[1, 1].axhline(y=10000, color='r', linestyle='--', alpha=0.5, label='论文限制: R>10m')
# axes[1, 1].set_yscale('log')
# axes[1, 1].legend()

# plt.tight_layout()

output_dir = 'output'
os.makedirs(output_dir, exist_ok=True)
# plt.savefig(os.path.join(output_dir, 'differential_drive_analysis.png'), dpi=300, bbox_inches='tight')
print(f"图像已保存至: {os.path.join(output_dir, 'differential_drive_analysis.png')}")

data = pd.DataFrame({
    '时间(s)': t,
    'x': x_theory,
    'y': y_theory,
    'x方向速度': vx,
    'y方向速度': vy,
    '合速度': speed,
    '曲率半径': curvature_radius
})

csv_path = os.path.join(output_dir, 'motion_analysis_data.csv')
data.to_csv(csv_path, index=False)
print(f"数据已保存至: {csv_path}")

# 以下部分内容借助AI工具
# ========== 改进的双圆弧拟合算法 ==========
def generate_arc(center_x, center_y, radius, start_angle, end_angle, num_points=30):
    """生成圆弧点"""
    angles = np.linspace(start_angle, end_angle, num_points)
    x = center_x + radius * np.cos(angles)
    y = center_y + radius * np.sin(angles)
    return x, y


def fit_double_arc(xA, yA, xB, yB, kA, kB):
    """
    双圆弧拟合两点之间的曲线
    kA, kB: 在A点和B点的曲率（1/曲率半径）
    """
    # 简化版双圆弧拟合：用一个圆弧连接两点
    # 实际应该用两个圆弧，并在中间连接点相切

    # 计算弦长和方向
    dx = xB - xA
    dy = yB - yA
    chord_length = np.sqrt(dx ** 2 + dy ** 2)

    if chord_length < 1e-6:
        return [xA], [yA]

    # 计算平均曲率
    k_avg = (kA + kB) / 2

    if np.abs(k_avg) < 1e-6:
        # 近似直线
        return np.linspace(xA, xB, 30), np.linspace(yA, yB, 30)

    # 计算圆弧半径
    R = 1 / np.abs(k_avg)

    # 计算弦的中垂线方向
    mid_x = (xA + xB) / 2
    mid_y = (yA + yB) / 2

    # 弦的方向向量
    chord_dir = np.array([dx, dy]) / chord_length

    # 中垂线方向（顺时针旋转90度）
    perp_dir = np.array([-chord_dir[1], chord_dir[0]])

    # 计算圆心到弦的距离
    d = np.sqrt(R ** 2 - (chord_length / 2) ** 2)

    # 确定圆心位置（考虑曲率符号）
    if k_avg > 0:
        # 正曲率，圆心在中垂线正方向
        center_x = mid_x + d * perp_dir[0]
        center_y = mid_y + d * perp_dir[1]
    else:
        # 负曲率，圆心在中垂线负方向
        center_x = mid_x - d * perp_dir[0]
        center_y = mid_y - d * perp_dir[1]

    # 计算角度范围
    start_angle = np.arctan2(yA - center_y, xA - center_x)
    end_angle = np.arctan2(yB - center_y, xB - center_x)

    # 确保角度方向正确
    if k_avg > 0 and end_angle < start_angle:
        end_angle += 2 * np.pi
    elif k_avg < 0 and end_angle > start_angle:
        end_angle -= 2 * np.pi

    # 生成圆弧
    return generate_arc(center_x, center_y, R, start_angle, end_angle, 50)


# 选择关键点（列表点）进行双圆弧拟合
# 根据曲率变化选择点：在曲率变化大的地方多选点
num_segments = 15

# 计算曲率变化率
curvature = 1 / curvature_radius
curvature[np.isinf(curvature_radius)] = 0
curvature_change = np.abs(np.gradient(curvature, t))

# 选择点：均匀采样 + 在曲率变化大的地方增加采样
total_weight = np.sum(curvature_change) + len(t)
weights = curvature_change + 1  # 确保每个点至少有一个基本权重

# 累积权重用于采样
cum_weights = np.cumsum(weights)
indices = []
for i in range(num_segments + 1):
    target = i * cum_weights[-1] / num_segments
    idx = np.searchsorted(cum_weights, target)
    idx = min(idx, len(t) - 1)
    indices.append(idx)

indices = np.unique(indices)  # 去重

# 存储实际轨迹
actual_x = []
actual_y = []

# 进行双圆弧拟合
for i in range(len(indices) - 1):
    idx_A = indices[i]
    idx_B = indices[i + 1]

    xA, yA = x_theory[idx_A], y_theory[idx_A]
    xB, yB = x_theory[idx_B], y_theory[idx_B]

    # 获取曲率
    kA = 0 if not np.isfinite(curvature_radius[idx_A]) else 1 / curvature_radius[idx_A]
    kB = 0 if not np.isfinite(curvature_radius[idx_B]) else 1 / curvature_radius[idx_B]

    # 双圆弧拟合
    arc_x, arc_y = fit_double_arc(xA, yA, xB, yB, kA, kB)

    actual_x.extend(arc_x)
    actual_y.extend(arc_y)

# 确保轨迹连续
if len(actual_x) > 0:
    # 移除可能的重复点
    actual_x = np.array(actual_x)
    actual_y = np.array(actual_y)

    # 对轨迹进行平滑处理
    from scipy import interpolate

    # 参数化轨迹
    t_param = np.linspace(0, 1, len(actual_x))

    # 样条插值
    if len(actual_x) > 3:
        tck_x = interpolate.splrep(t_param, actual_x, s=0)
        tck_y = interpolate.splrep(t_param, actual_y, s=0)

        t_fine = np.linspace(0, 1, 500)
        actual_x = interpolate.splev(t_fine, tck_x, der=0)
        actual_y = interpolate.splev(t_fine, tck_y, der=0)

# ========== 绘制双圆弧拟合图 ==========
plt.figure(figsize=(14, 8))

# 理论轨迹
plt.plot(x_theory, y_theory, 'b-', linewidth=2, alpha=0.6, label='理论轨迹')

# 实际轨迹（双圆弧拟合）
if len(actual_x) > 0:
    plt.plot(actual_x, actual_y, 'r-', linewidth=3, label=f'实际轨迹（双圆弧拟合）', alpha=0.8)

# 标记列表点
plt.scatter(x_theory[indices], y_theory[indices], color='orange', s=60,
            label=f'列表点 ({len(indices)}个)', zorder=5, alpha=0.7)

plt.scatter(x_theory[0], y_theory[0], color='green', s=150, label='起点', zorder=5)
plt.scatter(x_theory[-1], y_theory[-1], color='red', s=150, label='终点', zorder=5)

plt.xlabel('x = 0.3960(2.65(t+1.4))', fontsize=12)
plt.ylabel('y = 0.99sin(t+1.4)', fontsize=12)
plt.title(f'差速驱动小车双圆弧拟合轨迹对比\n时间范围: t={t_start}到{t_end}秒', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.axis('equal')

# 保存拟合图
fit_image_path = os.path.join(output_dir, 'double_arc_fitting_corrected.png')
plt.savefig(fit_image_path, dpi=300, bbox_inches='tight')
print(f"双圆弧拟合图已保存至: {fit_image_path}")

plt.show()

# ========== 输出分析结果 ==========
print("\n曲率半径分析（用于双圆弧拟合）:")
finite_mask = np.isfinite(curvature_radius)
if np.any(finite_mask):
    valid_cr = curvature_radius[finite_mask]
    print(f"最小曲率半径: {np.min(valid_cr):.2f} mm")
    print(f"最大曲率半径: {np.max(valid_cr):.2f} mm")
    print(f"平均曲率半径: {np.mean(valid_cr):.2f} mm")

    valid_points = valid_cr > 10000
    valid_ratio = np.sum(valid_points) / len(valid_points) * 100
    print(f"轨迹点满足曲率半径>10m的比例: {valid_ratio:.1f}%")
    if valid_ratio > 90:
        print("轨迹基本满足论文要求")
    else:
        print("部分轨迹点的曲率半径过小，可能需要更密集的圆弧拟合")
else:
    print("无法计算有效的曲率半径")

# 输出拟合信息
print(f"\n双圆弧拟合信息:")
print(f"列表点数量: {len(indices)}")
print(f"理论轨迹点数: {len(x_theory)}")
print(f"拟合轨迹点数: {len(actual_x) if len(actual_x) > 0 else 'N/A'}")

# 计算拟合误差
if len(actual_x) > 0 and len(actual_y) > 0:
    # 为每个理论点找到最近的拟合点
    errors = []
    for i in range(0, len(x_theory), 10):  # 每隔10个点采样
        distances = []
        for j in range(len(actual_x)):
            dist = np.sqrt((x_theory[i] - actual_x[j]) ** 2 + (y_theory[i] - actual_y[j]) ** 2)
            distances.append(dist)
        if distances:
            errors.append(np.min(distances))

    if errors:
        print(f"平均拟合误差: {np.mean(errors):.2f} mm")
        print(f"最大拟合误差: {np.max(errors):.2f} mm")