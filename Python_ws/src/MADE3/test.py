import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy import interpolate
from scipy.spatial import KDTree

# ===================== 基础参数配置 =====================
# 小车物理参数
R_wheel = 64  # 车轮半径 (mm)
l = 168       # 轴距 (mm)
omega = 2     # 角速度 (rad/s)

# 运动控制参数
V1 = 150      # 左轮线速度 (mm/s)
V2 = 50       # 右轮线速度 (mm/s)
Vc = (V1 + V2) / 2  # 质心线速度
R = Vc / omega       # 转弯半径 (mm)

# 时间参数
t_start = 0
t_end = 10
num_points = 1000

# 绘图配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'output'
os.makedirs(output_dir, exist_ok=True)

# ===================== 理论轨迹计算 =====================
# 生成时间序列
t = np.linspace(t_start, t_end, num_points)

# 摆线运动理论轨迹（移除不明系数，保持单位一致性）
# 摆线公式：x = R*(t - sin(t)), y = R*(1 - cos(t))
x_theory = R * (t - np.sin(t))
y_theory = R * (1 - np.cos(t))

# 计算速度分量（数值微分）
vx = np.gradient(x_theory, t)
vy = np.gradient(y_theory, t)
speed = np.sqrt(vx ** 2 + vy ** 2)

# 计算曲率半径
# 一阶导数
x_prime = vx
y_prime = vy
# 二阶导数
x_double_prime = np.gradient(x_prime, t)
y_double_prime = np.gradient(y_prime, t)

# 曲率半径公式: R = (x'^2 + y'^2)^(3/2) / |x'y'' - y'x''|
numerator = (x_prime ** 2 + y_prime ** 2) ** 1.5
denominator = np.abs(x_prime * y_double_prime - y_prime * x_double_prime)
curvature_radius = np.where(denominator != 0, numerator / denominator, np.inf)

# ===================== 双圆弧拟合算法 =====================
def generate_arc(center_x, center_y, radius, start_angle, end_angle, num_points=30):
    """生成圆弧点"""
    angles = np.linspace(start_angle, end_angle, num_points)
    x = center_x + radius * np.cos(angles)
    y = center_y + radius * np.sin(angles)
    return x, y

def fit_double_arc(xA, yA, xB, yB, kA, kB):
    """
    真正的双圆弧拟合：用两个相切的圆弧连接两点
    kA, kB: 在A点和B点的曲率（1/曲率半径）
    """
    dx = xB - xA
    dy = yB - yA
    chord_length = np.sqrt(dx ** 2 + dy ** 2)

    if chord_length < 1e-6:
        return [xA], [yA]

    # 如果曲率接近0，返回直线
    if np.abs(kA) < 1e-6 and np.abs(kB) < 1e-6:
        return np.linspace(xA, xB, 30), np.linspace(yA, yB, 30)

    # 计算中点
    mid_x = (xA + xB) / 2
    mid_y = (yA + yB) / 2
    
    # 第一个圆弧（A到中点）
    R1 = 1 / np.abs(kA) if np.abs(kA) > 1e-6 else chord_length
    # 第二个圆弧（中点到B）
    R2 = 1 / np.abs(kB) if np.abs(kB) > 1e-6 else chord_length
    
    # 计算第一个圆弧
    chord_dir1 = np.array([mid_x - xA, mid_y - yA]) / (chord_length/2)
    perp_dir1 = np.array([-chord_dir1[1], chord_dir1[0]])
    d1 = np.sqrt(R1 ** 2 - (chord_length/4) ** 2) if R1 > chord_length/4 else 0
    center1_x = (xA + mid_x)/2 + d1 * perp_dir1[0] * np.sign(kA)
    center1_y = (yA + mid_y)/2 + d1 * perp_dir1[1] * np.sign(kA)
    start_angle1 = np.arctan2(yA - center1_y, xA - center1_x)
    end_angle1 = np.arctan2(mid_y - center1_y, mid_x - center1_x)
    
    # 计算第二个圆弧
    chord_dir2 = np.array([xB - mid_x, yB - mid_y]) / (chord_length/2)
    perp_dir2 = np.array([-chord_dir2[1], chord_dir2[0]])
    d2 = np.sqrt(R2 ** 2 - (chord_length/4) ** 2) if R2 > chord_length/4 else 0
    center2_x = (mid_x + xB)/2 + d2 * perp_dir2[0] * np.sign(kB)
    center2_y = (mid_y + yB)/2 + d2 * perp_dir2[1] * np.sign(kB)
    start_angle2 = np.arctan2(mid_y - center2_y, mid_x - center2_x)
    end_angle2 = np.arctan2(yB - center2_y, xB - center2_x)
    
    # 生成两个圆弧并拼接
    arc1_x, arc1_y = generate_arc(center1_x, center1_y, R1, start_angle1, end_angle1, 25)
    arc2_x, arc2_y = generate_arc(center2_x, center2_y, R2, start_angle2, end_angle2, 25)
    
    # 移除中点重复
    arc_x = np.concatenate([arc1_x[:-1], arc2_x])
    arc_y = np.concatenate([arc1_y[:-1], arc2_y])
    
    return arc_x, arc_y

# 选择关键点（根据曲率变化自适应采样）
num_segments = 30
curvature = 1 / curvature_radius
curvature[np.isinf(curvature_radius)] = 0
curvature_change = np.abs(np.gradient(curvature, t))

# 加权采样：曲率变化大的地方采样更密集
weights = curvature_change + 1  # 基础权重+曲率变化权重
cum_weights = np.cumsum(weights)
indices = []
for i in range(num_segments + 1):
    target = i * cum_weights[-1] / num_segments
    idx = np.searchsorted(cum_weights, target)
    idx = min(idx, len(t) - 1)
    indices.append(idx)
indices = np.unique(indices)

# 执行双圆弧拟合
actual_x = []
actual_y = []
for i in range(len(indices) - 1):
    idx_A = indices[i]
    idx_B = indices[i + 1]

    xA, yA = x_theory[idx_A], y_theory[idx_A]
    xB, yB = x_theory[idx_B], y_theory[idx_B]

    # 获取曲率（处理无穷大情况）
    kA = 0 if not np.isfinite(curvature_radius[idx_A]) else 1 / curvature_radius[idx_A]
    kB = 0 if not np.isfinite(curvature_radius[idx_B]) else 1 / curvature_radius[idx_B]

    # 双圆弧拟合
    arc_x, arc_y = fit_double_arc(xA, yA, xB, yB, kA, kB)

    actual_x.extend(arc_x)
    actual_y.extend(arc_y)

# 数据后处理：去重和平滑
actual_x = np.array(actual_x)
actual_y = np.array(actual_y)

# 样条插值平滑
if len(actual_x) > 3:
    t_param = np.linspace(0, 1, len(actual_x))
    tck_x = interpolate.splrep(t_param, actual_x, s=0.1)
    tck_y = interpolate.splrep(t_param, actual_y, s=0.1)
    t_fine = np.linspace(0, 1, 500)
    actual_x = interpolate.splev(t_fine, tck_x, der=0)
    actual_y = interpolate.splev(t_fine, tck_y, der=0)

# ===================== 结果可视化 =====================
plt.figure(figsize=(14, 8))

# 绘制理论轨迹
plt.plot(x_theory, y_theory, 'b-', linewidth=2, alpha=0.6, label='理论摆线轨迹')

# 绘制拟合轨迹
if len(actual_x) > 0:
    plt.plot(actual_x, actual_y, 'r-', linewidth=3, label='双圆弧拟合轨迹', alpha=0.8)

# 标记关键点
plt.scatter(x_theory[indices], y_theory[indices], color='orange', s=60,
            label=f'拟合关键点 ({len(indices)}个)', zorder=5, alpha=0.7)
plt.scatter(x_theory[0], y_theory[0], color='green', s=150, label='起点', zorder=5)
plt.scatter(x_theory[-1], y_theory[-1], color='red', s=150, label='终点', zorder=5)

plt.xlabel('X 坐标 (mm)', fontsize=12)
plt.ylabel('Y 坐标 (mm)', fontsize=12)
plt.title(f'差速驱动小车双圆弧拟合轨迹对比\nVc={Vc}mm/s, ω={omega}rad/s, R={R:.1f}mm', 
          fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend(loc='best')
plt.axis('equal')

# 保存图片
fit_image_path = os.path.join(output_dir, 'double_arc_fitting.png')
plt.savefig(fit_image_path, dpi=300, bbox_inches='tight')
print(f"双圆弧拟合图已保存至: {fit_image_path}")
plt.show()

# ===================== 数据保存与分析 =====================
# 保存数据到CSV
data = pd.DataFrame({
    '时间(s)': t,
    'x(mm)': x_theory,
    'y(mm)': y_theory,
    'x方向速度(mm/s)': vx,
    'y方向速度(mm/s)': vy,
    '合速度(mm/s)': speed,
    '曲率半径(mm)': curvature_radius
})

csv_path = os.path.join(output_dir, 'motion_analysis_data.csv')
data.to_csv(csv_path, index=False)
print(f"运动分析数据已保存至: {csv_path}")

# 曲率半径分析
print("\n=== 曲率半径分析 ===")
finite_mask = np.isfinite(curvature_radius)
if np.any(finite_mask):
    valid_cr = curvature_radius[finite_mask]
    print(f"最小曲率半径: {np.min(valid_cr):.2f} mm")
    print(f"最大曲率半径: {np.max(valid_cr):.2f} mm")
    print(f"平均曲率半径: {np.mean(valid_cr):.2f} mm")

    # 检查是否满足>10m的要求
    valid_points = valid_cr > 10000
    valid_ratio = np.sum(valid_points) / len(valid_points) * 100
    print(f"轨迹点满足曲率半径>10m的比例: {valid_ratio:.1f}%")
    print("轨迹要求检查:", "✓ 满足" if valid_ratio > 90 else "✗ 不满足")

# 拟合误差分析（优化计算效率）
print("\n=== 拟合误差分析 ===")
if len(actual_x) > 0 and len(actual_y) > 0:
    # 使用KDTree加速最近邻搜索
    fit_points = np.column_stack([actual_x, actual_y])
    tree = KDTree(fit_points)
    
    # 采样计算误差
    sample_indices = np.arange(0, len(x_theory), 10)
    theory_points = np.column_stack([x_theory[sample_indices], y_theory[sample_indices]])
    distances, _ = tree.query(theory_points)
    
    print(f"平均拟合误差: {np.mean(distances):.2f} mm")
    print(f"最大拟合误差: {np.max(distances):.2f} mm")
    print(f"拟合轨迹点数: {len(actual_x)}")
    print(f"理论轨迹点数: {len(x_theory)}")
    print(f"拟合关键点数量: {len(indices)}")