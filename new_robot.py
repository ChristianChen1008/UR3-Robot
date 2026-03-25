import rtde_control
import rtde_receive
import time
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
import threading
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Union
import warnings

warnings.filterwarnings("ignore")

# ==================== 基础几何工具 ====================
def _norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))

def _wrap_angle_2pi(a: float) -> float:
    a = a % (2 * math.pi)
    if a < 0:
        a += 2 * math.pi
    return a

def _angle_in_sweep(theta, a0, a1, ccw=True, eps=1e-9):
    if ccw:
        sweep  = _wrap_angle_2pi(a1 - a0)
        offset = _wrap_angle_2pi(theta - a0)
        return offset <= sweep + eps
    else:
        sweep  = _wrap_angle_2pi(a0 - a1)
        offset = _wrap_angle_2pi(a0 - theta)
        return offset <= sweep + eps


# ==================== 抽象几何基类 ====================
class GeometricSegment(ABC):
    @abstractmethod
    def distance(self, point_xy: np.ndarray) -> float: pass
    @abstractmethod
    def sample(self, step_mm: float = 1.0) -> np.ndarray: pass
    @abstractmethod
    def get_endpoints(self) -> Tuple[np.ndarray, np.ndarray]: pass


# ==================== 直线段类 ====================
class LineSegment(GeometricSegment):
    def __init__(self, start_xy, end_xy):
        self.start     = np.array(start_xy, dtype=float)
        self.end       = np.array(end_xy,   dtype=float)
        self.direction = self.end - self.start
        self.length    = _norm(self.direction)
        self.unit_dir  = (self.direction / self.length
                          if self.length > 1e-12 else np.zeros(2))

    def distance(self, point_xy):
        p = np.array(point_xy, dtype=float)
        if self.length < 1e-12:
            return _norm(p - self.start)
        t = np.clip(np.dot(p - self.start, self.unit_dir), 0.0, self.length)
        return _norm(p - (self.start + t * self.unit_dir))

    def sample(self, step_mm=1.0):
        if self.length < 1e-9:
            return np.array([self.start])
        n = max(2, int(self.length / step_mm) + 1)
        return np.array([self.start + t * self.direction
                         for t in np.linspace(0, 1, n)], dtype=float)

    def get_endpoints(self):
        return self.start.copy(), self.end.copy()


# ==================== 圆弧段类 ====================
class ArcSegment(GeometricSegment):
    def __init__(self, center_xy, radius_mm, start_angle_rad,
                 end_angle_rad, ccw=True):
        self.center      = np.array(center_xy, dtype=float)
        self.radius      = float(radius_mm)
        self.start_angle = float(start_angle_rad)
        self.end_angle   = float(end_angle_rad)
        self.ccw         = bool(ccw)
        if ccw:
            self.sweep_angle = _wrap_angle_2pi(end_angle_rad - start_angle_rad)
        else:
            self.sweep_angle = _wrap_angle_2pi(start_angle_rad - end_angle_rad)
        if self.sweep_angle < 1e-9:
            self.sweep_angle = 2 * math.pi
        self.arc_length     = abs(self.radius) * self.sweep_angle
        self.is_full_circle = abs(self.sweep_angle - 2 * math.pi) < 1e-6

    def _pt(self, a):
        return self.center + self.radius * np.array([math.cos(a), math.sin(a)])

    def distance(self, point_xy):
        p = np.array(point_xy, dtype=float)
        v = p - self.center
        d = _norm(v)
        if d < 1e-12:
            return abs(self.radius)
        theta = math.atan2(v[1], v[0])
        if self.is_full_circle or _angle_in_sweep(
                theta, self.start_angle, self.end_angle, self.ccw):
            return abs(d - self.radius)
        p0, p1 = self.get_endpoints()
        return min(_norm(p - p0), _norm(p - p1))

    def sample(self, step_mm=1.0):
        if self.arc_length < 1e-9:
            return np.array([self._pt(self.start_angle)])
        n = max(30, int(self.arc_length / step_mm) + 1)
        pts = []
        for i in range(n):
            t = i / (n - 1)
            a = (self.start_angle + t * self.sweep_angle if self.ccw
                 else self.start_angle - t * self.sweep_angle)
            pts.append(self._pt(a))
        return np.array(pts, dtype=float)

    def get_endpoints(self):
        return self._pt(self.start_angle), self._pt(self.end_angle)


# ==================== 轨迹类 ====================
class Trajectory:
    def __init__(self, name="未命名"):
        self.name     = name
        self.segments: List[GeometricSegment] = []
        self.z_height = None

    def add_line(self, s, e):
        self.segments.append(LineSegment(s, e))

    def add_arc(self, c, r, a0, a1, ccw=True):
        self.segments.append(ArcSegment(c, r, a0, a1, ccw))

    def generate_path_points(self, step_mm=5.0):
        all_pts = []
        for seg in self.segments:
            pts = seg.sample(step_mm)
            if all_pts and _norm(pts[0] - all_pts[-1]) < 1e-6:
                pts = pts[1:]
            all_pts.extend(pts.tolist())
        return np.array(all_pts, dtype=float) if all_pts else np.array([])

    def get_total_length(self):
        total = 0.0
        for seg in self.segments:
            if isinstance(seg, LineSegment):
                total += seg.length
            elif isinstance(seg, ArcSegment):
                total += seg.arc_length
        return total

    def calculate_errors(self, actual_xy, skip_start_points=5):
        """
        计算轨迹误差
        
        参数:
            actual_xy: 实际轨迹点 (n, 2)
            skip_start_points: 跳过开始的点数（排除启动阶段误差）
        
        返回:
            dict: 误差统计信息
        """
        return ErrorAnalyzer.calculate_errors(self, actual_xy, skip_start_points)

    def __len__(self):  return len(self.segments)
    def __str__(self):
        return (f"轨迹 '{self.name}': {len(self.segments)} 段, "
                f"总长度 {self.get_total_length():.1f} 毫米")


# ==================== 误差分析类 ====================
class ErrorAnalyzer:
    @staticmethod
    def calculate_errors(trajectory, actual_xy, skip_start_points=50):
        """
        计算轨迹误差
        
        参数:
            trajectory: 轨迹对象
            actual_xy: 实际轨迹点 (n, 2)
            skip_start_points: 跳过开始的点数（排除启动阶段误差）
        
        返回:
            dict: 误差统计信息
        """
        if len(actual_xy) == 0 or not trajectory.segments:
            return dict(rmse=float("nan"), mean=float("nan"),
                        max=float("nan"),  std=float("nan"),
                        distances=np.array([]))
        
        # 跳过启动阶段的点
        actual_xy_filtered = actual_xy[skip_start_points:] if len(actual_xy) > skip_start_points else actual_xy
        
        if len(actual_xy_filtered) == 0:
            return dict(rmse=float("nan"), mean=float("nan"),
                        max=float("nan"),  std=float("nan"),
                        distances=np.array([]))
        
        dists = np.array([min(s.distance(p) for s in trajectory.segments)
                          for p in actual_xy_filtered])
        return dict(rmse=float(np.sqrt(np.mean(dists**2))),
                    mean=float(np.mean(dists)),
                    max =float(np.max(dists)),
                    std =float(np.std(dists)),
                    distances=dists,
                    total_points=len(actual_xy),
                    skipped_points=skip_start_points)
    
    @staticmethod
    def print_error_summary(stats, name=""):
        """
        打印误差汇总信息
        
        参数:
            stats: 误差统计信息
            name: 轨迹名称
        """
        print(f"\n{'='*50}")
        print(f"轨迹 '{name}' 误差汇总")
        print(f"{'='*50}")
        print(f"均方根误差      : {stats['rmse']:.4f} 毫米")
        print(f"平均误差        : {stats['mean']:.4f} 毫米")
        print(f"最大误差        : {stats['max']:.4f} 毫米")
        print(f"标准差          : {stats['std']:.4f} 毫米")
        print(f"总采样点数      : {stats.get('total_points', len(stats['distances']))}")
        if 'skipped_points' in stats and stats['skipped_points'] > 0:
            print(f"跳过启动点数    : {stats['skipped_points']} (排除启动阶段误差)")
        print(f"有效采样点数    : {len(stats['distances'])}")
        print(f"{'='*50}\n")
    
    @staticmethod
    def analyze_trajectory(trajectory, actual_xy, name=""):
        """
        完整的轨迹误差分析
        
        参数:
            trajectory: 轨迹对象
            actual_xy: 实际轨迹点 (n, 2)
            name: 轨迹名称
        
        返回:
            dict: 误差统计信息
        """
        stats = ErrorAnalyzer.calculate_errors(trajectory, actual_xy)
        ErrorAnalyzer.print_error_summary(stats, name)
        return stats


# ==================== 可视化类 ====================
class TrajectoryVisualizer:
    @staticmethod
    def plot_trajectory_comparison(trajectory, actual_xy,
                                   title=None, figsize=(16, 5), save_dir="测试图样"):
        """
        绘制轨迹对比图
        
        参数:
            trajectory: 轨迹对象
            actual_xy: 实际轨迹点 (n, 2)
            title: 图表标题
            figsize: 图表大小
            save_dir: 保存目录
        
        返回:
            matplotlib.figure.Figure: 图表对象
        """
        import os
        
        # 创建保存目录
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        if title is None:
            title = f"轨迹 '{trajectory.name}' 精度分析"
        ideal  = trajectory.generate_path_points(step_mm=1.0)
        stats  = ErrorAnalyzer.calculate_errors(trajectory, actual_xy)
        dists  = stats["distances"]
        t_axis = np.arange(len(dists)) / 100.0

        fig, axes = plt.subplots(1, 3, figsize=figsize)
        fig.suptitle(title, fontsize=14, fontweight='bold')

        ax = axes[0]
        ax.plot(ideal[:, 0], ideal[:, 1], 'b--', lw=2,
                label='理想轨迹', alpha=0.8)
        ax.plot(actual_xy[:, 0], actual_xy[:, 1], 'r-', lw=1.2,
                alpha=0.4, label='实际轨迹')
        step = max(1, len(actual_xy) // 200)
        ax.scatter(actual_xy[::step, 0], actual_xy[::step, 1],
                   c='red', s=8, alpha=0.6, label='采样点')
        ax.set_xlabel('X 坐标 (毫米)'); ax.set_ylabel('Y 坐标 (毫米)')
        ax.set_title('轨迹对比')
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.set_aspect('equal')

        ax = axes[1]
        ax.plot(t_axis, dists, 'g-', lw=1.0, label='误差')
        ax.axhline(stats["mean"], color='r', ls='--', lw=1.5,
                   label=f'均值 {stats["mean"]:.3f} 毫米')
        ax.fill_between(t_axis,
                        stats["mean"] - stats["std"],
                        stats["mean"] + stats["std"],
                        alpha=0.2, color='orange', label='±1σ')
        ax.set_xlabel('时间 (秒)'); ax.set_ylabel('误差 (毫米)')
        ax.set_title('跟踪误差随时间变化')
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        ax = axes[2]
        ax.hist(dists, bins=30, edgecolor='black',
                alpha=0.7, color='skyblue', density=True)
        ax.axvline(stats["mean"], color='red', ls='--', lw=2,
                   label=f'均值 {stats["mean"]:.3f} 毫米')
        ax.axvline(stats["mean"] + stats["std"],
                   color='orange', ls=':', lw=1.5, label='±1σ')
        ax.axvline(stats["mean"] - stats["std"],
                   color='orange', ls=':', lw=1.5)
        ax.set_xlabel('误差 (毫米)'); ax.set_ylabel('概率密度')
        ax.set_title('误差分布')
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        plt.tight_layout()
        
        # 保存图表
        filename = f"{trajectory.name}_误差分析.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"误差分析图已保存到: {filepath}")
        
        plt.show()
        return fig

    @staticmethod
    def preview_trajectory(trajectory, title=None, figsize=(6, 6), save_dir="测试图样"):
        """
        离线预览轨迹形状（无需连接机器人）
        
        参数:
            trajectory: 轨迹对象
            title: 图表标题
            figsize: 图表大小
            save_dir: 保存目录
        
        返回:
            matplotlib.figure.Figure: 图表对象
        """
        import os
        
        # 创建保存目录
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        ideal = trajectory.generate_path_points(step_mm=0.5)
        fig, ax = plt.subplots(figsize=figsize)
        if title is None:
            title = f"轨迹预览: {trajectory.name}"
        ax.plot(ideal[:, 0], ideal[:, 1], 'b-', lw=1.5)
        ax.plot(ideal[0, 0],  ideal[0, 1],  'bo', markersize=10, label='起点')
        ax.plot(ideal[-1, 0], ideal[-1, 1], 'rs', markersize=8,  label='终点')
        ax.set_xlabel('X 坐标 (毫米)'); ax.set_ylabel('Y 坐标 (毫米)')
        ax.set_title(title); ax.grid(True, alpha=0.3)
        ax.legend(); ax.set_aspect('equal')
        plt.tight_layout()
        
        # 保存图表
        filename = f"{trajectory.name}_轨迹预览.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"轨迹预览图已保存到: {filepath}")
        
        plt.show()
        return fig
    
    @staticmethod
    def plot_3d_trajectory(ideal_trajectory, actual_trajectory, title="3D轨迹对比"):
        """
        绘制3D轨迹对比图
        
        参数:
            ideal_trajectory: 理想轨迹点 (n, 3)
            actual_trajectory: 实际轨迹点 (n, 3)
            title: 图表标题
        
        返回:
            matplotlib.figure.Figure: 图表对象
        """
        # 转换为numpy数组
        ideal_array = np.array(ideal_trajectory) if ideal_trajectory is not None and len(ideal_trajectory) > 0 else None
        actual_array = np.array(actual_trajectory) if actual_trajectory is not None and len(actual_trajectory) > 0 else None
        
        # 创建3D图表
        fig = plt.figure(figsize=(15, 10))
        
        # 3D轨迹图
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        
        if ideal_array is not None:
            ax1.plot(ideal_array[:, 0], ideal_array[:, 1], ideal_array[:, 2], 
                    'b-', linewidth=2, label='理想轨迹', alpha=0.7)
            ax1.scatter(ideal_array[0, 0], ideal_array[0, 1], ideal_array[0, 2], 
                      c='g', s=100, marker='o', label='起点')
            ax1.scatter(ideal_array[-1, 0], ideal_array[-1, 1], ideal_array[-1, 2], 
                      c='r', s=100, marker='s', label='终点')
        
        if actual_array is not None:
            ax1.plot(actual_array[:, 0], actual_array[:, 1], actual_array[:, 2], 
                    'r--', linewidth=1.5, label='实际轨迹', alpha=0.5)
        
        ax1.set_xlabel('X (mm)')
        ax1.set_ylabel('Y (mm)')
        ax1.set_zlabel('Z (mm)')
        ax1.set_title('3D轨迹对比')
        ax1.legend()
        ax1.grid(True)
        
        # XY平面投影
        ax2 = fig.add_subplot(2, 2, 2)
        
        if ideal_array is not None:
            ax2.plot(ideal_array[:, 0], ideal_array[:, 1], 
                    'b-', linewidth=2, label='理想轨迹', alpha=0.7)
        
        if actual_array is not None:
            ax2.plot(actual_array[:, 0], actual_array[:, 1], 
                    'r--', linewidth=1.5, label='实际轨迹', alpha=0.5)
        
        ax2.set_xlabel('X (mm)')
        ax2.set_ylabel('Y (mm)')
        ax2.set_title('XY平面投影')
        ax2.legend()
        ax2.grid(True)
        ax2.axis('equal')
        
        # XZ平面投影
        ax3 = fig.add_subplot(2, 2, 3)
        
        if ideal_array is not None:
            ax3.plot(ideal_array[:, 0], ideal_array[:, 2], 
                    'b-', linewidth=2, label='理想轨迹', alpha=0.7)
        
        if actual_array is not None:
            ax3.plot(actual_array[:, 0], actual_array[:, 2], 
                    'r--', linewidth=1.5, label='实际轨迹', alpha=0.5)
        
        ax3.set_xlabel('X (mm)')
        ax3.set_ylabel('Z (mm)')
        ax3.set_title('XZ平面投影')
        ax3.legend()
        ax3.grid(True)
        ax3.axis('equal')
        
        # YZ平面投影
        ax4 = fig.add_subplot(2, 2, 4)
        
        if ideal_array is not None:
            ax4.plot(ideal_array[:, 1], ideal_array[:, 2], 
                    'b-', linewidth=2, label='理想轨迹', alpha=0.7)
        
        if actual_array is not None:
            ax4.plot(actual_array[:, 1], actual_array[:, 2], 
                    'r--', linewidth=1.5, label='实际轨迹', alpha=0.5)
        
        ax4.set_xlabel('Y (mm)')
        ax4.set_ylabel('Z (mm)')
        ax4.set_title('YZ平面投影')
        ax4.legend()
        ax4.grid(True)
        ax4.axis('equal')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # 保存图表
        output_file = "trajectory_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"轨迹对比图已保存到: {output_file}")
        
        plt.show()
        return fig


# ==================== 机器人控制器 ====================
class RobotController:
    DEFAULT_IP    = "192.168.132.128"
    DEFAULT_SPEED = 100  # mm/s (降低速度以提高精度)
    DEFAULT_ACCEL = 30   # mm/s² (降低加速度以提高精度)
    SAMPLE_RATE   = 125  # 提高采样频率

    def __init__(self, robot_ip=DEFAULT_IP, max_velocity=DEFAULT_SPEED, max_acceleration=DEFAULT_ACCEL):
        self.robot_ip = robot_ip
        self.max_velocity = max_velocity  # mm/s
        self.max_acceleration = max_acceleration  # mm/s²
        
        # 初始化RTDE接口
        self.rtde_c = rtde_control.RTDEControlInterface(robot_ip)
        self.rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)
        
        # 坐标转换偏移量
        self.origin_offset = np.array([-126, -382, 52, 0.009, -3.123, -0.078])
        
        # 控制参数
        self.control_params = {
            'moveL': {'velocity': self.max_velocity, 'acceleration': self.max_acceleration},
            'moveC': {'velocity': self.max_velocity, 'acceleration': self.max_acceleration}
        }
        
        # 轨迹记录
        self.ideal_trajectory = []
        self.actual_trajectory = []
        self.ideal_times = []
        self.actual_times = [] 
        self.recording = False
        self.recording_thread = None
        self.recording_stop_event = threading.Event()
        self.recording_frequency = 125  # 提高采样频率 (Hz) 以获得更精确的数据
        self.start_time = 0
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
        
        print(f"机械臂控制器已初始化")
        print(f"机器人IP: {robot_ip}")
        print(f"最大速度: {self.max_velocity} mm/s")
        print(f"最大加速度: {self.max_acceleration} mm/s²")
        print(f"轨迹采样频率: {self.recording_frequency} Hz")
    
    def coor_to_use(self, coordinate):
        """坐标转换：本地坐标 -> 机器人坐标"""
        coordinate[0] = (coordinate[0] - 126) / 1000.0
        coordinate[1] = (coordinate[1] - 382) / 1000.0
        coordinate[2] = (coordinate[2] + 52) / 1000.0
        return coordinate
    
    def coor_to_look(self, coordinate):
        """坐标转换：机器人坐标 -> 本地坐标"""
        coordinate[0] = coordinate[0] * 1000.0 + 126
        coordinate[1] = coordinate[1] * 1000.0 + 382
        coordinate[2] = coordinate[2] * 1000.0 - 52
        return coordinate
    
    def is_in_range(self, coordinate_mm):
        """检查坐标是否在安全范围内"""
        x_ok = 0 <= coordinate_mm[0] <= 239
        y_ok = 0 <= coordinate_mm[1] <= 185
        z_ok = 0 <= coordinate_mm[2] <= 148
        return x_ok and y_ok and z_ok
    
    def moveL(self, target_position, velocity=None, acceleration=None):
        """
        执行直线运动到目标位置
        
        参数:
            target_position: 目标位置 [x, y, z] 或 [x, y, z, rx, ry, rz]
            velocity: 运动速度 (mm/s)
            acceleration: 运动加速度 (mm/s²)
        
        返回:
            bool: 运动是否成功
        """
        # 使用默认参数
        if velocity is None:
            velocity = self.control_params['moveL']['velocity']
        if acceleration is None:
            acceleration = self.control_params['moveL']['acceleration']
        
        # 检查目标位置是否在安全范围内
        if len(target_position) >= 3:
            position_mm = target_position[:3]
            if not self.is_in_range(position_mm):
                print(f"错误：目标位置 {position_mm} 超出安全范围")
                return False
        
        # 获取当前位置
        current_pose = self.rtde_r.getActualTCPPose()
        
        # 构建完整的目标姿态
        if len(target_position) == 3:
            # 如果只提供了位置，使用当前姿态
            target = target_position + [current_pose[3], current_pose[4], current_pose[5]]
        else:
            target = target_position
        
        # 转换为使用坐标（保留现有坐标转换功能）
        target_used = self.coor_to_use(target.copy())
        
        print(f"执行直线运动到: {target[:3]} mm")
        print(f"速度: {velocity} mm/s, 加速度: {acceleration} mm/s²")
        
        # 执行直线运动
        try:
            # 使用普通运动，需要将速度和加速度从mm/s转换为m/s
            self.rtde_c.moveL(target_used, velocity / 1000, acceleration / 1000)
            
            # 等待运动完成（关键修复）
            self._wait_for_movement_complete(target[:3], velocity)
            
            print("直线运动完成")
            return True
        except Exception as e:
            print(f"直线运动执行错误: {e}")
            return False
    
    def _wait_for_movement_complete(self, target_position, velocity, tolerance=1.0):
        """
        等待运动完成
        
        参数:
            target_position: 目标位置 [x, y, z]
            velocity: 运动速度 (mm/s)
            tolerance: 位置容差 (mm)
        """
        max_wait_time = 10.0  # 最大等待时间（秒）
        start_time = time.time()
        
        while time.time() - start_time < max_wait_time:
            # 获取当前位置
            current_pose = self.rtde_r.getActualTCPPose()
            current_position = self.coor_to_look(current_pose[:3])
            
            # 计算到目标的距离
            distance = self.calculate_distance(current_position, target_position)
            
            # 如果距离小于容差，认为运动完成
            if distance <= tolerance:
                return True
            
            # 短暂等待
            time.sleep(0.01)
        
        print(f"警告：运动等待超时，当前距离目标 {distance:.2f} mm")
        return False
    
    def calculate_distance(self, point1, point2):
        """
        计算两点之间的距离
        
        参数:
            point1: 第一个点 [x, y, z]
            point2: 第二个点 [x, y, z]
        
        返回:
            float: 两点之间的距离（mm）
        """
        return math.sqrt(
            (point1[0] - point2[0]) ** 2 +
            (point1[1] - point2[1]) ** 2 +
            (point1[2] - point2[2]) ** 2
        )
    
    def _calculate_angle_change(self, prev_point, current_point, next_point):
        """
        计算三点之间的角度变化
        
        参数:
            prev_point: 前一个点 [x, y, z]
            current_point: 当前点 [x, y, z]
            next_point: 后一个点 [x, y, z]
        
        返回:
            float: 角度变化（度）
        """
        # 计算向量
        vec1 = [prev_point[0] - current_point[0], prev_point[1] - current_point[1]]
        vec2 = [next_point[0] - current_point[0], next_point[1] - current_point[1]]
        
        # 计算向量长度
        len1 = math.sqrt(vec1[0]**2 + vec1[1]**2)
        len2 = math.sqrt(vec2[0]**2 + vec2[1]**2)
        
        if len1 == 0 or len2 == 0:
            return 0
        
        # 计算点积
        dot_product = vec1[0] * vec2[0] + vec1[1] * vec2[1]
        
        # 计算夹角（弧度）
        angle = math.acos(max(-1, min(1, dot_product / (len1 * len2))))
        
        # 转换为度
        return math.degrees(angle)
    
    def generate_smooth_path(self, waypoints, max_segment_length=5):
        """
        生成平滑的路径，将长线段分割成更短的线段
        
        参数:
            waypoints: 原始路径点列表
            max_segment_length: 最大线段长度（mm）
        
        返回:
            list: 平滑的路径点列表
        """
        smooth_path = []
        
        for i in range(len(waypoints) - 1):
            start = waypoints[i]
            end = waypoints[i + 1]
            
            # 计算两点之间的距离
            distance = self.calculate_distance(start, end)
            
            if distance <= max_segment_length:
                # 如果距离小于等于最大长度，直接添加
                smooth_path.append(start)
            else:
                # 计算需要分割的段数
                num_segments = int(math.ceil(distance / max_segment_length))
                
                # 生成中间点
                for j in range(num_segments):
                    t = j / num_segments
                    x = start[0] + (end[0] - start[0]) * t
                    y = start[1] + (end[1] - start[1]) * t
                    z = start[2] + (end[2] - start[2]) * t
                    smooth_path.append([x, y, z])
        
        # 添加最后一个点
        smooth_path.append(waypoints[-1])
        
        return smooth_path
    
    def moveL_continuous(self, waypoints, velocity=None, acceleration=None, max_segment_length=5):
        """
        执行连续轨迹直线运动
        
        参数:
            waypoints: 路径点列表 [[x1, y1, z1], [x2, y2, z2], ...]
            velocity: 运动速度 (mm/s)
            acceleration: 运动加速度 (mm/s²)
            max_segment_length: 最大线段长度（mm），用于路径平滑
        
        返回:
            bool: 运动是否成功
        """
        # 检查路径点数量
        if len(waypoints) < 2:
            print("错误：至少需要2个路径点")
            return False
        
        # 检查所有路径点是否在安全范围内
        for i, point in enumerate(waypoints):
            if not self.is_in_range(point[:3]):
                print(f"错误：路径点 {i+1} {point[:3]} 超出安全范围")
                return False
        
        # 使用默认速度和加速度
        if velocity is None:
            velocity = self.max_velocity
        if acceleration is None:
            acceleration = self.max_acceleration
        
        # 生成平滑路径
        smooth_path = self.generate_smooth_path(waypoints, max_segment_length)
        print(f"开始执行连续轨迹运动，原始 {len(waypoints)} 个点，平滑后 {len(smooth_path)} 个点")
        
        # 执行连续运动
        for i, point in enumerate(smooth_path):
            # 检测是否为拐点并调整速度
            current_velocity = velocity
            if i > 0 and i < len(smooth_path) - 1:
                prev_point = smooth_path[i-1]
                next_point = smooth_path[i+1]
                angle_change = self._calculate_angle_change(prev_point, point, next_point)
                
                # 如果角度变化较大，降低速度
                if angle_change > 45:  # 角度阈值
                    current_velocity = velocity * 0.5  # 降低到50%速度
                    if i == 0 or i == len(smooth_path) - 1 or (i % 10 == 0):
                        print(f"\n移动到点 {i+1}/{len(smooth_path)}: {[round(p, 1) for p in point[:3]]} mm (减速: {angle_change:.1f}°)")
                else:
                    if i == 0 or i == len(smooth_path) - 1 or (i % 10 == 0):
                        print(f"\n移动到点 {i+1}/{len(smooth_path)}: {[round(p, 1) for p in point[:3]]} mm")
            else:
                if i == 0 or i == len(smooth_path) - 1 or (i % 10 == 0):
                    print(f"\n移动到点 {i+1}/{len(smooth_path)}: {[round(p, 1) for p in point[:3]]} mm")
            
            # 执行直线运动
            success = self.moveL(point, current_velocity, acceleration)
            if not success:
                print("连续轨迹运动失败")
                return False
        
        print("\n连续轨迹运动完成")
        return True
    
    def calculate_circle_center(self, start_point, via_point, end_point):
        """
        计算三点确定的圆的圆心和半径
        
        参数:
            start_point: 起点 [x, y, z]
            via_point: 中间点 [x, y, z]
            end_point: 终点 [x, y, z]
        
        返回:
            tuple: (圆心 [x, y, z], 半径)
        """
        # 提取2D坐标（假设z轴相同）
        x1, y1 = start_point[0], start_point[1]
        x2, y2 = via_point[0], via_point[1]
        x3, y3 = end_point[0], end_point[1]
        
        # 计算圆心
        A = x2 - x1
        B = y2 - y1
        C = x3 - x1
        D = y3 - y1
        E = A * (x1 + x2) + B * (y1 + y2)
        F = C * (x1 + x3) + D * (y1 + y3)
        G = 2 * (A * (y3 - y2) - B * (x3 - x2))
        
        if G == 0:
            print("错误：三点共线，无法确定圆")
            return None, 0
        
        # 计算圆心坐标
        center_x = (D * E - B * F) / G
        center_y = (A * F - C * E) / G
        center_z = start_point[2]  # 保持z轴一致
        
        # 计算半径
        radius = math.sqrt((center_x - x1) ** 2 + (center_y - y1) ** 2)
        
        return [center_x, center_y, center_z], radius
    
    def generate_arc_points(self, start_point, via_point, end_point, num_points=50):
        """
        生成圆弧上的点
        
        参数:
            start_point: 起点 [x, y, z]
            via_point: 中间点 [x, y, z]
            end_point: 终点 [x, y, z]
            num_points: 生成的中间点数量
        
        返回:
            list: 圆弧上的点列表
        """
        # 计算圆心和半径
        center, radius = self.calculate_circle_center(start_point, via_point, end_point)
        if center is None:
            return []
        
        # 计算起点和终点相对于圆心的角度
        def calculate_angle(point):
            dx = point[0] - center[0]
            dy = point[1] - center[1]
            return math.atan2(dy, dx)
        
        start_angle = calculate_angle(start_point)
        end_angle = calculate_angle(end_point)
        
        # 确定旋转方向
        # 通过计算中间点到圆心的向量与起点到终点向量的叉积
        def cross_product(v1, v2):
            return v1[0] * v2[1] - v1[1] * v2[0]
        
        vec_center_start = [start_point[0] - center[0], start_point[1] - center[1]]
        vec_center_via = [via_point[0] - center[0], via_point[1] - center[1]]
        cross = cross_product(vec_center_start, vec_center_via)
        
        # 确定旋转方向
        if cross > 0:
            # 逆时针
            if end_angle < start_angle:
                end_angle += 2 * math.pi
        else:
            # 顺时针
            if end_angle > start_angle:
                end_angle -= 2 * math.pi
        
        # 生成圆弧上的点
        arc_points = []
        for i in range(num_points + 1):
            t = i / num_points
            # 线性插值角度
            angle = start_angle + t * (end_angle - start_angle)
            
            # 计算点坐标
            x = center[0] + radius * math.cos(angle)
            y = center[1] + radius * math.sin(angle)
            z = center[2]
            
            arc_points.append([x, y, z])
        
        return arc_points
    
    def moveC(self, via_point, end_point, velocity=None, acceleration=None, num_points=100):
        """
        执行圆弧运动（模拟moveC功能）
        
        参数:
            via_point: 中间点 [x, y, z]
            end_point: 终点 [x, y, z]
            velocity: 运动速度 (mm/s)
            acceleration: 运动加速度 (mm/s²)
            num_points: 生成的中间点数量（增加以提高精度）
        
        返回:
            bool: 运动是否成功
        """
        # 检查点是否在安全范围内
        if not (self.is_in_range(via_point[:3]) and self.is_in_range(end_point[:3])):
            print("错误：路径点超出安全范围")
            return False
        
        # 获取当前位置作为起点（保留现有坐标转换功能）
        current_pose = self.rtde_r.getActualTCPPose()
        start_point = self.coor_to_look(current_pose[:3])
        
        print(f"执行圆弧运动")
        print(f"起点: {start_point[:3]} mm")
        print(f"中间点: {via_point[:3]} mm")
        print(f"终点: {end_point[:3]} mm")
        
        # 生成圆弧上的点
        arc_points = self.generate_arc_points(start_point, via_point, end_point, num_points)
        if not arc_points:
            print("错误：无法生成圆弧路径")
            return False
        
        # 添加所有圆弧点到理想轨迹
        for point in arc_points:
            self.add_ideal_point(point)
        
        print(f"生成了 {len(arc_points)} 个圆弧路径点")
        
        # 执行连续直线运动（优化路径平滑度，减小线段长度）
        success = self.moveL_continuous(arc_points, velocity, acceleration, max_segment_length=1)
        if success:
            print("圆弧运动完成")
        
        return success
    
    def start_recording(self):
        """
        开始记录实际轨迹
        """
        if self.recording:
            print("轨迹记录已在进行中")
            return
        
        self.actual_trajectory = []
        self.actual_times = []
        self.ideal_trajectory = []
        self.ideal_times = []
        self.recording = True
        self.recording_stop_event.clear()
        self.start_time = time.time()
        
        def record_trajectory():
            while not self.recording_stop_event.is_set():
                try:
                    current_time = time.time() - self.start_time
                    pose = self.rtde_r.getActualTCPPose()
                    # 使用现有的坐标转换功能
                    position = self.coor_to_look(pose[:3])
                    self.actual_trajectory.append(position)
                    self.actual_times.append(current_time)
                    time.sleep(1.0 / self.recording_frequency)
                except Exception as e:
                    print(f"记录错误: {e}")
                    break
        
        self.recording_thread = threading.Thread(target=record_trajectory)
        self.recording_thread.daemon = True
        self.recording_thread.start()
        print("开始记录实际轨迹")
    
    def stop_recording(self):
        """
        停止记录实际轨迹
        """
        if not self.recording:
            print("没有正在进行的轨迹记录")
            return
        
        self.recording_stop_event.set()
        if self.recording_thread:
            self.recording_thread.join(timeout=2)
        self.recording = False
        print(f"停止记录，共记录 {len(self.actual_trajectory)} 个点")
        return self.actual_trajectory
    
    def add_ideal_point(self, point):
        """
        添加理想轨迹点
        """
        current_time = time.time() - self.start_time
        self.ideal_trajectory.append(point)
        self.ideal_times.append(current_time)
    
    def visualize_trajectory(self, title="机械臂运动轨迹对比", save_dir="测试图样"):
        """
        可视化理想与实际轨迹
        
        参数:
            title: 图表标题
            save_dir: 保存目录
        """
        import os
        
        # 创建保存目录
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        if not self.ideal_trajectory and not self.actual_trajectory:
            print("没有轨迹数据可显示")
            return
        
        # 转换为numpy数组
        ideal_array = np.array(self.ideal_trajectory) if self.ideal_trajectory else None
        actual_array = np.array(self.actual_trajectory) if self.actual_trajectory else None
        
        # 创建3D图表
        fig = plt.figure(figsize=(15, 10))
        
        # 3D轨迹图
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        
        if ideal_array is not None:
            ax1.plot(ideal_array[:, 0], ideal_array[:, 1], ideal_array[:, 2], 
                    'b-', linewidth=2, label='理想轨迹', alpha=0.7)
            ax1.scatter(ideal_array[0, 0], ideal_array[0, 1], ideal_array[0, 2], 
                      c='g', s=100, marker='o', label='起点')
            ax1.scatter(ideal_array[-1, 0], ideal_array[-1, 1], ideal_array[-1, 2], 
                      c='r', s=100, marker='s', label='终点')
        
        if actual_array is not None:
            ax1.plot(actual_array[:, 0], actual_array[:, 1], actual_array[:, 2], 
                    'r--', linewidth=1.5, label='实际轨迹', alpha=0.5)
        
        ax1.set_xlabel('X (mm)')
        ax1.set_ylabel('Y (mm)')
        ax1.set_zlabel('Z (mm)')
        ax1.set_title('3D轨迹对比')
        ax1.legend()
        ax1.grid(True)
        
        # XY平面投影
        ax2 = fig.add_subplot(2, 2, 2)
        
        if ideal_array is not None:
            ax2.plot(ideal_array[:, 0], ideal_array[:, 1], 
                    'b-', linewidth=2, label='理想轨迹', alpha=0.7)
        
        if actual_array is not None:
            ax2.plot(actual_array[:, 0], actual_array[:, 1], 
                    'r--', linewidth=1.5, label='实际轨迹', alpha=0.5)
        
        ax2.set_xlabel('X (mm)')
        ax2.set_ylabel('Y (mm)')
        ax2.set_title('XY平面投影')
        ax2.legend()
        ax2.grid(True)
        ax2.axis('equal')
        
        # XZ平面投影
        ax3 = fig.add_subplot(2, 2, 3)
        
        if ideal_array is not None:
            ax3.plot(ideal_array[:, 0], ideal_array[:, 2], 
                    'b-', linewidth=2, label='理想轨迹', alpha=0.7)
        
        if actual_array is not None:
            ax3.plot(actual_array[:, 0], actual_array[:, 2], 
                    'r--', linewidth=1.5, label='实际轨迹', alpha=0.5)
        
        ax3.set_xlabel('X (mm)')
        ax3.set_ylabel('Z (mm)')
        ax3.set_title('XZ平面投影')
        ax3.legend()
        ax3.grid(True)
        ax3.axis('equal')
        
        # YZ平面投影
        ax4 = fig.add_subplot(2, 2, 4)
        
        if ideal_array is not None:
            ax4.plot(ideal_array[:, 1], ideal_array[:, 2], 
                    'b-', linewidth=2, label='理想轨迹', alpha=0.7)
        
        if actual_array is not None:
            ax4.plot(actual_array[:, 1], actual_array[:, 2], 
                    'r--', linewidth=1.5, label='实际轨迹', alpha=0.5)
        
        ax4.set_xlabel('Y (mm)')
        ax4.set_ylabel('Z (mm)')
        ax4.set_title('YZ平面投影')
        ax4.legend()
        ax4.grid(True)
        ax4.axis('equal')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # 保存图表到指定目录
        filename = "轨迹对比图.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"轨迹对比图已保存到: {filepath}")
        
        plt.show()
    
    def calculate_trajectory_error(self):
        """
        计算轨迹误差
        
        返回:
            dict: 误差统计信息
        """
        if not self.ideal_trajectory or not self.actual_trajectory:
            print("缺少轨迹数据")
            return None
        
        if not self.ideal_times or not self.actual_times:
            print("缺少时间戳数据")
            return None
        
        # 转换为numpy数组
        ideal_array = np.array(self.ideal_trajectory)
        actual_array = np.array(self.actual_trajectory)
        
        # 提取XY坐标
        ideal_xy = ideal_array[:, :2]
        actual_xy = actual_array[:, :2]
        
        # 基于模板.py中的误差分析方法
        dists = np.array([min(s.distance(p) for s in self._create_segments(ideal_xy))
                          for p in actual_xy])
        
        if not dists.size:
            print("无法计算误差")
            return None
        
        error_stats = {
            'rmse': float(np.sqrt(np.mean(dists**2))),
            'mean': float(np.mean(dists)),
            'max': float(np.max(dists)),
            'std': float(np.std(dists)),
            'distances': dists
        }
        
        print("\n轨迹误差分析:")
        print(f"均方根误差: {error_stats['rmse']:.3f} mm")
        print(f"平均误差: {error_stats['mean']:.3f} mm")
        print(f"最大误差: {error_stats['max']:.3f} mm")
        print(f"标准差: {error_stats['std']:.3f} mm")
        print(f"采样点数: {len(dists)}")
        
        return error_stats
    
    def _create_segments(self, path_xy):
        """根据路径点创建线段和圆弧段"""
        segments = []
        for i in range(len(path_xy) - 1):
            segments.append(LineSegment(path_xy[i], path_xy[i+1]))
        return segments
    
    def execute_trajectory(self, trajectory, z_height=None):
        """
        执行轨迹
        
        参数:
            trajectory: 轨迹对象
            z_height: Z轴高度
        
        返回:
            np.ndarray: 实际轨迹点
        """
        if not trajectory.segments:
            print("错误：轨迹为空")
            return None
        
        print(f"\n{'='*60}\n正在执行: {trajectory}\n{'='*60}")
        
        # 使用安全高度
        if z_height is None:
            z_height = 100.0  # 默认使用100mm安全高度
        print(f"工作高度 Z: {z_height:.2f} 毫米")
        
        # 生成路径点（减小步长以提高精度）
        path_2d = trajectory.generate_path_points(step_mm=1.5)
        path_3d = np.column_stack([path_2d, np.full(len(path_2d), z_height)])
        
        # 边界检查
        print("\n🔍 执行安全边界检查...")
        for i, pt in enumerate(path_3d):
            if not self.is_in_range(pt[:3]):
                print(f"❌ 路径点 {i} 超出安全范围: {pt}")
                print("已终止执行")
                return None
        
        print(f"✅ 所有路径点都在安全范围内")
        print(f"路径点数: {len(path_3d)}，总长度: {trajectory.get_total_length():.1f} 毫米")
        print(f"预计运动时间: {trajectory.get_total_length()/self.max_velocity:.2f} 秒")
        print(f"移动到起点: {path_3d[0]}")
        
        # 移动到起点
        self.moveL(path_3d[0].tolist())
        time.sleep(1.5)  # 增加等待时间，确保机械臂完全停止
        
        # 开始记录
        self.start_recording()
        time.sleep(0.5)  # 增加等待时间，确保记录线程稳定运行
        
        # 执行路径（减小线段长度以提高精度）
        if len(path_3d) > 1:
            # 降低整体速度以提高精度
            self.moveL_continuous(path_3d[1:].tolist(), velocity=50, max_segment_length=0.5)
        
        # 停止记录
        actual = self.stop_recording()
        print("✓ 轨迹执行完成")
        return np.array(actual) if actual else None
    
    def disconnect(self):
        """断开连接"""
        self.rtde_c.stopScript()
        self.rtde_c.disconnect()
        self.rtde_r.disconnect()
        print("机械臂连接已断开")


# ==================== 主程序 ====================
def main():
    print("=" * 60)
    print("UR3 轨迹测试")
    print(f"速度: {RobotController.DEFAULT_SPEED} mm/s, 加速度: {RobotController.DEFAULT_ACCEL} mm/s²")
    print("=" * 60)

    # 先创建可视化对象
    visualizer = TrajectoryVisualizer()
    
    # 尝试创建机器人控制器
    try:
        robot = RobotController()
        print("✅ 机器人控制器初始化成功")
    except Exception as e:
        print(f"⚠️  机器人控制器初始化失败: {e}")
        print("⚠️  将仅生成轨迹预览，跳过实际运动")
        robot = None

    # 测试：圆内接正方形
    print("\n" + "=" * 60)
    print("测试：圆内接正方形")
    print("=" * 60)
    
    # 创建轨迹对象
    circle_square_trajectory = Trajectory("圆内接正方形")
    
    # 设计圆内接正方形参数
    center_x = 120  # 圆心X坐标
    center_y = 90   # 圆心Y坐标
    radius = 40     # 圆半径
    
    # 计算正方形的四个顶点
    # 正方形的对角线等于圆的直径
    diagonal = 2 * radius
    side_length = diagonal / math.sqrt(2)
    
    # 计算四个顶点坐标
    # 旋转45度得到正方形顶点
    angle_offset = math.pi / 4  # 45度
    square_points = []
    for i in range(4):
        angle = i * math.pi / 2 + angle_offset
        x = center_x + radius * math.cos(angle)
        y = center_y + radius * math.sin(angle)
        square_points.append([x, y])
    
    # 添加圆形轮廓
    circle_center = [center_x, center_y]
    circle_radius = radius
    circle_start_angle = 0
    circle_end_angle = 2 * math.pi
    circle_square_trajectory.add_arc(circle_center, circle_radius, circle_start_angle, circle_end_angle, ccw=True)
    
    # 添加正方形轮廓
    for i in range(4):
        start_point = square_points[i]
        end_point = square_points[(i+1) % 4]
        circle_square_trajectory.add_line(start_point, end_point)
    
    # 预览轨迹
    visualizer.preview_trajectory(circle_square_trajectory, title="圆内接正方形预览", save_dir="测试图样")
    
    # 执行轨迹
    actual_pts = None
    if robot:
        actual_pts = robot.execute_trajectory(circle_square_trajectory, z_height=50)
    else:
        print("⚠️  跳过实际运动，仅生成轨迹预览")
    
    # 分析误差并返回
    if actual_pts is not None and len(actual_pts) > 0:
        stats = circle_square_trajectory.calculate_errors(actual_pts[:, :2])
        ErrorAnalyzer.print_error_summary(stats, circle_square_trajectory.name)
        
        # 生成理想轨迹的3D坐标
        ideal_2d = circle_square_trajectory.generate_path_points(step_mm=1.0)
        ideal_3d = np.column_stack([ideal_2d, np.full(len(ideal_2d), 50)])
        
        # 显示精度分析图表
        visualizer.plot_trajectory_comparison(
            circle_square_trajectory,
            actual_pts[:, :2],
            title="圆内接正方形精度分析",
            save_dir="测试图样"
        )
        
        # 生成3D轨迹对比图
        fig_3d = visualizer.plot_3d_trajectory(ideal_3d, actual_pts, title="圆内接正方形3D轨迹对比")
        
        # 保存3D轨迹图
        import os
        if not os.path.exists("测试图样"):
            os.makedirs("测试图样")
        fig_3d.savefig("测试图样/圆内接正方形_3D轨迹对比.png", dpi=150, bbox_inches='tight')
        print("3D轨迹图已保存到: 测试图样/圆内接正方形_3D轨迹对比.png")
        plt.close(fig_3d)
    else:
        # 仅生成轨迹预览
        print("📊 生成轨迹预览图")
        
        # 可视化轨迹对比
        print("\n" + "=" * 60)
        print("生成轨迹对比图")
        print("=" * 60)
    
    # 断开连接
    if robot:
        robot.disconnect()
    
    # 返回误差值
    if 'stats' in locals():
        return stats
    else:
        print("  警告：未采集到数据，跳过误差分析")
        return None


if __name__ == "__main__":
    main()