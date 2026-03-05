import torch
import torch.nn.functional as F
import numpy as np

import numpy as np
import scipy.ndimage as ndimage
import scipy.fft
from itertools import permutations

class PhenixMapSymmetryLike:
    def __init__(self, map_data, voxel_size=1.0):
        """
        map_data: 3D numpy array (density map)
        voxel_size: float (Angstrom/pixel)
        """
        self.map_data = map_data
        self.voxel_size = voxel_size
        self.shape = map_data.shape
        self.center = np.array(self.shape) / 2.0
        
        # 预处理：标准化并计算梯度/方差图用于NCS搜索
        self.map_std = (map_data - np.mean(map_data)) / np.std(map_data)
        
        # 1. 建立对称性数据库 (Database of 45 common symmetry elements)
        self.symmetry_db = self._build_symmetry_database()

    def _build_symmetry_database(self):
        """
        构建常用点群的旋转矩阵库。
        包括 Cn, Dn, T, O, I (这里简化展示 Cn 和 Dn)
        """
        db = {}
        # 生成 Cn (绕 Z 轴)
        for n in range(2, 13): # C2 - C12
            angle = 360.0 / n
            ops = [self._rotation_matrix('z', angle * i) for i in range(1, n)]
            db[f'C{n}'] = {'ops': ops, 'n_elements': n, 'axis': 'z'}

        # 生成 Dn (主轴绕 Z, 翻转轴绕 X)
        # Dn 包含: 1个Cn轴, n个垂直的C2轴
        for n in range(2, 9): # D2 - D8
            cn_ops = [self._rotation_matrix('z', (360.0/n) * i) for i in range(1, n)]
            c2_ops = []
            for i in range(n):
                # 垂直轴每隔 180/n 度分布
                phi = (180.0 / n) * i 
                # 这是一个绕 X-Y 平面内特定角度的轴旋转 180 度的操作
                # 简化：Phenix 假设主轴在 XYZ，所以我们只检测标准的 D 对称取向
                pass 
            
            # 这里简化实现标准取向的 D2 (3个正交C2)
            if n == 2:
                ops = [
                    self._rotation_matrix('z', 180),
                    self._rotation_matrix('x', 180),
                    self._rotation_matrix('y', 180)
                ]
                db['D2'] = {'ops': ops, 'n_elements': 4, 'axis': 'xyz'}
        
        return db

    def _rotation_matrix(self, axis, angle_deg):
        rad = np.radians(angle_deg)
        c, s = np.cos(rad), np.sin(rad)
        if axis == 'z': return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        if axis == 'y': return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        if axis == 'x': return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        return np.eye(3)

    def _get_random_points(self, n_points=1000, threshold_percentile=90):
        """
        原理: "Map-symmetry uses the density at a set of randomly-chosen points"
        只选取高密度区域的点。
        """
        threshold = np.percentile(self.map_std, threshold_percentile)
        # 获取所有大于阈值的点坐标
        z, y, x = np.where(self.map_std > threshold)
        indices = np.vstack((z, y, x)).T
        
        # 随机采样 N 个点
        if len(indices) > n_points:
            chosen_idx = np.random.choice(len(indices), n_points, replace=False)
            return indices[chosen_idx]
        return indices

    def _interpolate_values(self, coords):
        """三线性插值获取非整数坐标处的密度值"""
        return ndimage.map_coordinates(self.map_std, coords.T, order=1, mode='constant', cval=0.0)

    def calculate_symmetry_correlation(self, points, sym_ops):
        """
        原理: "For each possible symmetry, the correlation of values at symmetry-related points is calculated."
        """
        all_orig_values = []
        all_sym_values = []

        # 获取原始点的值
        orig_values = self._interpolate_values(points)

        cc_sum = 0
        valid_ops = 0

        for op in sym_ops:
            # 1. 坐标中心化
            centered_points = points - self.center
            
            # 2. 应用旋转: x' = R * x
            # points shape: (N, 3), op: (3, 3) -> result (N, 3)
            # 注意矩阵乘法顺序，坐标通常视为列向量，但在 numpy 数组中是行
            rotated_centered = centered_points @ op.T 
            
            # 3. 还原坐标
            rotated_points = rotated_centered + self.center
            
            # 4. 插值获取旋转位置的密度值
            sym_values = self._interpolate_values(rotated_points)
            
            # 5. 计算相关性 (Pearson CC)
            # Phenix 实际上是计算所有对的 CC
            if np.std(sym_values) > 1e-6:
                cc = np.corrcoef(orig_values, sym_values)[0, 1]
                cc_sum += cc
                valid_ops += 1
        
        if valid_ops == 0: return 0
        return cc_sum / valid_ops

    def run_standard_search(self):
        """
        原理: "By default... assumes principal axes are along x, y, or z"
        遍历数据库，计算分数。
        """
        print("--- Running Standard Symmetry Search (Phenix-style) ---")
        best_sym = "C1"
        best_score = 1.0

        CC_THRESHOLD = 0.4
        points = self._get_random_points(n_points=15000) # 采样 5000 个点
        
        results = []
        
        # 遍历所有预定义的对称性
        for name, data in self.symmetry_db.items():
            ops = data['ops']
            n_elements = data['n_elements']
            
            # 尝试不同的主轴排列 (Permutations of axes)
            # Phenix 假设主轴是 X, Y, Z。但如果物体躺在 X 轴上而我们要检测 C4(Z)?
            # 这里我们通过旋转 "采样点" 来模拟轴的变换，或者简单地旋转算子
            # 为简化，我们只测试当前定义的轴方向 (通常是 Z)
            
            cc = self.calculate_symmetry_correlation(points, ops)

            if cc > CC_THRESHOLD:
                # 原理: "Score ... is square root of number of elements ... multiplied by map correlation"
                score = np.sqrt(n_elements) * cc
                if score > best_score:
                    best_score = score
                    best_sym = name
            else:
                score = 0
            
            results.append((name, cc, score))
            print(f"Testing {name}: CC={cc:.4f}, Score={score:.4f}")
        #
        # # 排序并返回最佳结果
        # results.sort(key=lambda x: x[2], reverse=True)
        # best = results[0]
        # print(f"\nBest Guess: {best[0]} (CC={best[1]:.4f}, Score={best[2]:.4f})")
        # return best
        return best_sym

    def find_ncs_directly(self):
        """
        原理: "keyword 'find_ncs_directly=True'... search using spheres of density in the regions where the map varies the most as templates."
        """
        print("\n--- Running Direct NCS Search ---")
        
        # 1. 计算局部方差图 (Variance Map) 寻找变化剧烈的区域
        # 简单实现：计算局部标准差过滤器
        variance_map = ndimage.generic_filter(self.map_std, np.std, size=5)
        
        # 2. 找到方差最大的点作为 Template 中心
        max_idx = np.unravel_index(np.argmax(variance_map), variance_map.shape)
        print(f"High variance region found at: {max_idx}")
        
        # 3. 提取 Template (Sphere of density)
        # 这里提取一个简单的 10x10x10 cube 代替球体
        r = 5
        z, y, x = max_idx
        template = self.map_std[z-r:z+r, y-r:y+r, x-r:x+r]
        
        # 4. 在全图搜索匹配 (Cross-correlation search)
        # 实际 Phenix 会做旋转搜索，这在纯 Python 中很慢。
        # 这里只演示平移搜索 (Translation NCS)
        cc_map = ndimage.correlate(self.map_std, template)
        
        # 5. 寻找峰值
        # 排除自相关峰 (中心点)
        cc_map[z-r:z+r, y-r:y+r, x-r:x+r] = 0
        peak_idx = np.unravel_index(np.argmax(cc_map), cc_map.shape)
        peak_val = cc_map[peak_idx]
        
        print(f"Found similar density at {peak_idx} with score {peak_val:.2f}")
        return peak_idx

    def find_helical_symmetry(self):
        """
        原理: "Fourier transform... along the c* axis to find periodicity along z"
        """
        print("\n--- Running Helical Symmetry Search ---")
        
        # 1. 投影密度到 Z 轴 (Project density to Z-axis)
        # 也可以取中心线，但投影更能反映整体周期性
        z_profile = np.sum(self.map_std, axis=(1, 2))
        
        # 2. 傅里叶变换 (FFT)
        fft_vals = np.abs(scipy.fft.fft(z_profile))
        freqs = scipy.fft.fftfreq(len(z_profile), d=self.voxel_size)
        
        # 3. 寻找峰值 (Likely translations)
        # 忽略直流分量 (freq=0)
        valid_idx = np.where(freqs > 0)
        power = fft_vals[valid_idx]
        target_freqs = freqs[valid_idx]
        
        peak_idx = np.argmax(power)
        dominant_freq = target_freqs[peak_idx]
        helical_rise = 1.0 / dominant_freq
        
        print(f"Dominant frequency along Z: {dominant_freq:.4f}")
        print(f"Estimated Helical Rise: {helical_rise:.2f} Angstroms")
        
        # 4. 接下来的步骤是测试旋转 (Twist)
        # Phenix 会固定 Rise，然后网格搜索 Twist 角度，计算相关性
        return helical_rise

# --- 使用示例 ---
# if __name__ == "__main__":
#     # 1. 生成一个模拟数据 (比如一个 C4 对称的球体)
#     D = 64
#     vol = np.zeros((D, D, D))
#     # 在四个对称位置放置高斯球
#     centers = [(16, 32, 32), (48, 32, 32), (32, 16, 32), (32, 48, 32)] # 简单模拟
#     grid_z, grid_y, grid_x = np.ogrid[:D, :D, :D]
#     for c in centers:
#         dist = (grid_z-c[0])**2 + (grid_y-c[1])**2 + (grid_x-c[2])**2
#         vol += np.exp(-dist / 20.0)
#     
#     # 2. 初始化分析器
#     finder = PhenixMapSymmetryLike(vol, voxel_size=1.0)
#     
#     # 3. 运行标准对称性搜索
#     finder.run_standard_search()
#     
#     # 4. 运行 NCS 搜索
#     finder.find_ncs_directly()
#     
#     # 5. 运行螺旋对称搜索
#     finder.find_helical_symmetry()


import mrcfile
with mrcfile.open('/home/shaodi/Downloads/emd_65894.map') as mrc:
    data = np.asarray(mrc.data)
    ps = mrc.voxel_size.z

# data = torch.from_numpy(data)
finder = PhenixMapSymmetryLike(data, voxel_size=ps)
sym = finder.run_standard_search()
print(sym)
# finder.find_ncs_directly()
finder.find_helical_symmetry()
