"""ByteTrack 专用的预测感知 XYWH Kalman 滤波器。"""

import numpy as np

from boxmot.motion.kalman_filters.aabb.xywh_kf import KalmanFilterXYWH


class PAKalmanFilterXYWH(KalmanFilterXYWH):
    """按上一匹配 IoU 和当前检测分数调整过程及测量噪声。"""

    @staticmethod
    def process_factor(previous_iou):
        """无匹配历史时保留原始过程噪声。"""
        if previous_iou is None:
            return 1.0
        # 系数为零会导致协方差退化，保留极小噪声以维持数值稳定。
        return max(1e-6, 1.0 - np.clip(previous_iou, 0.0, 1.0) ** 25)

    def predict(self, mean, covariance, previous_iou=None):
        """对单条轨迹的过程噪声协方差进行缩放。"""
        std_pos, std_vel = self._get_process_noise_std(mean)
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = mean @ self._motion_mat.T
        covariance = self._motion_mat @ covariance @ self._motion_mat.T
        return mean, covariance + self.process_factor(previous_iou) * motion_cov

    def multi_predict(self, mean, covariance, previous_ious=None):
        """批量预测时为每条轨迹使用独立的过程噪声系数。"""
        if previous_ious is None:
            previous_ious = [None] * len(mean)
        std_pos, std_vel = self._get_multi_process_noise_std(mean)
        variances = np.square(np.r_[std_pos, std_vel]).T
        factors = np.asarray([self.process_factor(value) for value in previous_ious])
        motion_cov = np.asarray([np.diag(row) for row in variances]) * factors[:, None, None]
        predicted_mean = mean @ self._motion_mat.T
        predicted_cov = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return predicted_mean, predicted_cov

    def project(self, mean, covariance, confidence=0.0):
        """复用基类标准差缩放，使 R 的最终系数恰为目标值。"""
        # 基类会平方标准差；先取平方根避免将目标协方差系数再次平方。
        factor = max(1e-6, 1.0 - np.clip(confidence, 0.0, 1.0) ** 0.1)
        return super().project(mean, covariance, 1.0 - np.sqrt(factor))
