"""
SiT velocity 기반 DiffPath 통계량 계산
"""

import numpy as np
import torch
from typing import List, Dict, Any


class SiTDiffPathStatistics:
    """SiT velocity 기반 DiffPath 통계량 계산"""

    @staticmethod
    def compute_velocity_statistics(velocities: List[torch.Tensor]) -> Dict[str, np.ndarray]:
        """
        기본 12가지 velocity 기반 DiffPath 통계량 계산

        Args:
            velocities: List[Tensor] - 시간 순서대로 정렬된 velocity 예측값들

        Returns:
            Dict[str, np.ndarray]: 12가지 통계량 딕셔너리
        """
        if len(velocities) == 0:
            raise ValueError("Empty velocities list")

        # velocities를 numpy array로 변환: (T, B, C, H, W)
        v_array = np.array([v.cpu().numpy() for v in velocities])
        v_array = v_array.transpose(1, 0, 2, 3, 4)  # (B, T, C, H, W)

        # === Velocity 관련 통계량 (6가지) ===
        v_sum = np.sum(v_array, axis=(1, 2, 3, 4))                      # v의 합
        v_sum_abs = np.sum(np.abs(v_array), axis=(1, 2, 3, 4))          # |v|의 합
        v_sum_sq = np.sum(v_array**2, axis=(1, 2, 3, 4))                # v²의 합
        v_sum_sq_sqrt = np.sqrt(np.sum(v_array**2, axis=(1, 2, 3, 4)))  # √(v²의 합)
        v_sum_cb = np.sum(v_array**3, axis=(1, 2, 3, 4))                # v³의 합
        v_sum_cb_cbrt = np.cbrt(np.sum(v_array**3, axis=(1, 2, 3, 4)))  # ∛(v³의 합)

        # === Velocity 변화율 관련 통계량 (6가지) ===
        if v_array.shape[1] > 1:  # 시간 차원이 1보다 클 때만 차분 계산
            v_diff = np.diff(v_array, axis=1)  # dv/dt
            dvs_dt = np.sum(v_diff, axis=(1, 2, 3, 4))                        # dv/dt의 합
            dvs_dt_abs = np.sum(np.abs(v_diff), axis=(1, 2, 3, 4))            # |dv/dt|의 합
            dvs_dt_sq = np.sum(v_diff**2, axis=(1, 2, 3, 4))                  # (dv/dt)²의 합
            dvs_dt_sq_sqrt = np.sqrt(np.sum(v_diff**2, axis=(1, 2, 3, 4)))    # √((dv/dt)²의 합)
            dvs_dt_cb = np.sum(v_diff**3, axis=(1, 2, 3, 4))                  # (dv/dt)³의 합
            dvs_dt_cb_cbrt = np.cbrt(np.sum(v_diff**3, axis=(1, 2, 3, 4)))    # ∛((dv/dt)³의 합)
        else:
            # 단일 시간 포인트인 경우 0으로 설정
            batch_size = v_array.shape[0]
            dvs_dt = np.zeros(batch_size)
            dvs_dt_abs = np.zeros(batch_size)
            dvs_dt_sq = np.zeros(batch_size)
            dvs_dt_sq_sqrt = np.zeros(batch_size)
            dvs_dt_cb = np.zeros(batch_size)
            dvs_dt_cb_cbrt = np.zeros(batch_size)

        return {
            'v_sum': v_sum,
            'v_sum_abs': v_sum_abs,
            'v_sum_sq': v_sum_sq,
            'v_sum_sq_sqrt': v_sum_sq_sqrt,
            'v_sum_cb': v_sum_cb,
            'v_sum_cb_cbrt': v_sum_cb_cbrt,
            'dvs_dt': dvs_dt,
            'dvs_dt_abs': dvs_dt_abs,
            'dvs_dt_sq': dvs_dt_sq,
            'dvs_dt_sq_sqrt': dvs_dt_sq_sqrt,
            'dvs_dt_cb': dvs_dt_cb,
            'dvs_dt_cb_cbrt': dvs_dt_cb_cbrt
        }

    @staticmethod
    def get_6d_features(stats_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """
        DiffPath 6D 특성 벡터 생성 (GMM용)

        Args:
            stats_dict: compute_velocity_statistics 결과

        Returns:
            np.ndarray: (N, 6) 형태의 특성 벡터
        """
        return np.column_stack([
            stats_dict['v_sum'],
            stats_dict['v_sum_sq'],
            stats_dict['v_sum_cb'],
            stats_dict['dvs_dt'],
            stats_dict['dvs_dt_sq'],
            stats_dict['dvs_dt_cb']
        ])

    @staticmethod
    def get_1d_feature(stats_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """
        DiffPath 1D 핵심 특성 (KDE용)

        Args:
            stats_dict: compute_velocity_statistics 결과

        Returns:
            np.ndarray: (N, 1) 형태의 핵심 특성
        """
        return stats_dict['dvs_dt_sq_sqrt'].reshape(-1, 1)


class SiTEnhancedStatistics:
    """SiT만의 고유한 확장 통계량들"""

    @staticmethod
    def compute_interpolant_statistics(
        velocities: List[torch.Tensor],
        t_sequence: torch.Tensor
    ) -> Dict[str, np.ndarray]:
        """
        Linear interpolant 특성을 활용한 추가 통계량

        Args:
            velocities: List[Tensor] - velocity 시퀀스
            t_sequence: Tensor - 시간 포인트들

        Returns:
            Dict[str, np.ndarray]: 확장 통계량 딕셔너리
        """
        if len(velocities) == 0:
            raise ValueError("Empty velocities list")

        batch_size = velocities[0].shape[0]

        # 1. Velocity Magnitude Trajectory
        v_magnitudes = [torch.norm(v.flatten(start_dim=1), dim=1) for v in velocities]  # (B,) each
        v_mag_array = torch.stack(v_magnitudes, dim=1).cpu().numpy()       # (B, T)

        # 2. Time-weighted velocity statistics
        t_weights = np.array(t_sequence.cpu())  # Linear interpolant의 시간 가중치
        weighted_v_sum = np.sum(v_mag_array * t_weights[None, :], axis=1)

        # 3. Velocity direction consistency (연속성 측정)
        if len(velocities) > 1:
            direction_changes = []
            for i in range(len(velocities) - 1):
                v1_norm = torch.nn.functional.normalize(velocities[i].flatten(1), dim=1, eps=1e-8)
                v2_norm = torch.nn.functional.normalize(velocities[i+1].flatten(1), dim=1, eps=1e-8)
                cosine_sim = torch.sum(v1_norm * v2_norm, dim=1)
                direction_changes.append(cosine_sim.cpu().numpy())

            direction_consistency = np.mean(np.array(direction_changes), axis=0)
        else:
            direction_consistency = np.ones(batch_size)  # 단일 시점이면 일관성 최대

        # 4. Velocity path curvature (곡률)
        if len(velocities) >= 3:
            curvatures = []
            for i in range(1, len(velocities) - 1):
                v_prev = velocities[i-1].flatten(1)
                v_curr = velocities[i].flatten(1)
                v_next = velocities[i+1].flatten(1)

                # 2차 차분으로 곡률 근사
                curvature = torch.norm(v_next - 2*v_curr + v_prev, dim=1)
                curvatures.append(curvature.cpu().numpy())

            avg_curvature = np.mean(np.array(curvatures), axis=0)
        else:
            avg_curvature = np.zeros(batch_size)

        # 5. Velocity magnitude range
        v_magnitude_range = v_mag_array.max(axis=1) - v_mag_array.min(axis=1)

        # 6. Velocity energy (시간 적분)
        if len(t_sequence) > 1:
            dt = t_sequence[1:] - t_sequence[:-1]  # 시간 간격
            dt_np = dt.cpu().numpy()
            v_energy = np.sum(v_mag_array[:, :-1] * dt_np[None, :], axis=1)
        else:
            v_energy = v_mag_array.squeeze(1)

        # 7. Velocity acceleration (2차 차분)
        if len(velocities) >= 3:
            accelerations = []
            for i in range(len(velocities) - 2):
                v1_mag = torch.norm(velocities[i].flatten(start_dim=1), dim=1)
                v2_mag = torch.norm(velocities[i+1].flatten(start_dim=1), dim=1)
                v3_mag = torch.norm(velocities[i+2].flatten(start_dim=1), dim=1)

                # 2차 차분: a ≈ (v3 - 2*v2 + v1) / dt²
                acceleration = torch.abs(v3_mag - 2*v2_mag + v1_mag)
                accelerations.append(acceleration.cpu().numpy())

            avg_acceleration = np.mean(np.array(accelerations), axis=0)
        else:
            avg_acceleration = np.zeros(batch_size)

        return {
            'weighted_v_sum': weighted_v_sum,
            'direction_consistency': direction_consistency,
            'avg_curvature': avg_curvature,
            'v_magnitude_range': v_magnitude_range,
            'v_energy': v_energy,
            'avg_acceleration': avg_acceleration
        }

    @staticmethod
    def get_enhanced_features(
        basic_stats: Dict[str, np.ndarray],
        enhanced_stats: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        기본 + 확장 통계량을 결합한 특성 벡터 생성

        Args:
            basic_stats: 기본 12가지 통계량
            enhanced_stats: 확장 통계량들

        Returns:
            np.ndarray: (N, 12+6) 형태의 확장 특성 벡터
        """
        # 기본 6D 특성
        basic_features = SiTDiffPathStatistics.get_6d_features(basic_stats)

        # 확장 특성들
        enhanced_features = np.column_stack([
            enhanced_stats['weighted_v_sum'].reshape(-1, 1),
            enhanced_stats['direction_consistency'].reshape(-1, 1),
            enhanced_stats['avg_curvature'].reshape(-1, 1),
            enhanced_stats['v_magnitude_range'].reshape(-1, 1),
            enhanced_stats['v_energy'].reshape(-1, 1),
            enhanced_stats['avg_acceleration'].reshape(-1, 1)
        ])

        return np.column_stack([basic_features, enhanced_features])


class StatisticsAnalyzer:
    """통계량 분석 및 시각화 유틸리티"""

    @staticmethod
    def analyze_statistics(stats_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        통계량들의 기본 분석 수행

        Args:
            stats_dict: 통계량 딕셔너리

        Returns:
            Dict: 분석 결과
        """
        analysis = {}

        for name, values in stats_dict.items():
            analysis[name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'median': float(np.median(values)),
                'q25': float(np.percentile(values, 25)),
                'q75': float(np.percentile(values, 75))
            }

        return analysis

    @staticmethod
    def compute_correlation_matrix(features: np.ndarray, feature_names: List[str]) -> np.ndarray:
        """
        특성 간 상관관계 행렬 계산

        Args:
            features: (N, D) 특성 행렬
            feature_names: 특성 이름들

        Returns:
            np.ndarray: 상관관계 행렬
        """
        return np.corrcoef(features.T)