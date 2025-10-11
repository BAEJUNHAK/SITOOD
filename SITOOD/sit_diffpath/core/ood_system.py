"""
SiT-DiffPath 통합 OOD 탐지 시스템
"""

import os
import numpy as np
import torch
from typing import Dict, List, Optional, Union, Any
from sklearn.neighbors import KernelDensity
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pickle
import json
from tqdm import tqdm

from .reverse_sampler import SiTReverseSampler
from .statistics import SiTDiffPathStatistics, SiTEnhancedStatistics


class SiTDiffPathOOD:
    """SiT 기반 DiffPath OOD 탐지 시스템"""

    def __init__(
        self,
        sit_adapter,
        n_steps: int = 50,
        use_enhanced: bool = True,
        integration_method: str = "euler",
        device: str = "auto"
    ):
        """
        Args:
            sit_adapter: SiTAdapter 인스턴스
            n_steps: 샘플링 스텝 수
            use_enhanced: 확장 통계량 사용 여부
            integration_method: 적분 방법 ("euler", "heun")
            device: 디바이스
        """
        self.sit_adapter = sit_adapter
        self.n_steps = n_steps
        self.use_enhanced = use_enhanced
        self.integration_method = integration_method

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # 역방향 샘플러 초기화
        self.reverse_sampler = SiTReverseSampler(
            sit_adapter=sit_adapter,
            n_steps=n_steps,
            device=device
        )

        # 통계 모델들
        self.kde_1d = None          # 1D 핵심 통계량용
        self.gmm_6d = None          # 기본 6D 통계량용
        self.gmm_enhanced = None    # 확장 통계량용

        # 학습 데이터 통계 (정규화용)
        self.train_stats_mean = None
        self.train_stats_std = None

        # 메타 정보
        self.is_fitted = False
        self.fit_info = {}

    def extract_statistics(
        self,
        images: torch.Tensor,
        space: str = "latent",
        vae = None,
        batch_size: Optional[int] = None,
        show_progress: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        이미지에서 SiT-DiffPath 통계량 추출

        Args:
            images: 입력 이미지 (N, C, H, W)
            space: "pixel" 또는 "latent"
            vae: VAE 모델 (space="latent"일 때 필요)
            batch_size: 배치 크기 (None이면 전체를 한 번에 처리)
            show_progress: 진행률 표시

        Returns:
            Dict[str, np.ndarray]: 통계량 딕셔너리
        """
        if images.dim() != 4:
            raise ValueError(f"Expected 4D tensor (N,C,H,W), got {images.dim()}D")

        # 배치 단위 처리
        if batch_size is None:
            batch_size = len(images)

        all_basic_stats = {k: [] for k in [
            'v_sum', 'v_sum_abs', 'v_sum_sq', 'v_sum_sq_sqrt', 'v_sum_cb', 'v_sum_cb_cbrt',
            'dvs_dt', 'dvs_dt_abs', 'dvs_dt_sq', 'dvs_dt_sq_sqrt', 'dvs_dt_cb', 'dvs_dt_cb_cbrt'
        ]}

        if self.use_enhanced:
            all_enhanced_stats = {k: [] for k in [
                'weighted_v_sum', 'direction_consistency', 'avg_curvature',
                'v_magnitude_range', 'v_energy', 'avg_acceleration'
            ]}

        n_batches = (len(images) + batch_size - 1) // batch_size
        iterator = tqdm(range(n_batches), desc="Extracting statistics") if show_progress else range(n_batches)

        for batch_idx in iterator:
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(images))
            batch_images = images[start_idx:end_idx]

            # 입력 전처리 (same as SiT training)
            if space == "latent" and vae is not None:
                # VAE 인코딩 전에 디바이스 이동
                batch_images = batch_images.to(self.device)
                with torch.no_grad():
                    # SiT와 완전히 동일한 방식: vae.encode(x).latent_dist.sample().mul_(0.18215)
                    base = vae.encode(batch_images).latent_dist.sample().mul_(0.18215)
            elif space == "pixel":
                base = batch_images
            else:
                raise ValueError("space='latent'일 때는 vae가 필요합니다.")

            base = base.to(self.device)

            # Velocity 경로 추출
            velocities = self.reverse_sampler.reverse_sample_with_velocity_path(
                base,
                return_velocities=True,
                method=self.integration_method,
                show_progress=False
            )

            # 기본 12가지 통계량 계산
            basic_stats = SiTDiffPathStatistics.compute_velocity_statistics(velocities)

            for key, values in basic_stats.items():
                all_basic_stats[key].append(values)

            # 확장 통계량 계산 (선택적)
            if self.use_enhanced:
                t_sequence = torch.linspace(0.001, 0.999, len(velocities), device=self.device)
                enhanced_stats = SiTEnhancedStatistics.compute_interpolant_statistics(velocities, t_sequence)

                for key, values in enhanced_stats.items():
                    all_enhanced_stats[key].append(values)

        # 배치별 결과 결합
        final_stats = {}
        for key, value_list in all_basic_stats.items():
            final_stats[key] = np.concatenate(value_list, axis=0)

        if self.use_enhanced:
            for key, value_list in all_enhanced_stats.items():
                final_stats[key] = np.concatenate(value_list, axis=0)

        return final_stats

    def fit(
        self,
        id_train_images: torch.Tensor,
        space: str = "latent",
        vae = None,
        batch_size: int = 16,
        kde_bandwidth: float = 5.0,
        gmm_param_grid: Optional[Dict] = None,
        cv_folds: int = 5,
        n_jobs: int = -1,
        show_progress: bool = True
    ):
        """
        ID 데이터로 통계 모델 학습

        Args:
            id_train_images: ID 훈련 이미지
            space: "pixel" 또는 "latent"
            vae: VAE 모델
            batch_size: 배치 크기
            kde_bandwidth: KDE 대역폭
            gmm_param_grid: GMM 하이퍼파라미터 그리드
            cv_folds: Cross-validation fold 수
            n_jobs: 병렬 작업 수
            show_progress: 진행률 표시
        """
        print("[INFO] SiT-DiffPath 통계량 추출 중...")

        # 통계량 추출
        train_stats = self.extract_statistics(
            id_train_images,
            space=space,
            vae=vae,
            batch_size=batch_size,
            show_progress=show_progress
        )

        print(f"[INFO] 추출된 통계량 형태: {len(train_stats)} 종류, {len(train_stats['v_sum'])} 샘플")

        # 1D 모델: 핵심 통계량 (dvs_dt_sq_sqrt)
        print("[INFO] 1D KDE 모델 학습 중...")
        core_stat = SiTDiffPathStatistics.get_1d_feature(train_stats)
        self.kde_1d = KernelDensity(kernel="gaussian", bandwidth=kde_bandwidth).fit(core_stat)

        # 6D 모델: 기본 velocity 통계량
        print("[INFO] 6D GMM 모델 학습 중...")
        basic_features = SiTDiffPathStatistics.get_6d_features(train_stats)

        # GMM 하이퍼파라미터 그리드 설정
        if gmm_param_grid is None:
            gmm_param_grid = {
                'gmm__n_components': [20, 50, 100],
                'gmm__covariance_type': ['diag', 'full'],
                'gmm__max_iter': [200]
            }

        # GMM with GridSearch
        gmm_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("gmm", GaussianMixture(random_state=42))
        ])

        grid_search_6d = GridSearchCV(
            gmm_pipeline,
            gmm_param_grid,
            cv=cv_folds,
            n_jobs=n_jobs,
            verbose=1 if show_progress else 0
        )

        self.gmm_6d = grid_search_6d.fit(basic_features).best_estimator_
        print(f"[INFO] 6D GMM 최적 파라미터: {grid_search_6d.best_params_}")

        # 확장 모델 (선택적)
        if self.use_enhanced:
            print("[INFO] 확장 GMM 모델 학습 중...")
            enhanced_features = SiTEnhancedStatistics.get_enhanced_features(train_stats, train_stats)

            grid_search_enh = GridSearchCV(
                gmm_pipeline,
                gmm_param_grid,
                cv=cv_folds,
                n_jobs=n_jobs,
                verbose=1 if show_progress else 0
            )

            self.gmm_enhanced = grid_search_enh.fit(enhanced_features).best_estimator_
            print(f"[INFO] 확장 GMM 최적 파라미터: {grid_search_enh.best_params_}")

        # 정규화 통계 저장
        self.train_stats_mean = {k: float(np.mean(v)) for k, v in train_stats.items()}
        self.train_stats_std = {k: float(np.std(v)) for k, v in train_stats.items()}

        # 학습 정보 저장
        self.fit_info = {
            'n_samples': len(id_train_images),
            'space': space,
            'n_steps': self.n_steps,
            'use_enhanced': self.use_enhanced,
            'integration_method': self.integration_method,
            'kde_bandwidth': kde_bandwidth,
            'gmm_6d_best_params': grid_search_6d.best_params_,
            'gmm_6d_best_score': float(grid_search_6d.best_score_)
        }

        if self.use_enhanced:
            self.fit_info['gmm_enhanced_best_params'] = grid_search_enh.best_params_
            self.fit_info['gmm_enhanced_best_score'] = float(grid_search_enh.best_score_)

        self.is_fitted = True
        print("[INFO] SiT-DiffPath 모델 학습 완료!")

    def score(
        self,
        test_images: torch.Tensor,
        space: str = "latent",
        vae = None,
        method: str = "enhanced",
        batch_size: int = 16,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        OOD 점수 계산

        Args:
            test_images: 테스트 이미지
            space: "pixel" 또는 "latent"
            vae: VAE 모델
            method: "1d", "6d", "enhanced"
            batch_size: 배치 크기
            show_progress: 진행률 표시

        Returns:
            np.ndarray: OOD 점수 (높을수록 OOD일 가능성 높음)
        """
        if not self.is_fitted:
            raise RuntimeError("모델이 학습되지 않았습니다. fit() 먼저 호출하세요.")

        # 통계량 추출
        test_stats = self.extract_statistics(
            test_images,
            space=space,
            vae=vae,
            batch_size=batch_size,
            show_progress=show_progress
        )

        if method == "1d":
            # 1D KDE 점수
            core_stat = SiTDiffPathStatistics.get_1d_feature(test_stats)
            return -self.kde_1d.score_samples(core_stat)  # 낮은 likelihood = 높은 OOD 점수

        elif method == "6d":
            # 6D GMM 점수
            basic_features = SiTDiffPathStatistics.get_6d_features(test_stats)
            return -self.gmm_6d.score_samples(basic_features)

        elif method == "enhanced" and self.use_enhanced:
            # 확장 통계량 점수
            enhanced_features = SiTEnhancedStatistics.get_enhanced_features(test_stats, test_stats)
            return -self.gmm_enhanced.score_samples(enhanced_features)

        else:
            raise ValueError(f"Unknown method: {method} (use_enhanced={self.use_enhanced})")

    def save_model(self, save_path: str):
        """모델 저장"""
        if not self.is_fitted:
            raise RuntimeError("학습되지 않은 모델은 저장할 수 없습니다.")

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        save_dict = {
            'kde_1d': self.kde_1d,
            'gmm_6d': self.gmm_6d,
            'gmm_enhanced': self.gmm_enhanced,
            'train_stats_mean': self.train_stats_mean,
            'train_stats_std': self.train_stats_std,
            'fit_info': self.fit_info,
            'n_steps': self.n_steps,
            'use_enhanced': self.use_enhanced,
            'integration_method': self.integration_method
        }

        with open(save_path, 'wb') as f:
            pickle.dump(save_dict, f)

        # 메타정보도 JSON으로 저장
        meta_path = save_path.replace('.pkl', '_meta.json')
        with open(meta_path, 'w') as f:
            json.dump(self.fit_info, f, indent=2)

        print(f"[INFO] 모델 저장 완료: {save_path}")

    def load_model(self, load_path: str):
        """모델 로드"""
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"모델 파일이 없습니다: {load_path}")

        with open(load_path, 'rb') as f:
            save_dict = pickle.load(f)

        self.kde_1d = save_dict['kde_1d']
        self.gmm_6d = save_dict['gmm_6d']
        self.gmm_enhanced = save_dict['gmm_enhanced']
        self.train_stats_mean = save_dict['train_stats_mean']
        self.train_stats_std = save_dict['train_stats_std']
        self.fit_info = save_dict['fit_info']
        self.n_steps = save_dict['n_steps']
        self.use_enhanced = save_dict['use_enhanced']
        self.integration_method = save_dict['integration_method']

        self.is_fitted = True
        print(f"[INFO] 모델 로드 완료: {load_path}")

    def get_model_info(self) -> Dict[str, Any]:
        """모델 정보 반환"""
        if not self.is_fitted:
            return {"fitted": False}

        return {
            "fitted": True,
            "fit_info": self.fit_info,
            "available_methods": self._get_available_methods()
        }

    def _get_available_methods(self) -> List[str]:
        """사용 가능한 점수 계산 방법들"""
        methods = []
        if self.kde_1d is not None:
            methods.append("1d")
        if self.gmm_6d is not None:
            methods.append("6d")
        if self.gmm_enhanced is not None:
            methods.append("enhanced")
        return methods