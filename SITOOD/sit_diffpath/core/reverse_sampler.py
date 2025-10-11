"""
SiT 모델용 역방향 샘플링 및 velocity 경로 추출
"""

import torch
import numpy as np
from typing import List, Optional, Tuple
from tqdm import tqdm


class SiTReverseSampler:
    """SiT 모델용 역방향 샘플링 및 velocity 경로 추출"""

    def __init__(self, sit_adapter, n_steps: int = 50, device: str = "auto"):
        """
        Args:
            sit_adapter: SiTAdapter 인스턴스
            n_steps: 샘플링 스텝 수
            device: 디바이스 ("auto", "cuda", "cpu")
        """
        self.sit_adapter = sit_adapter
        self.n_steps = n_steps

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

    def reverse_sample_with_velocity_path(
        self,
        x0: torch.Tensor,
        return_velocities: bool = True,
        method: str = "euler",
        show_progress: bool = False
    ) -> List[torch.Tensor]:
        """
        x0에서 시작해서 노이즈까지의 역방향 경로와 velocity 시퀀스 추출

        Args:
            x0: 시작 이미지 (B, C, H, W)
            return_velocities: velocity 시퀀스 반환 여부
            method: 적분 방법 ("euler", "heun")
            show_progress: 진행률 표시 여부

        Returns:
            List[torch.Tensor]: velocity 시퀀스 또는 최종 노이즈 이미지
        """
        x0 = x0.to(self.device)

        # SiT Linear interpolant: α(t) = t, σ(t) = 1-t
        # t=0: 완전히 깨끗한 이미지, t=1: 완전한 노이즈
        t_sequence = torch.linspace(0.001, 0.999, self.n_steps, device=self.device)

        velocities = []
        x_t = x0.clone()

        iterator = tqdm(enumerate(t_sequence), total=len(t_sequence), desc="SiT Reverse Sampling") if show_progress else enumerate(t_sequence)

        with torch.no_grad():
            for i, t in iterator:
                t_batch = torch.full((x0.shape[0],), t, device=self.device, dtype=x0.dtype)

                # 현재 시점에서 velocity 예측
                v_pred = self.sit_adapter.predict(x_t, t_batch)

                if return_velocities:
                    velocities.append(v_pred.detach().clone())

                # 다음 시점으로 forward step (Euler method)
                if i < len(t_sequence) - 1:
                    dt = t_sequence[i+1] - t

                    if method == "euler":
                        # 단순 Euler 적분
                        x_t = x_t + v_pred * dt
                    elif method == "heun":
                        # Heun's method (더 정확한 2차 방법)
                        x_t_temp = x_t + v_pred * dt
                        t_next = torch.full((x0.shape[0],), t_sequence[i+1], device=self.device, dtype=x0.dtype)
                        v_pred_next = self.sit_adapter.predict(x_t_temp, t_next)
                        x_t = x_t + 0.5 * (v_pred + v_pred_next) * dt
                    else:
                        raise ValueError(f"Unknown integration method: {method}")

        return velocities if return_velocities else x_t

    def forward_sample_with_velocity_path(
        self,
        noise: torch.Tensor,
        return_velocities: bool = True,
        method: str = "euler",
        show_progress: bool = False
    ) -> List[torch.Tensor]:
        """
        노이즈에서 시작해서 깨끗한 이미지까지의 순방향 경로와 velocity 시퀀스 추출

        Args:
            noise: 시작 노이즈 (B, C, H, W)
            return_velocities: velocity 시퀀스 반환 여부
            method: 적분 방법 ("euler", "heun")
            show_progress: 진행률 표시 여부

        Returns:
            List[torch.Tensor]: velocity 시퀀스 또는 최종 깨끗한 이미지
        """
        noise = noise.to(self.device)

        # 역방향: t=1에서 t=0으로
        t_sequence = torch.linspace(0.999, 0.001, self.n_steps, device=self.device)

        velocities = []
        x_t = noise.clone()

        iterator = tqdm(enumerate(t_sequence), total=len(t_sequence), desc="SiT Forward Sampling") if show_progress else enumerate(t_sequence)

        with torch.no_grad():
            for i, t in iterator:
                t_batch = torch.full((noise.shape[0],), t, device=self.device, dtype=noise.dtype)

                # 현재 시점에서 velocity 예측
                v_pred = self.sit_adapter.predict(x_t, t_batch)

                if return_velocities:
                    velocities.append(v_pred.detach().clone())

                # 다음 시점으로 이동 (순방향이므로 -v_pred)
                if i < len(t_sequence) - 1:
                    dt = t_sequence[i+1] - t  # 음수값 (시간이 감소)

                    if method == "euler":
                        # velocity는 x0 방향을 가리키므로 순방향에서는 -v_pred 사용
                        x_t = x_t - v_pred * dt  # dt가 음수이므로 실제로는 더하기
                    elif method == "heun":
                        x_t_temp = x_t - v_pred * dt
                        t_next = torch.full((noise.shape[0],), t_sequence[i+1], device=self.device, dtype=noise.dtype)
                        v_pred_next = self.sit_adapter.predict(x_t_temp, t_next)
                        x_t = x_t - 0.5 * (v_pred + v_pred_next) * dt
                    else:
                        raise ValueError(f"Unknown integration method: {method}")

        return velocities if return_velocities else x_t

    def compute_ode_trajectory(
        self,
        x0: torch.Tensor,
        n_eval_points: int = 100,
        method: str = "rk4"
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        ODE solver를 사용한 정밀한 trajectory 계산

        Args:
            x0: 시작 이미지
            n_eval_points: 평가 포인트 수
            method: ODE solver 방법

        Returns:
            (times, trajectory): 시간 포인트들과 trajectory
        """
        try:
            from torchdiffeq import odeint
        except ImportError:
            raise ImportError("torchdiffeq가 필요합니다. 'pip install torchdiffeq'로 설치하세요.")

        x0 = x0.to(self.device)
        t_eval = torch.linspace(0.001, 0.999, n_eval_points, device=self.device)

        def velocity_func(t, x):
            """ODE function: dx/dt = v(x, t)"""
            t_batch = torch.full((x.shape[0],), float(t), device=self.device, dtype=x.dtype)
            with torch.no_grad():
                v = self.sit_adapter.predict(x, t_batch)
            return v

        # ODE 적분
        with torch.no_grad():
            trajectory = odeint(
                velocity_func,
                x0,
                t_eval,
                method=method,
                atol=1e-5,
                rtol=1e-5
            )

        return t_eval, [trajectory[i] for i in range(len(trajectory))]