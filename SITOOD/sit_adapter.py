# sit_adapter.py
import os, sys, math, inspect
from typing import Optional, Literal
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "SiT-XL/2"   # ImageNet-256 사전학습
IMAGE_SIZE = 256
PREDICTION_MODE: Literal["velocity","noise"] = "velocity"

# SiT 레포 루트에 이 파일을 두었다면 아래는 불필요.
# 그렇지 않다면: sys.path.append("/path/to/SiT")

import models as sit_models
import train_utils as sit_utils

class SiTAdapter:
    def __init__(self, cfg_scale: float = 0.0, ckpt: Optional[str] = None):
        """
        cfg_scale: 0.0 권장(재구성 OOD에서 클래스 조건 누수 방지)
        ckpt: 기본(None)이면 사전 훈련된 모델 사용
        """
        self.device = torch.device(DEVICE)
        self.prediction_mode = PREDICTION_MODE
        self.cfg_scale = float(cfg_scale)
        
        # 기본 사전 훈련된 모델 경로 설정
        if ckpt is None:
            # 현재 프로젝트 루트 기준으로 경로 설정
            project_root = os.path.dirname(os.path.abspath(__file__))
            ckpt = "/content/drive/MyDrive/PIL개인연구/SiT/pretrained_models/SiT-XL-2-256x256.pt"
        
        self.model = self._build_model(ckpt).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _build_model(self, ckpt=None):
        """
        SiT 모델 빌드. 체크포인트가 있으면 로드, 없으면 기본 모델 생성.
        """
        # 기본 모델 생성 (SiT-XL-2)
        from models import SiT_XL_2
        model = SiT_XL_2()
        
        # 체크포인트가 있으면 로드
        if ckpt is not None:
            state = torch.load(ckpt, map_location="cpu")
            # state dict 키 후보
            for k in ["model", "state_dict", "ema", "net", None]:
                if k is None:
                    try:
                        model.load_state_dict(state, strict=False)
                        break
                    except Exception:
                        pass
                elif k in state:
                    try:
                        model.load_state_dict(state[k], strict=False)
                        break
                    except Exception:
                        pass
        return model

    @torch.inference_mode()
    def _forward_try(self, z, t):
        """
        레포 버전별 forward 인자명을 자동 시도.
        우선순위: (z,t,y=None,cfg_scale) → (z,t,None,self.cfg_scale) → (z,t,y)
        """
        sig = inspect.signature(self.model.forward)
        params = list(sig.parameters.keys())

        # 공통 준비
        t_batch = t
        y_none = None
        # 기본 클래스 라벨 (ImageNet의 경우 1000개 클래스 중 0번 클래스 사용)
        y_default = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
        
        # 후보 시도
        candidates = []
        # with cfg
        candidates.append({"args": (z, t_batch, y_default, self.cfg_scale), "kwargs": {}})
        candidates.append({"args": (z, t_batch, y_default), "kwargs": {"cfg_scale": self.cfg_scale}})
        # no cfg
        candidates.append({"args": (z, t_batch, y_default), "kwargs": {}})
        # kw-variants
        candidates.append({"args": (), "kwargs": {"x": z, "t": t_batch, "y": y_default, "cfg_scale": self.cfg_scale}})
        candidates.append({"args": (), "kwargs": {"x": z, "t": t_batch, "y": y_default}})

        last_err = None
        for cand in candidates:
            try:
                out = self.model(*cand["args"], **cand["kwargs"])
                return out
            except Exception as e:
                last_err = e
        raise RuntimeError(f"forward signature mismatch; edit _forward_try to match your repo: {last_err}")

    @torch.inference_mode()
    def predict(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        returns velocity or noise, depending on PREDICTION_MODE
        """
        return self._forward_try(z_t, t)

    @torch.inference_mode()
    def integrate_to_zero(
        self,
        z_t: torch.Tensor,
        t_start: torch.Tensor,
        method: Literal["ode","sde"] = "ode",
        nfe: int = 150,
        atol: float = 1e-5,
        rtol: float = 1e-5,
        last_step: Optional[Literal["tweedie","mean","euler"]] = None,
    ) -> torch.Tensor:
        """
        간단 ODE 역적분 (velocity 기준). 정밀한 SDE/last-step은 sample.py의 구현을 가져다 쓰는 걸 권장.
        """
        if method != "ode":
            raise NotImplementedError("SDE path: hook your repo's SDE sampler here (sample.py).")
        try:
            from torchdiffeq import odeint
        except Exception:
            raise RuntimeError("pip install torchdiffeq")

        def f(t_scalar, z_flat):
            z = z_flat.view(z_t.shape)
            tb = torch.full((z.shape[0],), float(t_scalar), device=z.device, dtype=z.dtype)
            v = self.predict(z, tb)  # velocity
            dz = -v  # reverse (t -> 0)
            return dz.view(-1)

        z0 = odeint(
            func=f,
            y0=z_t.view(-1),
            t=torch.tensor([float(t_start.mean().item()), 0.0], device=z_t.device, dtype=z_t.dtype),
            atol=atol, rtol=rtol, method="rk4"
        )[-1].view(z_t.shape)
        return z0

    def alpha_sigma(self, t: torch.Tensor):
        """
        SiT Linear interpolant path: α(t) = t, σ(t) = 1-t
        Not VP-like (α²+σ²=1) but Linear interpolant
        """
        t_clamped = t.clamp(0, 0.999)
        alpha = t_clamped  # α(t) = t
        sigma = 1.0 - t_clamped  # σ(t) = 1-t
        return alpha, sigma

    @property
    def prediction_mode(self):
        return self._prediction_mode

    @prediction_mode.setter
    def prediction_mode(self, v):
        assert v in ("velocity","noise")
        self._prediction_mode = v
