"""
SiTAdapter 래퍼 및 자동 설정
sit_adapter.py의 의존성 문제를 해결하고 더 유연한 모델 로딩 제공
"""

import os
import sys
import torch
from typing import Optional


def setup_sit_environment():
    """
    SiT 모델 사용을 위한 환경 설정

    Returns:
        bool: 설정 성공 여부
    """
    try:
        # 현재 디렉토리에서 sit_adapter 찾기
        current_dir = os.path.dirname(__file__)

        # 가능한 sit_adapter 경로들
        possible_paths = [
            os.path.join(current_dir, '..', '..'),  # SITOOD 루트
            os.path.join(current_dir, '..', '..', '..'),  # 상위 디렉토리
            '.',  # 현재 디렉토리
        ]

        for path in possible_paths:
            sit_adapter_path = os.path.join(path, 'sit_adapter.py')
            if os.path.exists(sit_adapter_path):
                if path not in sys.path:
                    sys.path.append(path)
                print(f"[INFO] Found sit_adapter at: {path}")
                return True

        print("[WARNING] sit_adapter.py not found in expected locations")
        return False

    except Exception as e:
        print(f"[ERROR] Failed to setup SiT environment: {e}")
        return False


def create_sit_adapter(
    cfg_scale: float = 0.0,
    ckpt: Optional[str] = None,
    device: str = "auto"
) -> Optional[object]:
    """
    SiTAdapter 생성 (에러 처리 포함)

    Args:
        cfg_scale: CFG scale (0.0 권장)
        ckpt: 체크포인트 경로 (None이면 기본값)
        device: 디바이스

    Returns:
        SiTAdapter 인스턴스 또는 None (실패시)
    """
    try:
        # 환경 설정
        if not setup_sit_environment():
            print("[ERROR] SiT environment setup failed")
            return None

        # SiTAdapter import
        try:
            from sit_adapter import SiTAdapter
        except ImportError as e:
            print(f"[ERROR] Failed to import SiTAdapter: {e}")
            print("Make sure sit_adapter.py and required dependencies are available")
            return None

        # 디바이스 설정
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        # SiTAdapter 생성
        adapter = SiTAdapter(cfg_scale=cfg_scale, ckpt=ckpt)
        adapter.device = torch.device(device)

        print(f"[INFO] SiTAdapter created successfully")
        print(f"  - Device: {adapter.device}")
        print(f"  - CFG Scale: {cfg_scale}")
        print(f"  - Prediction Mode: {adapter.prediction_mode}")

        return adapter

    except Exception as e:
        print(f"[ERROR] Failed to create SiTAdapter: {e}")
        print("This might be due to:")
        print("  1. Missing SiT model files")
        print("  2. Incorrect model path in sit_adapter.py")
        print("  3. Missing dependencies (models, train_utils)")
        return None


def validate_sit_adapter(adapter) -> bool:
    """
    SiTAdapter 동작 검증

    Args:
        adapter: SiTAdapter 인스턴스

    Returns:
        bool: 검증 성공 여부
    """
    try:
        if adapter is None:
            return False

        # 간단한 forward 테스트
        test_input = torch.randn(1, 4, 32, 32, device=adapter.device)
        test_t = torch.tensor([0.5], device=adapter.device)

        with torch.no_grad():
            output = adapter.predict(test_input, test_t)

        if output is not None and output.shape == test_input.shape:
            print(f"[INFO] SiTAdapter validation passed")
            return True
        else:
            print(f"[WARNING] SiTAdapter validation failed: unexpected output shape")
            return False

    except Exception as e:
        print(f"[ERROR] SiTAdapter validation failed: {e}")
        return False


class FallbackSiTAdapter:
    """
    실제 SiT 모델이 없을 때 사용하는 폴백 어댑터
    데모나 테스트 용도
    """

    def __init__(self, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.prediction_mode = "velocity"
        print("[WARNING] Using FallbackSiTAdapter (for demo/testing only)")

    def predict(self, x_t, t):
        """더미 velocity 예측"""
        # 간단한 패턴: 중심으로 향하는 velocity
        batch_size = x_t.shape[0]
        center_y, center_x = x_t.shape[-2] // 2, x_t.shape[-1] // 2

        # 중심으로 향하는 gradient 생성
        y_coords, x_coords = torch.meshgrid(
            torch.arange(x_t.shape[-2], device=x_t.device),
            torch.arange(x_t.shape[-1], device=x_t.device),
            indexing='ij'
        )

        grad_y = (center_y - y_coords.float()) * 0.01
        grad_x = (center_x - x_coords.float()) * 0.01

        # 채널별로 확장
        velocity = torch.zeros_like(x_t)
        for c in range(x_t.shape[1]):
            velocity[:, c] = grad_y if c == 0 else grad_x

        # 시간에 따른 변화
        t_val = t.mean().item() if t.dim() > 0 else float(t)
        time_factor = torch.sin(torch.tensor(t_val * 3.14159)) + 1.0

        return velocity * time_factor + torch.randn_like(velocity) * 0.1

    def alpha_sigma(self, t):
        """Linear interpolant"""
        t_clamped = t.clamp(0, 0.999)
        return t_clamped, 1.0 - t_clamped


def get_sit_adapter(
    cfg_scale: float = 0.0,
    ckpt: Optional[str] = None,
    device: str = "auto",
    fallback_on_error: bool = True
):
    """
    SiTAdapter 생성 (자동 폴백 포함)

    Args:
        cfg_scale: CFG scale
        ckpt: 체크포인트 경로
        device: 디바이스
        fallback_on_error: 실패시 폴백 어댑터 사용 여부

    Returns:
        SiTAdapter 또는 FallbackSiTAdapter
    """
    print("[INFO] Attempting to create SiTAdapter...")

    # 실제 SiTAdapter 시도
    adapter = create_sit_adapter(cfg_scale=cfg_scale, ckpt=ckpt, device=device)

    if adapter is not None and validate_sit_adapter(adapter):
        return adapter

    # 실패시 폴백
    if fallback_on_error:
        print("[INFO] Falling back to FallbackSiTAdapter for demo purposes")
        return FallbackSiTAdapter(device=device)
    else:
        raise RuntimeError("Failed to create SiTAdapter and fallback disabled")


def get_recommended_config():
    """추천 설정 반환"""
    return {
        'cfg_scale': 0.0,  # unconditional 생성을 위해
        'device': 'auto',
        'fallback_on_error': True,  # 데모/테스트용
    }