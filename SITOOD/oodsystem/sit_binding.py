# SiTAdapter와 quick_vnorm_probe.py에 정확 매칭하는 바인딩
# sit_binding.py
from __future__ import annotations
from typing import Callable, Optional, Tuple
import sys
import os
import torch
import torch.nn as nn

# SiT 프로젝트 루트를 import path에 추가
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

@torch.inference_mode()
def encode_vae_mean(vae, x: torch.Tensor, scale: float = 0.18215) -> torch.Tensor:
    """
    VAE 결정론적 인코딩 (quick_vnorm_probe.py의 encode_vae 함수와 동일)
    이중 노이즈 문제를 방지하기 위해 sample() 대신 mean 사용
    """
    posterior = vae.encode((x + 1) / 2)  # [-1,1] -> [0,1] 정규화
    return posterior.latent_dist.mean * scale  # (B,4,32,32)

def bind_adapter(device: str = "cuda") -> Tuple[nn.Module, Optional[Callable[[torch.Tensor], torch.Tensor]], bool]:
    """
    기존 SiTAdapter와 VAE를 바인딩하여 중간 특징 추출기에서 사용할 수 있도록 준비
    
    Returns:
        sit_adapter: 기존 SiTAdapter 인스턴스 (predict, alpha_sigma 메서드 포함)
        vae_encode_fn: VAE mean 인코딩 함수 (latent space용)
        expect_latent: True (latent space 사용)
    """
    from sit_adapter import SiTAdapter
    
    # 기존 SiTAdapter 인스턴스 생성 (CFG=0.0 권장)
    adapter = SiTAdapter(cfg_scale=0.0)
    adapter.model = adapter.model.to(device).eval()
    
    # VAE 로드 (quick_vnorm_probe.py와 동일한 방식)
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    
    # VAE 인코딩 함수 생성
    def vae_encode_fn(x: torch.Tensor) -> torch.Tensor:
        return encode_vae_mean(vae, x, scale=0.18215)
    
    # latent space 사용 설정
    expect_latent = True
    
    return adapter, vae_encode_fn, expect_latent
