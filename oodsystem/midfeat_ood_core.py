# 추출기(후반 블록 후킹), PCA/마할라/GMM, 메트릭/임계
# midfeat_ood_core.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

# ------------------------------
# Interpolant (Linear) helpers
# ------------------------------

def fixed_eps_like(x: torch.Tensor, seed: int = 12345) -> torch.Tensor:
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    return torch.randn_like(x, generator=g)

def alpha_sigma_linear(t: float) -> Tuple[float, float]:
    t = float(max(0.0, min(0.999, t)))
    return t, (1.0 - t)     # x_t = t*x + (1-t)*eps

# ------------------------------
# SiT forward signature normalizer
# ------------------------------

def try_forward_sit(sit_adapter, x_t: torch.Tensor, t: float | torch.Tensor):
    """
    SiTAdapter를 사용하여 velocity 예측
    sit_adapter는 이제 SiTAdapter 인스턴스이므로 .predict() 메서드 사용
    """
    if not torch.is_tensor(t):
        t = torch.full((x_t.shape[0],), float(t), device=x_t.device, dtype=x_t.dtype)
    return sit_adapter.predict(x_t, t)

# ------------------------------
# 블록 스택 탐색 & 후킹
# ------------------------------

@dataclass
class BlockSpec:
    module: nn.Module
    index: int

def find_block_stack(model: nn.Module) -> List[BlockSpec]:
    """
    DiT/SiT의 Transformer 블록 ModuleList를 휴리스틱하게 찾습니다.
    가장 긴 ModuleList 중 '동일 유형 반복'을 택합니다.
    """
    cands: List[Tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 8:
            children = list(mod)
            if len(children) >= 8 and len({type(m) for m in children}) == 1:
                cands.append((name, mod))
    if not cands:
        raise RuntimeError("Transformer block ModuleList를 찾지 못했습니다. sit_binding.py에서 수동 지정하세요.")
    _, stack = max(cands, key=lambda x: len(x[1]))
    return [BlockSpec(module=m, index=i) for i, m in enumerate(stack)]

class _HookCapture:
    def __init__(self, store: List[torch.Tensor]):
        self.store = store
        self.h = None
    def __call__(self, module, inp, out):
        with torch.no_grad():
            x = out
            if x.ndim == 3:      # (B,N,D)
                v = x.mean(dim=1)
            elif x.ndim == 4:    # (B,C,H,W)
                v = x.mean(dim=(2,3))
            else:                # fallback
                v = x.reshape(x.shape[0], -1)
            self.store.append(v.detach())
    def attach(self, module):
        self.h = module.register_forward_hook(self)
    def remove(self):
        if self.h is not None:
            self.h.remove(); self.h = None

# ------------------------------
# 중간 피처 추출기
# ------------------------------

class MidFeatureExtractor:
    """
    - SiT 1회 forward(=28블록 전부 통과) 중 후반 블록 출력 후킹 → 토큰/공간 평균 → (B,D)
    - 여러 t에서 평균(간단/튼튼) 또는 concat→PCA (이번 설계는 t-평균)
    """
    def __init__(
        self,
        sit_adapter,                                 # SiTAdapter 인스턴스
        block_ids: Sequence[int] = (-4,),            # 후반 블록 하나부터
        t_list: Sequence[float] = (0.35, 0.55),
        expect_latent: bool = True,
        fixed_noise_seed: int = 12345,
        device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
        use_amp: bool = True,
    ):
        self.sit_adapter = sit_adapter
        self.sit = sit_adapter.model.eval().to(device)  # 실제 모델 추출
        self.device = torch.device(device)
        self.block_stack = find_block_stack(self.sit)
        self.block_ids = list(block_ids)
        self.t_list = list(t_list)
        self.expect_latent = expect_latent
        self.fixed_noise_seed = fixed_noise_seed
        self.amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_available() else None

    @torch.no_grad()
    def _hook_forward(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        feats: List[torch.Tensor] = []
        hooks: List[_HookCapture] = []
        L = len(self.block_stack)
        ids = [i if i >= 0 else L + i for i in self.block_ids]
        for i in ids:
            hk = _HookCapture(feats)
            hk.attach(self.block_stack[i].module)
            hooks.append(hk)
        try:
            if self.amp_dtype is not None:
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                    _ = try_forward_sit(self.sit_adapter, x_t, t)
            else:
                _ = try_forward_sit(self.sit_adapter, x_t, t)
        finally:
            for hk in hooks:
                hk.remove()
        if not feats:
            raise RuntimeError("후킹된 피처가 없습니다. block_ids 또는 sit_binding를 확인하세요.")
        v = torch.stack(feats, dim=0).mean(dim=0) if len(feats) > 1 else feats[0]
        return v  # (B,D)

    @torch.no_grad()
    def extract_batch(
        self,
        imgs: torch.Tensor,                                    # (B,C,H,W) 픽셀 or (B,4,32,32) latent
        encode_vae_mean: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> torch.Tensor:
        base = imgs.to(self.device)
        if self.expect_latent:
            if encode_vae_mean is None:
                raise ValueError("expect_latent=True인데 encode_vae_mean이 없습니다.")
            base = encode_vae_mean(base).to(self.device)

        vecs_t = []
        for t in self.t_list:
            # SiTAdapter의 alpha_sigma 메서드 사용
            t_tensor = torch.full((base.shape[0],), t, device=self.device, dtype=base.dtype)
            a, s = self.sit_adapter.alpha_sigma(t_tensor)
            eps = fixed_eps_like(base, seed=self.fixed_noise_seed)
            x_t = a.view(-1, 1, 1, 1) * base + s.view(-1, 1, 1, 1) * eps
            v = self._hook_forward(x_t, t)                     # (B,D)
            vecs_t.append(v)
        v_t = torch.stack(vecs_t, dim=0).mean(dim=0)           # t-평균
        return v_t

    @torch.no_grad()
    def extract_dataset(
        self,
        images: Iterable[torch.Tensor] | torch.Tensor,
        encode_vae_mean: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        batch_size: int = 16
    ) -> torch.Tensor:
        if isinstance(images, torch.Tensor):
            dataset = [images[i] for i in range(images.shape[0])]
        else:
            dataset = list(images)
        out = []
        for i in range(0, len(dataset), batch_size):
            batch = torch.stack(dataset[i:i+batch_size], dim=0)
            v = self.extract_batch(batch, encode_vae_mean=encode_vae_mean)
            out.append(v.cpu())
        return torch.cat(out, dim=0)                            # (N,D)

# ------------------------------
# 통계 모델: PCA + Mahalanobis / GMM
# ------------------------------

class PCAMahalanobis:
    def __init__(self, pca_dim: int = 256, lambda_reg: float = 1e-3, random_state: int = 0):
        self.pca_dim = pca_dim
        self.lambda_reg = lambda_reg
        self.random_state = random_state
        self.pca: Optional[PCA] = None
        self.mu: Optional[np.ndarray] = None
        self.cov_inv: Optional[np.ndarray] = None

    def fit(self, F_id: torch.Tensor | np.ndarray):
        X = F_id.numpy() if isinstance(F_id, torch.Tensor) else F_id
        self.pca = PCA(n_components=self.pca_dim, whiten=False, svd_solver="auto", random_state=self.random_state)
        Xr = self.pca.fit_transform(X)
        Xr = Xr / (np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-12)
        mu = Xr.mean(axis=0, keepdims=True)
        Xm = Xr - mu
        cov = (Xm.T @ Xm) / max(1, (Xm.shape[0] - 1))
        cov_reg = cov + (self.lambda_reg * np.eye(cov.shape[0], dtype=cov.dtype))
        cov_inv = np.linalg.inv(cov_reg)
        self.mu, self.cov_inv = mu, cov_inv
        return self

    def transform(self, F: torch.Tensor | np.ndarray) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("PCA가 fit되지 않았습니다.")
        X = F.numpy() if isinstance(F, torch.Tensor) else F
        Xr = self.pca.transform(X)
        Xr = Xr / (np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-12)
        return Xr

    def score(self, F: torch.Tensor | np.ndarray) -> np.ndarray:
        if self.mu is None or self.cov_inv is None:
            raise RuntimeError("Mahalanobis 파라미터가 없습니다. fit 먼저 수행하세요.")
        Xr = self.transform(F)
        d = Xr - self.mu
        m = np.einsum("bi,ij,bj->b", d, self.cov_inv, d)
        return m  # ↑ OOD

class GMMDensity:
    def __init__(self, pca: PCA, n_components: int = 10, covariance_type: str = "diag",
                 reg_covar: float = 1e-6, random_state: int = 0):
        self.pca = pca
        self.gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type,
                                   reg_covar=reg_covar, random_state=random_state)

    def fit(self, F_id: torch.Tensor | np.ndarray):
        X = F_id.numpy() if isinstance(F_id, torch.Tensor) else F_id
        Xr = self.pca.transform(X)
        Xr = Xr / (np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-12)
        self.gmm.fit(Xr)
        return self

    def score(self, F: torch.Tensor | np.ndarray) -> np.ndarray:
        X = F.numpy() if isinstance(F, torch.Tensor) else F
        Xr = self.pca.transform(X)
        Xr = Xr / (np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-12)
        return -self.gmm.score_samples(Xr)  # ↑ OOD

# ------------------------------
# 임계 & 메트릭
# ------------------------------

def calibrate_threshold_quantile(id_scores: Sequence[float], target_fpr: float = 0.05) -> float:
    s = np.asarray(id_scores, dtype=float)
    return float(np.quantile(s, 1.0 - target_fpr))

def compute_ood_metrics(id_scores: Sequence[float], ood_scores: Sequence[float]) -> Dict[str, float]:
    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    y_score = np.concatenate([np.asarray(id_scores), np.asarray(ood_scores)])
    auroc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)  # AUPR-Out
    fpr, tpr, thr = roc_curve(y_true, y_score)
    idx = np.argmax(tpr >= 0.95)
    fpr95 = float(fpr[idx]) if np.any(tpr >= 0.95) else float("nan")
    return {"auroc": float(auroc), "aupr_out": float(ap), "fpr95": fpr95}
