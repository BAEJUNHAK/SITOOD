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
from sklearn.neighbors import NearestNeighbors
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from scipy import stats

# ------------------------------
# Interpolant (Linear) helpers
# ------------------------------

def fixed_eps_like(x: torch.Tensor, seed: int = 12345, per_sample: bool = False, sample_idx: int = 0) -> torch.Tensor:
    """
    고정된 noise 생성 - 재현성 보장
    per_sample=True면 각 샘플별로 다른 seed 사용 (sample_idx 기반)
    """
    if per_sample:
        actual_seed = seed + sample_idx
    else:
        actual_seed = seed
        
    try:
        # 최신 PyTorch에서 generator 사용 시도
        g = torch.Generator(device=x.device)
        g.manual_seed(actual_seed)
        return torch.randn_like(x, generator=g)
    except TypeError:
        # 구버전 PyTorch에서 대안 방법 사용
        current_state = torch.get_rng_state()
        torch.manual_seed(actual_seed)
        if x.is_cuda:
            torch.cuda.manual_seed(actual_seed)
        result = torch.randn_like(x)
        torch.set_rng_state(current_state)
        return result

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
    - 여러 t/블록에서 mean 또는 concat aggregation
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
        agg: str = "mean",                           # "mean" | "concat"
        per_sample_noise: bool = False,              # 샘플별 다른 noise 사용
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
        self.agg = agg
        self.per_sample_noise = per_sample_noise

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
        
        # 블록 간 aggregation
        if self.agg == "concat" and len(feats) > 1:
            v = torch.cat(feats, dim=-1)  # (B, D*num_blocks)
        else:
            v = torch.stack(feats, dim=0).mean(dim=0) if len(feats) > 1 else feats[0]  # (B, D)
        return v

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
            
            if self.per_sample_noise:
                # 배치 내 각 샘플별로 다른 noise 사용
                eps_list = []
                for i in range(base.shape[0]):
                    eps_i = fixed_eps_like(base[i:i+1], seed=self.fixed_noise_seed, 
                                         per_sample=True, sample_idx=i)
                    eps_list.append(eps_i)
                eps = torch.cat(eps_list, dim=0)
            else:
                # 기존 방식: 모든 샘플에 동일한 noise
                eps = fixed_eps_like(base, seed=self.fixed_noise_seed)
            
            x_t = a.view(-1, 1, 1, 1) * base + s.view(-1, 1, 1, 1) * eps
            v = self._hook_forward(x_t, t)                     # (B,D) or (B,D*num_blocks)
            vecs_t.append(v)
        
        # 시간 간 aggregation
        if self.agg == "concat" and len(vecs_t) > 1:
            v_t = torch.cat(vecs_t, dim=-1)  # (B, D*num_blocks*num_t)
        else:
            v_t = torch.stack(vecs_t, dim=0).mean(dim=0)  # (B, D) or (B, D*num_blocks)
        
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
        
        print(f"[INFO] 중간 피처 추출 시작 - 총 {len(dataset)}개 이미지, 배치 크기: {batch_size}")
        
        out = []
        total_batches = (len(dataset) + batch_size - 1) // batch_size
        
        for i in range(0, len(dataset), batch_size):
            batch_idx = i // batch_size + 1
            print(f"[INFO] 배치 {batch_idx}/{total_batches} 처리 중... ({i+1}~{min(i+batch_size, len(dataset))}/{len(dataset)})")
            
            batch = torch.stack(dataset[i:i+batch_size], dim=0)
            v = self.extract_batch(batch, encode_vae_mean=encode_vae_mean)
            out.append(v.cpu())
            
            print(f"[INFO] 배치 {batch_idx} 완료 - 추출된 피처 크기: {v.shape}")
        
        result = torch.cat(out, dim=0)                            # (N,D)
        print(f"[INFO] 중간 피처 추출 완료 - 최종 피처 크기: {result.shape}")
        return result

# ------------------------------
# 통계 모델: PCA + Mahalanobis / GMM
# ------------------------------

class PCAMahalanobis:
    def __init__(self, pca_dim: int = 256, lambda_reg: float = 1e-3, 
                 use_ledoit_wolf: bool = False, random_state: int = 0):
        self.pca_dim = pca_dim
        self.lambda_reg = lambda_reg
        self.use_ledoit_wolf = use_ledoit_wolf
        self.random_state = random_state
        self.pca: Optional[PCA] = None
        self.mu: Optional[np.ndarray] = None
        self.cov_inv: Optional[np.ndarray] = None

    def fit(self, F_id: torch.Tensor | np.ndarray):
        print(f"[INFO] PCA + 마할라노비스 통계 학습 시작...")
        print(f"[INFO] 입력 피처 크기: {F_id.shape}")
        
        X = F_id.numpy() if isinstance(F_id, torch.Tensor) else F_id
        print(f"[INFO] PCA 학습 중 - 목표 차원: {self.pca_dim}")
        
        self.pca = PCA(n_components=self.pca_dim, whiten=False, svd_solver="auto", random_state=self.random_state)
        Xr = self.pca.fit_transform(X)
        print(f"[INFO] PCA 변환 완료 - 변환된 크기: {Xr.shape}")
        print(f"[INFO] 설명된 분산 비율: {self.pca.explained_variance_ratio_.sum():.4f}")
        
        print(f"[INFO] L2 정규화 적용 중...")
        Xr = Xr / (np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-12)
        
        print(f"[INFO] 마할라노비스 통계 계산 중...")
        mu = Xr.mean(axis=0, keepdims=True)
        Xm = Xr - mu
        
        if self.use_ledoit_wolf:
            print(f"[INFO] Ledoit-Wolf 축소 공분산 사용")
            # Ledoit-Wolf 축소 추정량 사용
            lw = LedoitWolf()
            cov = lw.fit(Xm).covariance_
            print(f"[INFO] Ledoit-Wolf 축소 파라미터: {lw.shrinkage_:.4f}")
        else:
            print(f"[INFO] 경험적 공분산 + 대각 정칙화 사용")
            cov = (Xm.T @ Xm) / max(1, (Xm.shape[0] - 1))
            
        print(f"[INFO] 공분산 행렬 크기: {cov.shape}")
        print(f"[INFO] 정칙화 파라미터 λ: {self.lambda_reg}")
        
        # 추가 대각 정칙화 (Ledoit-Wolf 사용 시에도 수치 안정성을 위해)
        cov_reg = cov + (self.lambda_reg * np.eye(cov.shape[0], dtype=cov.dtype))
        cov_inv = np.linalg.inv(cov_reg)
        self.mu, self.cov_inv = mu, cov_inv
        
        print(f"[INFO] 마할라노비스 통계 학습 완료!")
        print(f"[INFO] - 평균 벡터 크기: {self.mu.shape}")
        print(f"[INFO] - 역공분산 행렬 크기: {self.cov_inv.shape}")
        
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
    """
    GMM 기반 OOD 스코어링
    - Mahalanobis와 동일한 PCA 공간에서 작동 (공간 일관성)
    - 동일한 L2 정규화 적용 (전처리 일관성)
    - Mahalanobis의 가우시안 단일 모드 가정을 다중 모드로 확장
    """
    def __init__(self, n_components: int = 10, covariance_type: str = "diag",
                 reg_covar: float = 1e-4, random_state: int = 0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type,
                                   reg_covar=reg_covar, random_state=random_state)

    def fit(self, Xr_normalized: np.ndarray):
        """
        이미 PCA + L2 정규화된 데이터에서 GMM 학습
        Args:
            Xr_normalized: PCAMahalanobis.transform() 결과 (N, pca_dim), L2 정규화됨
        """
        print(f"[INFO] GMM 학습 시작...")
        print(f"[INFO] GMM 입력 크기: {Xr_normalized.shape}")
        print(f"[INFO] GMM 설정 - 컴포넌트: {self.n_components}, 공분산: {self.covariance_type}")
        
        self.gmm.fit(Xr_normalized)
        
        # 학습 품질 체크
        log_likelihood = self.gmm.score(Xr_normalized)
        print(f"[INFO] GMM 학습 완료!")
        print(f"[INFO] - 평균 log-likelihood: {log_likelihood:.4f}")
        print(f"[INFO] - 컴포넌트 가중치: {self.gmm.weights_}")
        
        return self

    def score(self, Xr_normalized: np.ndarray) -> np.ndarray:
        """
        GMM 기반 OOD 점수 계산
        Args:
            Xr_normalized: PCAMahalanobis.transform() 결과
        Returns:
            scores: ↑ OOD (낮은 밀도 = 높은 점수)
        """
        if not hasattr(self.gmm, 'weights_'):
            raise RuntimeError("GMM이 fit되지 않았습니다.")
        
        log_probs = self.gmm.score_samples(Xr_normalized)
        # log-likelihood를 OOD 점수로 변환: 낮은 확률 = 높은 OOD 점수
        return -log_probs  # ↑ OOD

class KNNScorer:
    """
    KNN 기반 OOD 스코어링
    - Mahalanobis와 동일한 PCA 공간에서 작동 (공간 일관성)
    - 동일한 L2 정규화 적용 (전처리 일관성)
    - 비모수적 밀도 추정으로 가우시안 가정 없이 작동
    """
    def __init__(self, k: int = 20, metric: str = "euclidean", 
                 use_kth_distance: bool = False):
        self.k = k
        self.metric = metric
        self.use_kth_distance = use_kth_distance  # True: k번째 거리, False: 평균 거리
        self.knn: Optional[NearestNeighbors] = None

    def fit(self, Xr_normalized: np.ndarray):
        """
        이미 PCA + L2 정규화된 데이터에서 KNN 학습
        Args:
            Xr_normalized: PCAMahalanobis.transform() 결과 (N, pca_dim), L2 정규화됨
        """
        print(f"[INFO] KNN 스코어러 학습 시작...")
        print(f"[INFO] KNN 입력 크기: {Xr_normalized.shape}")
        print(f"[INFO] KNN 설정 - k: {self.k}, 거리: {self.metric}, k번째 거리: {self.use_kth_distance}")
        
        # KNN 학습
        self.knn = NearestNeighbors(n_neighbors=self.k, metric=self.metric, n_jobs=-1)
        self.knn.fit(Xr_normalized)
        
        # 학습 품질 체크 (평균 k-이웃 거리)
        distances, _ = self.knn.kneighbors(Xr_normalized)
        avg_distance = distances.mean()
        print(f"[INFO] KNN 학습 완료!")
        print(f"[INFO] - 평균 k-이웃 거리: {avg_distance:.4f}")
        print(f"[INFO] - 학습 데이터 크기: {Xr_normalized.shape[0]}")
        
        return self

    def score(self, Xr_normalized: np.ndarray) -> np.ndarray:
        """
        KNN 기반 OOD 점수 계산
        Args:
            Xr_normalized: PCAMahalanobis.transform() 결과
        Returns:
            scores: ↑ OOD (큰 거리 = 높은 점수)
        """
        if self.knn is None:
            raise RuntimeError("KNN이 fit되지 않았습니다.")
        
        distances, _ = self.knn.kneighbors(Xr_normalized)  # (N, k)
        
        if self.use_kth_distance:
            # k번째 이웃까지의 거리 (더 robust)
            scores = distances[:, -1]
        else:
            # 평균 k-이웃 거리
            scores = distances.mean(axis=1)
        
        return scores  # ↑ OOD

# ------------------------------
# 임계 & 메트릭
# ------------------------------

def calibrate_threshold_quantile(id_scores: Sequence[float], target_fpr: float = 0.05) -> float:
    s = np.asarray(id_scores, dtype=float)
    return float(np.quantile(s, 1.0 - target_fpr))

def calibrate_threshold_evt_gpd(id_scores: Sequence[float], target_fpr: float = 0.05, 
                                tail_fraction: float = 0.1) -> float:
    """
    Extreme Value Theory (EVT) + Generalized Pareto Distribution (GPD) 기반 임계값 계산
    
    Args:
        id_scores: ID 검증 점수들
        target_fpr: 목표 False Positive Rate
        tail_fraction: 상위 몇 %를 tail로 사용할지 (0.1 = 상위 10%)
    
    Returns:
        EVT 기반 임계값
    """
    s = np.asarray(id_scores, dtype=float)
    n = len(s)
    
    # 상위 tail_fraction을 tail로 선택
    tail_threshold = np.quantile(s, 1.0 - tail_fraction)
    excesses = s[s > tail_threshold] - tail_threshold
    
    if len(excesses) < 10:  # 최소 샘플 수 확인
        print(f"[WARNING] GPD tail 샘플이 부족합니다 ({len(excesses)}개). quantile로 폴백.")
        return calibrate_threshold_quantile(id_scores, target_fpr)
    
    try:
        # GPD 파라미터 추정 (method of moments 또는 MLE)
        # scipy.stats.genpareto 사용
        shape, loc, scale = stats.genpareto.fit(excesses, floc=0)  # loc=0으로 고정
        
        print(f"[INFO] GPD 파라미터 - shape(ξ): {shape:.4f}, scale(β): {scale:.4f}")
        
        # 목표 FPR에 대응하는 임계값 계산
        # P(X > u + x | X > u) = target_fpr * n / n_tail
        # 여기서 n_tail = len(excesses)
        n_tail = len(excesses)
        adjusted_fpr = target_fpr * n / n_tail
        
        if adjusted_fpr >= 1.0:
            print(f"[WARNING] Adjusted FPR >= 1.0 ({adjusted_fpr:.4f}). quantile로 폴백.")
            return calibrate_threshold_quantile(id_scores, target_fpr)
        
        # GPD quantile 계산
        if abs(shape) < 1e-6:  # shape ≈ 0 (exponential)
            x_quantile = -scale * np.log(adjusted_fpr)
        else:
            x_quantile = (scale / shape) * (adjusted_fpr**(-shape) - 1)
        
        evt_threshold = tail_threshold + x_quantile
        
        print(f"[INFO] EVT 임계값: {evt_threshold:.4f} (기본 quantile: {calibrate_threshold_quantile(id_scores, target_fpr):.4f})")
        
        # 합리성 검사: 너무 극단적이면 quantile로 폴백
        quantile_threshold = calibrate_threshold_quantile(id_scores, target_fpr)
        if evt_threshold < quantile_threshold * 0.5 or evt_threshold > quantile_threshold * 2.0:
            print(f"[WARNING] EVT 임계값이 비합리적입니다. quantile로 폴백.")
            return quantile_threshold
        
        return float(evt_threshold)
        
    except Exception as e:
        print(f"[WARNING] GPD 피팅 실패: {e}. quantile로 폴백.")
        return calibrate_threshold_quantile(id_scores, target_fpr)

def ensemble_scores_enhanced(score_dict: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None, 
                           method: str = "rank") -> np.ndarray:
    """
    다중 점수 앙상블 (Mahalanobis, GMM, KNN 등)
    
    Args:
        score_dict: {"maha": scores, "gmm": scores, "knn": scores}
        weights: {"maha": 0.4, "gmm": 0.3, "knn": 0.3}
        method: "rank", "zscore", "simple"
    """
    if len(score_dict) == 1:
        return list(score_dict.values())[0]
    
    if weights is None:
        # 기본 가중치: 모두 동일
        weights = {k: 1.0/len(score_dict) for k in score_dict.keys()}
    
    if method == "rank":
        # 랭크 기반 앙상블 (가장 robust)
        from scipy.stats import rankdata
        ensemble = np.zeros_like(list(score_dict.values())[0])
        for name, scores in score_dict.items():
            w = weights.get(name, 0.0)
            ensemble += w * rankdata(scores)
            
    elif method == "zscore":
        # Z-score 정규화
        ensemble = np.zeros_like(list(score_dict.values())[0])
        for name, scores in score_dict.items():
            w = weights.get(name, 0.0)
            scores_norm = (scores - np.mean(scores)) / (np.std(scores) + 1e-12)
            ensemble += w * scores_norm
            
    elif method == "simple":
        # 단순 가중 평균
        ensemble = np.zeros_like(list(score_dict.values())[0])
        for name, scores in score_dict.items():
            w = weights.get(name, 0.0)
            ensemble += w * scores
            
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    
    return ensemble

def compute_ood_metrics(id_scores: Sequence[float], ood_scores: Sequence[float]) -> Dict[str, float]:
    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    y_score = np.concatenate([np.asarray(id_scores), np.asarray(ood_scores)])
    auroc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)  # AUPR-Out
    fpr, tpr, thr = roc_curve(y_true, y_score)
    idx = np.argmax(tpr >= 0.95)
    fpr95 = float(fpr[idx]) if np.any(tpr >= 0.95) else float("nan")
    return {"auroc": float(auroc), "aupr_out": float(ap), "fpr95": fpr95}
