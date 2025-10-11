# SiT 특화 OOD 탐지 통계량 설계 (개정판)

## 핵심 설계 철학

**DiffPath 기본 통계 (S^(1), S^(2))** + **SiT 특화 기하학적 통계** + **의미 공간 통계**의 **하이브리드 접근법**

- **기본 축**: DiffPath의 1·2차 통계 (속도/곡률) 유지
- **SiT 강점 활용**: 경로 기하학적 특성 + Transformer의 의미론적 표현력
- **이중 공간 분석**: 픽셀 공간 + 의미 공간(CLIP 등)에서 병행 측정

---

## 1. 기본 통계량 (DiffPath 호환)

### 1.1 속도 기반 기본 통계
```python
# DiffPath 기본 통계의 자연스러운 치환
def basic_diffpath_statistics(v_path):
    """
    v_path: [T, B, C, H, W] - 시간별 velocity field
    """
    # S^(1): 누적 속도 (Path Length 근사)
    speed = torch.norm(v_path, dim=(2,3,4))  # [T, B]
    S1 = speed.sum(dim=0) * dt  # [B]

    # S^(2): 속도 변화율 (Curvature)
    velocity_diff = v_path[1:] - v_path[:-1]  # [T-1, B, C, H, W]
    curvature = torch.norm(velocity_diff, dim=(2,3,4))  # [T-1, B]
    S2 = curvature.sum(dim=0)  # [B]

    return {
        'speed_S1': S1,
        'curvature_S2': S2,
        'speed_trajectory': speed,  # 시간별 분석용
        'curvature_trajectory': curvature
    }
```

---

## 2. SiT 특화 기하학적 통계량

### 2.1 경로 길이 및 직진성
```python
def geometric_path_statistics(z_path, v_path):
    """
    경로의 기하학적 특성 측정
    z_path: [T, B, C, H, W] - 실제 경로 점들
    """
    z_flat = z_path.flatten(2)  # [T, B, D]

    # 경로 길이 L
    path_segments = z_flat[1:] - z_flat[:-1]  # [T-1, B, D]
    segment_lengths = torch.norm(path_segments, dim=2)  # [T-1, B]
    L = segment_lengths.sum(dim=0)  # [B]

    # 직진성 η (1이면 완전 직선)
    direct_distance = torch.norm(z_flat[-1] - z_flat[0], dim=1)  # [B]
    eta = direct_distance / (L + 1e-10)  # [B] ∈ (0, 1]

    # 정규화 곡률 κ (규모 불변)
    kappa_normalized = []
    for t in range(len(v_path)-1):
        v_curr = v_path[t].flatten(1)  # [B, D]
        v_next = v_path[t+1].flatten(1)

        # 속도 변화
        dv_dt = (v_next - v_curr) / dt

        # 현재 속도에 수직한 성분 (방향 변화만 측정)
        v_norm = torch.norm(v_curr, dim=1, keepdim=True)  # [B, 1]
        v_unit = v_curr / (v_norm + 1e-10)

        # 수직 성분 투영
        parallel_component = torch.sum(dv_dt * v_unit, dim=1, keepdim=True) * v_unit
        perpendicular_component = dv_dt - parallel_component

        # 정규화 곡률
        kappa = torch.norm(perpendicular_component, dim=1) / (v_norm.squeeze() + 1e-10)
        kappa_normalized.append(kappa)

    kappa_trajectory = torch.stack(kappa_normalized)  # [T-1, B]
    kappa_mean = kappa_trajectory.mean(dim=0)  # [B]

    return {
        'path_length_L': L,
        'straightness_eta': eta,
        'normalized_curvature': kappa_mean,
        'curvature_trajectory': kappa_trajectory
    }
```

### 2.2 시간 일관성 및 동역학적 특성
```python
def temporal_dynamics_statistics(v_path):
    """
    velocity field의 시간적 일관성 측정
    """
    v_flat = v_path.flatten(2)  # [T, B, D]

    # 시간축 속도 분산
    v_mean = v_flat.mean(dim=0)  # [B, D] - 시간 평균 속도
    velocity_variance = []
    for t in range(len(v_flat)):
        var_t = torch.norm(v_flat[t] - v_mean, dim=1)**2  # [B]
        velocity_variance.append(var_t)

    velocity_temporal_var = torch.stack(velocity_variance).mean(dim=0)  # [B]

    # 곡률 집중도 (분포 엔트로피)
    def compute_curvature_entropy(kappa_trajectory):
        """곡률 분포의 엔트로피 계산"""
        entropy_scores = []
        for b in range(kappa_trajectory.shape[1]):  # 배치별 처리
            kappa_seq = kappa_trajectory[:, b]  # [T-1]

            # 히스토그램 기반 엔트로피
            hist = torch.histogram(kappa_seq, bins=10, density=True)[0]
            hist = hist + 1e-10  # numerical stability
            entropy = -torch.sum(hist * torch.log(hist))
            entropy_scores.append(entropy)

        return torch.stack(entropy_scores)  # [B]

    return {
        'velocity_temporal_variance': velocity_temporal_var,
        'curvature_entropy': compute_curvature_entropy
    }
```

### 2.3 Flow Field 발산 (Hutchinson Estimator)
```python
def flow_divergence_statistics(model, z_path, t_path, n_probes=2):
    """
    Hutchinson estimator를 이용한 효율적 발산 계산
    ∇·v ≈ E[r^T J_v r] where r ~ N(0,I)
    """
    divergence_estimates = []

    for t_idx, (z_t, t) in enumerate(zip(z_path, t_path)):
        z_t.requires_grad_(True)

        # 여러 probe vector로 추정
        div_estimates_t = []
        for _ in range(n_probes):
            # Random probe vector
            r = torch.randn_like(z_t)

            # Forward pass
            v = model(z_t, t)

            # Compute J_v^T r using autograd
            vjp = torch.autograd.grad(
                outputs=v,
                inputs=z_t,
                grad_outputs=r,
                create_graph=True,
                retain_graph=True
            )[0]

            # r^T J_v r = r^T vjp
            div_estimate = torch.sum(r * vjp, dim=(1,2,3))  # [B]
            div_estimates_t.append(div_estimate)

        # Average over probes
        div_t = torch.stack(div_estimates_t).mean(dim=0)  # [B]
        divergence_estimates.append(div_t)

        z_t.requires_grad_(False)

    divergence_trajectory = torch.stack(divergence_estimates)  # [T, B]

    # 경로 평균 발산
    div_mean = divergence_trajectory.mean(dim=0)  # [B]

    # 발산의 시간적 변동성
    div_temporal_var = divergence_trajectory.var(dim=0)  # [B]

    return {
        'divergence_mean': div_mean,
        'divergence_temporal_variance': div_temporal_var,
        'divergence_trajectory': divergence_trajectory
    }
```

---

## 3. 의미 공간 통계량 (Semantic Space)

### 3.1 의미 임베딩 기반 경로 분석
```python
def semantic_space_statistics(z_path, semantic_encoder):
    """
    의미 공간(CLIP 등)에서의 경로 통계 계산
    픽셀 공간의 기하량이 놓칠 수 있는 의미론적 변화 포착
    """
    # 의미 임베딩 추출
    semantic_embeddings = []
    for t in range(len(z_path)):
        z_t = z_path[t]  # [B, C, H, W]

        # 정규화 (CLIP 등이 요구하는 범위로)
        z_normalized = (z_t + 1) / 2  # [-1,1] → [0,1]

        # 의미 임베딩
        with torch.no_grad():
            embed_t = semantic_encoder(z_normalized)  # [B, D_semantic]
        semantic_embeddings.append(embed_t)

    semantic_path = torch.stack(semantic_embeddings)  # [T, B, D_semantic]

    # 의미 공간에서의 "velocity"
    semantic_velocity = semantic_path[1:] - semantic_path[:-1]  # [T-1, B, D]

    # 기하학적 통계들을 의미 공간에서 재계산
    # 의미 경로 길이
    semantic_segments = torch.norm(semantic_velocity, dim=2)  # [T-1, B]
    L_semantic = semantic_segments.sum(dim=0)  # [B]

    # 의미 직진성
    semantic_direct = torch.norm(semantic_path[-1] - semantic_path[0], dim=1)  # [B]
    eta_semantic = semantic_direct / (L_semantic + 1e-10)  # [B]

    # 의미 곡률
    semantic_curvature = torch.norm(semantic_velocity[1:] - semantic_velocity[:-1], dim=2)
    kappa_semantic = semantic_curvature.mean(dim=0)  # [B]

    # 의미 공간 엔트로피
    semantic_var = semantic_velocity.var(dim=0).mean(dim=1)  # [B]

    return {
        'semantic_path_length': L_semantic,
        'semantic_straightness': eta_semantic,
        'semantic_curvature': kappa_semantic,
        'semantic_variance': semantic_var
    }
```

### 3.2 다중 인코더 앙상블
```python
def multi_encoder_semantic_analysis(z_path, encoders_dict):
    """
    여러 의미 인코더 (CLIP, DINOv2 등)를 이용한 robust 분석
    편향 완화 및 다양한 의미적 측면 포착
    """
    multi_semantic_stats = {}

    for encoder_name, encoder in encoders_dict.items():
        stats = semantic_space_statistics(z_path, encoder)

        # 인코더별로 prefix 추가
        for key, value in stats.items():
            multi_semantic_stats[f'{encoder_name}_{key}'] = value

    # 앙상블 통계 (평균 및 분산)
    ensemble_stats = {}
    stat_names = ['semantic_path_length', 'semantic_straightness',
                  'semantic_curvature', 'semantic_variance']

    for stat_name in stat_names:
        values = [multi_semantic_stats[f'{enc}_{stat_name}']
                 for enc in encoders_dict.keys()]
        values_stacked = torch.stack(values)  # [n_encoders, B]

        ensemble_stats[f'{stat_name}_mean'] = values_stacked.mean(dim=0)
        ensemble_stats[f'{stat_name}_std'] = values_stacked.std(dim=0)

    return multi_semantic_stats, ensemble_stats
```

---

## 4. 통합 통계량 시스템

### 4.1 하이브리드 특징 추출기
```python
class HybridSiTStatistics:
    def __init__(self, semantic_encoders=None, n_divergence_probes=2):
        self.semantic_encoders = semantic_encoders or {
            'clip': load_clip_encoder(),
            'dinov2': load_dinov2_encoder()
        }
        self.n_probes = n_divergence_probes

    def compute_all_statistics(self, z_path, v_path, t_path, model):
        """
        모든 통계량을 한번에 계산

        Returns:
            feature_dict: 정규화된 특징 벡터들의 딕셔너리
        """
        features = {}

        # 1. 기본 DiffPath 통계
        basic_stats = basic_diffpath_statistics(v_path)
        features.update(basic_stats)

        # 2. 기하학적 통계
        geometric_stats = geometric_path_statistics(z_path, v_path)
        features.update(geometric_stats)

        # 3. 시간 역학 통계
        temporal_stats = temporal_dynamics_statistics(v_path)
        features.update(temporal_stats)

        # 4. 발산 통계 (선택적 - 비용 고려)
        if model is not None:
            div_stats = flow_divergence_statistics(
                model, z_path, t_path, self.n_probes
            )
            features.update(div_stats)

        # 5. 의미 공간 통계
        if self.semantic_encoders:
            _, semantic_ensemble = multi_encoder_semantic_analysis(
                z_path, self.semantic_encoders
            )
            features.update(semantic_ensemble)

        # 6. 특징 정규화
        normalized_features = self.normalize_features(features)

        return normalized_features

    def normalize_features(self, features):
        """
        스케일 불변성을 위한 특징 정규화
        """
        normalized = {}

        for key, values in features.items():
            if torch.is_tensor(values) and values.dim() == 1:  # [B] 형태
                # 채널/해상도당 평균으로 정규화
                if 'path_length' in key or 'speed' in key:
                    # 길이 기반 특징은 이미지 크기로 정규화
                    normalized[key] = values / np.sqrt(256 * 256)  # √(H*W)
                elif 'curvature' in key:
                    # 곡률은 상대적 값이므로 표준화만
                    normalized[key] = (values - values.mean()) / (values.std() + 1e-10)
                else:
                    # 기타 특징들은 min-max 정규화
                    v_min, v_max = values.min(), values.max()
                    normalized[key] = (values - v_min) / (v_max - v_min + 1e-10)
            else:
                normalized[key] = values

        return normalized
```

### 4.2 적응적 가중치 학습
```python
class AdaptiveWeightLearner:
    def __init__(self, method='mutual_info'):
        self.method = method
        self.weights = {}

    def learn_weights(self, id_features, ood_features):
        """
        ID/OOD 구분에 대한 각 특징의 기여도 기반 가중치 학습
        """
        if self.method == 'mutual_info':
            return self._mutual_info_weights(id_features, ood_features)
        elif self.method == 'fisher_score':
            return self._fisher_score_weights(id_features, ood_features)
        else:
            return self._uniform_weights(id_features)

    def _mutual_info_weights(self, id_features, ood_features):
        """상호정보량 기반 가중치"""
        from sklearn.feature_selection import mutual_info_classif

        weights = {}
        for feature_name in id_features.keys():
            if not torch.is_tensor(id_features[feature_name]):
                continue

            # 특징 결합
            id_vals = id_features[feature_name].numpy()
            ood_vals = ood_features[feature_name].numpy()
            X = np.concatenate([id_vals, ood_vals]).reshape(-1, 1)
            y = np.concatenate([np.zeros(len(id_vals)), np.ones(len(ood_vals))])

            # 상호정보량 계산
            mi = mutual_info_classif(X, y)[0]
            weights[feature_name] = mi

        # 정규화
        total_weight = sum(weights.values())
        for key in weights:
            weights[key] /= total_weight

        return weights
```

---

## 5. 실용적 구현 가이드

### 5.1 효율성 최적화
```python
@torch.jit.script
def efficient_path_statistics(z_path: torch.Tensor, v_path: torch.Tensor) -> Dict[str, torch.Tensor]:
    """JIT 컴파일된 핵심 통계 계산"""
    # 기본 통계들만 JIT으로 최적화
    z_flat = z_path.flatten(2)  # [T, B, D]

    # 경로 길이
    segments = z_flat[1:] - z_flat[:-1]
    L = torch.norm(segments, dim=2).sum(dim=0)

    # 직진성
    direct = torch.norm(z_flat[-1] - z_flat[0], dim=1)
    eta = direct / (L + 1e-10)

    # 속도 통계
    speed = torch.norm(v_path, dim=(2,3,4)).sum(dim=0)

    return {
        'path_length': L,
        'straightness': eta,
        'total_speed': speed
    }

def chunked_computation(z_path, v_path, chunk_size=16):
    """대용량 배치 처리"""
    B = z_path.shape[1]
    n_chunks = (B + chunk_size - 1) // chunk_size

    results = []
    for i in range(n_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, B)

        z_chunk = z_path[:, start_idx:end_idx]
        v_chunk = v_path[:, start_idx:end_idx]

        chunk_stats = efficient_path_statistics(z_chunk, v_chunk)
        results.append(chunk_stats)

    # 결과 병합
    merged_results = {}
    for key in results[0].keys():
        merged_results[key] = torch.cat([r[key] for r in results])

    return merged_results
```

### 5.2 실험적 검증 프레임워크
```python
def ablation_study_framework():
    """체계적 ablation study를 위한 프레임워크"""

    feature_groups = {
        'basic': ['speed_S1', 'curvature_S2'],
        'geometric': ['path_length_L', 'straightness_eta', 'normalized_curvature'],
        'temporal': ['velocity_temporal_variance'],
        'divergence': ['divergence_mean', 'divergence_temporal_variance'],
        'semantic': ['semantic_path_length_mean', 'semantic_straightness_mean']
    }

    # 실험 시나리오
    experiments = {
        'baseline': ['basic'],
        'geometric_enhanced': ['basic', 'geometric'],
        'temporal_enhanced': ['basic', 'geometric', 'temporal'],
        'semantic_enhanced': ['basic', 'geometric', 'semantic'],
        'full': ['basic', 'geometric', 'temporal', 'divergence', 'semantic']
    }

    return feature_groups, experiments
```

---

## 결론 및 핵심 개선사항

### 이전 설계 대비 주요 개선점:

1. **수학적 정확성**: SiT의 velocity field 특성을 정확히 반영한 통계량 정의
2. **하이브리드 접근**: 픽셀 기하학적 + 의미론적 특성을 모두 활용
3. **효율적 구현**: Hutchinson estimator, JIT 최적화, chunked processing
4. **실용적 정규화**: 스케일 불변성과 데이터셋 간 일반화 고려
5. **체계적 검증**: 단계별 ablation study 프레임워크 제공

**핵심**: SiT의 "경로-기하 + 의미론적 민감도"를 살려 DDPM 기반 방법보다 **더 안정적이고 해석 가능한 OOD 탐지**를 달성합니다.