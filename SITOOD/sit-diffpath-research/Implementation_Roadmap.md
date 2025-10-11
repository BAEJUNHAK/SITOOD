# SiT-DiffPath 구현 로드맵 (개정판)

## 설계 철학 및 접근 전략

### 핵심 방향성
- **DiffPath 기본 통계**를 기반으로 **SiT 특화 기하학적 + 의미론적 통계** 점진적 추가
- **픽셀 공간 + 의미 공간** 하이브리드 분석
- **6단계 체계적 실험**으로 각 통계량 그룹의 기여도 검증
- **현실적 비용-효과** 고려한 실용적 구현

---

## Phase 1: 기본 검증 및 Baseline 구축 (1-2주)

### 1.1 SiT-기본 통계 Baseline 구현
```python
# Step 1: 최소 구현으로 시작
def baseline_sit_diffpath(sit_model, x):
    """
    기본 DiffPath 통계 (S^(1), S^(2))만으로 SiT OOD 탐지
    """
    # PF-ODE 경로 생성 (결정론적, 안정적)
    z_path, v_path = sit_model.sample_path(
        x, method="ode", nfe=10  # 효율성을 위해 10 steps
    )

    # DiffPath 기본 통계
    speed = torch.norm(v_path, dim=(2,3,4)).sum(dim=0)  # S^(1)
    curvature = torch.norm(v_path[1:] - v_path[:-1], dim=(2,3,4)).sum(dim=0)  # S^(2)

    # 1D KDE 피팅 (ID 데이터로)
    kde_speed = fit_kde_1d(speed_id_samples)
    kde_curv = fit_kde_1d(curvature_id_samples)

    # OOD 스코어링
    ood_score = -kde_speed.score_samples(speed) - kde_curv.score_samples(curvature)
    return ood_score
```

**예상 결과**: AUROC 60-75% (데이터셋별 상이)
**목표**: DDPM-DiffPath와의 성능 격차 확인, SiT 적용 가능성 검증

### 1.2 실험 환경 구축
- **데이터셋**: CIFAR-10 (ID) vs CIFAR-100/SVHN (OOD)
- **SiT 모델**: 사전훈련된 SiT-XL/2 (ImageNet-256)
- **평가 지표**: AUROC, FPR@95TPR
- **비교 baseline**: Original DiffPath (DDPM), 기존 SITOOD vnorm

---

## Phase 2: 기하학적 통계 추가 (1-2주)

### 2.1 경로 기하학 통계 구현
```python
def enhanced_geometric_statistics(z_path, v_path):
    """
    기하학적 특성 추가: L, η, κ̄
    """
    # 경로 길이 L
    z_flat = z_path.flatten(2)
    segments = torch.norm(z_flat[1:] - z_flat[:-1], dim=2)
    L = segments.sum(dim=0)

    # 직진성 η = ||z_1 - z_0|| / L
    direct_distance = torch.norm(z_flat[-1] - z_flat[0], dim=1)
    eta = direct_distance / (L + 1e-10)

    # 정규화 곡률 κ̄ (방향 변화만 측정)
    normalized_curvature = compute_normalized_curvature(v_path)

    return L, eta, normalized_curvature

# 통합 특징
features = [S1, S2, L, eta, kappa_bar]  # 5차원
```

**예상 개선**: +3-8% AUROC
**핵심 가설**: SiT의 안정적 경로 → 기하학적 규칙성이 ID/OOD 구분에 유용

### 2.2 스케일 정규화
```python
def normalize_features(features, image_size=256):
    """
    해상도/스케일 불변 정규화
    """
    L_norm = L / np.sqrt(image_size * image_size)  # 이미지 크기 정규화
    eta_norm = eta  # 이미 [0,1] 범위
    kappa_norm = (kappa - kappa.mean()) / (kappa.std() + 1e-10)  # 표준화

    return [S1_norm, S2_norm, L_norm, eta_norm, kappa_norm]
```

---

## Phase 3: 의미 공간 확장 (2-3주)

### 3.1 CLIP 기반 의미 경로 분석
```python
def semantic_path_analysis(z_path, clip_encoder):
    """
    의미 공간에서 동일한 기하학적 통계 계산
    """
    # CLIP 임베딩 추출
    semantic_embeddings = []
    for z_t in z_path:
        z_normalized = (z_t + 1) / 2  # [-1,1] → [0,1]
        embed = clip_encoder(z_normalized)
        semantic_embeddings.append(embed)

    semantic_path = torch.stack(semantic_embeddings)

    # 의미 공간 기하학
    L_semantic = compute_semantic_path_length(semantic_path)
    eta_semantic = compute_semantic_straightness(semantic_path)
    kappa_semantic = compute_semantic_curvature(semantic_path)

    return L_semantic, eta_semantic, kappa_semantic

# 하이브리드 특징
pixel_features = [S1, S2, L_pixel, eta_pixel, kappa_pixel]
semantic_features = [L_semantic, eta_semantic, kappa_semantic]
hybrid_features = pixel_features + semantic_features  # 8차원
```

**예상 개선**: +5-12% AUROC (특히 semantic OOD에서)
**핵심**: Transformer의 의미론적 표현력 활용

### 3.2 다중 인코더 앙상블
```python
encoders = {
    'clip_vit_l14': load_clip_vit_l14(),
    'dinov2_vit_l14': load_dinov2_vit_l14()
}

# 앙상블 통계 (평균 및 분산)
semantic_stats_ensemble = multi_encoder_analysis(z_path, encoders)
final_features = pixel_features + semantic_stats_ensemble  # 10-12차원
```

---

## Phase 4: 발산 통계 및 고급 분석 (1-2주)

### 4.1 Hutchinson Divergence (선택적)
```python
def efficient_divergence_computation(model, z_path, t_path, n_probes=2):
    """
    비용-효과 고려한 발산 계산
    """
    # 경로의 일부 지점에서만 계산 (computational efficiency)
    sample_indices = [0, len(z_path)//2, len(z_path)-1]

    divergences = []
    for idx in sample_indices:
        div_estimate = hutchinson_divergence(
            model, z_path[idx], t_path[idx], n_probes=n_probes
        )
        divergences.append(div_estimate)

    div_mean = torch.stack(divergences).mean(dim=0)
    return div_mean
```

**비용-효과 분석**:
- **추가 계산 비용**: ~30-50% 증가
- **예상 성능 개선**: +2-5% AUROC
- **적용 조건**: 고성능이 필수인 경우에만

### 4.2 곡률 집중도 (엔트로피)
```python
def curvature_entropy_analysis(curvature_trajectory):
    """
    곡률 분포의 복잡도 측정
    ID: 곡률이 특정 범위에 집중
    OOD: 곡률이 분산됨
    """
    entropy = compute_distribution_entropy(curvature_trajectory)
    return entropy
```

---

## Phase 5: 통합 최적화 및 앙상블 (1-2주)

### 5.1 적응적 가중치 학습
```python
class OptimalWeightLearner:
    def __init__(self, method='mutual_info'):
        self.method = method

    def learn_weights(self, id_features, val_ood_features):
        """
        ID validation set으로 각 특징의 기여도 기반 가중치 학습
        """
        if self.method == 'mutual_info':
            weights = self.compute_mi_weights(id_features, val_ood_features)
        elif self.method == 'lightgbm':
            weights = self.train_lightgbm_weights(id_features, val_ood_features)

        return weights

# 최종 앙상블 스코어
final_score = Σ(w_i * individual_score_i)
```

### 5.2 성능 최적화
```python
# JIT 컴파일 최적화
@torch.jit.script
def fast_geometric_stats(z_path: torch.Tensor) -> torch.Tensor:
    """핵심 통계들만 JIT 최적화"""
    pass

# 배치 처리 최적화
def chunked_processing(data_loader, chunk_size=16):
    """메모리 효율적 대용량 처리"""
    pass
```

---

## Phase 6: 종합 평가 및 강건성 테스트 (1-2주)

### 6.1 다양한 데이터셋 검증
```python
evaluation_scenarios = {
    'vision_standard': {
        'id': 'CIFAR-10',
        'ood': ['CIFAR-100', 'SVHN', 'Textures', 'Places365']
    },
    'high_resolution': {
        'id': 'ImageNet-256',
        'ood': ['ImageNet-O', 'iNaturalist', 'SUN', 'Textures']
    },
    'domain_specific': {
        'id': 'CelebA',
        'ood': ['CIFAR-10', 'SVHN', 'Textures']
    }
}
```

### 6.2 강건성 분석
```python
robustness_tests = {
    'step_sensitivity': [5, 10, 15, 20],  # NFE steps
    'resolution_invariance': [64, 128, 256],  # 이미지 해상도
    'corruption_robustness': ['gaussian_noise', 'blur', 'brightness'],
    'ood_type_specificity': ['semantic', 'covariate', 'domain']
}
```

### 6.3 최종 벤치마킹
```python
baselines = {
    'diffpath_ddpm': 'Original DiffPath (DDPM)',
    'diffpath_sit_naive': 'Naive SiT adaptation (현재)',
    'sitood_vnorm': 'Existing SiT vnorm method',
    'mahalanobis': 'Mahalanobis distance',
    'energy_ood': 'Energy-based OOD'
}

# 목표 성능
target_improvements = {
    'auroc': '+5-15% vs baselines',
    'fpr95': '-20-40% vs baselines',
    'consistency': '3+ datasets에서 일관된 개선'
}
```

---

## 실험 우선순위 (6-Step Framework)

### Step 1: Baseline 재현 (1주)
- **목표**: SiT-Speed/Curv (S^(1), S^(2))만으로 AUROC 측정
- **성공 기준**: 기본 작동 확인, DDPM 대비 성능 격차 파악

### Step 2: 기하 추가 (1주)
- **목표**: L, η, κ̄ 추가 → 개선폭 측정
- **성공 기준**: +3% 이상 AUROC 개선

### Step 3: 의미 공간 (1-2주)
- **목표**: L̃, η̃, κ̃ 추가 → semantic-OOD에서의 이득 확인
- **성공 기준**: Semantic shift 시나리오에서 +5% 이상 개선

### Step 4: 발산 추가 (1주)
- **목표**: D̄ 추가 → 효과/비용 트레이드오프 평가
- **성공 기준**: 계산 비용 대비 합리적 성능 개선

### Step 5: 앙상블 (1주)
- **목표**: (픽셀기하)+(의미기하)+(발산)+(Speed/Curv) 가중합
- **성공 기준**: 개별 통계량 대비 안정적 성능 향상

### Step 6: 강건성 (1주)
- **목표**: N-step(5/10/20), 다양한 OOD 유형에서 검증
- **성공 기준**: 3개 이상 데이터셋에서 일관된 개선

---

## 위험 관리 및 Fallback 전략

### 주요 위험 요소
1. **의미 임베딩 편향**: CLIP이 특정 도메인에 편향
2. **발산 계산 비용**: 대규모 배치에서 메모리/시간 오버헤드
3. **하이퍼파라미터 민감도**: 가중치 튜닝의 복잡성

### 대응 방안
1. **다중 인코더 + 라벨프리 보정**: DINOv2, CLIP 앙상블 + whitening
2. **적응적 발산 계산**: 배치 크기에 따른 probe 수 조절, 샘플링
3. **AutoML 가중치**: Optuna 등으로 자동 하이퍼파라미터 최적화

### Fallback Options
- **Step 2 실패 시**: 기본 통계만으로 진행, 다른 기하학적 지표 탐색
- **Step 3 실패 시**: 픽셀 공간 통계만 활용, 의미 공간 제외
- **전체 실패 시**: 개선된 정규화 + 앙상블 방법으로 기존 DiffPath 향상

---

## 예상 일정 및 마일스톤

```
Week 1:     Step 1-2 (Baseline + 기하학적 통계)
Week 2-3:   Step 3 (의미 공간 확장)
Week 4:     Step 4-5 (발산 + 앙상블)
Week 5:     Step 6 (강건성 테스트)
Week 6:     문서화, 최적화, 배포 준비
```

### 주요 마일스톤
- **Week 1**: CIFAR-10에서 baseline 대비 +5% AUROC 달성
- **Week 3**: Semantic OOD에서 +10% AUROC 달성
- **Week 5**: 3개 데이터셋에서 일관된 개선 확인
- **Week 6**: 재현 가능한 코드 및 문서 완성

---

## 성공 지표 및 평가 기준

### 정량적 목표
- **AUROC**: 기존 대비 5-15% 향상
- **FPR@95TPR**: 기존 대비 20-40% 감소
- **일관성**: 최소 3개 데이터셋에서 개선
- **효율성**: 추론 시간 2배 이하 증가

### 정성적 목표
- **해석가능성**: 각 통계량의 물리적/기하학적 의미 명확
- **이론적 정당성**: SiT 특성에 기반한 명확한 근거
- **실용성**: 다양한 SiT 모델과 도메인에서 적용 가능

이 로드맵은 **현실적 비용-효과를 고려한 단계적 접근**으로, SiT의 본질적 특성을 활용한 혁신적 OOD 탐지 방법론을 체계적으로 개발할 수 있도록 설계되었습니다.