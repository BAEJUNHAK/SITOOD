# SiT-DiffPath 심층 분석 및 설계 연구

## 1. 연구 배경 및 문제 정의

### 1.1 현재 상황
- 기존 DiffPath는 DDPM 기반으로 설계됨
- 현재 SiT 적용은 단순히 noise prediction → velocity prediction으로 치환
- SiT와 DDPM의 근본적 차이를 간과한 naive한 접근

### 1.2 핵심 연구 질문
1. **SiT의 선형 interpolant path가 DDPM의 확률적 경로보다 OOD 탐지에 적합한가?**
2. **기존 DiffPath 통계량들이 SiT에서도 동일한 의미를 가지는가?**
3. **SiT 고유의 특성을 활용한 새로운 OOD 탐지 방법론은 무엇인가?**

## 2. 수학적 기초 분석

### 2.1 공통 보간 공식 (DDPM ↔ SiT 통합 관점)

#### 일반적 보간 형태
많은 확산 모델에서 공통적으로 사용하는 보간:
```
z_t = α(t)x + σ(t)n, where n ~ N(0,I), t ∈ [0,1]
α(0)=1, σ(0)=0, α(1)=0, σ(1)=1
```

#### DDPM vs SiT의 핵심 차이점
- **DDPM (U-Net)**: **noise** ε̂_θ(z_t,t) 또는 **score** ∇log p_t(z_t) 예측
- **SiT (Transformer)**: **velocity** v_θ(z_t,t) ≈ ∂z_t/∂t의 조건부 기댓값 예측

#### 중요한 정정사항
> ⚠️ **주의**: "SiT = 선형 경로"는 **보간 함수가 선형**(α(t)=1-t, σ(t)=t)일 수 있다는 의미이지, **학습된 velocity field에 따른 실제 ODE 경로가 항상 직선**이라는 뜻이 아닙니다.
>
> 모델이 학습한 v_θ에 따라 실제 경로 z'=v_θ(z,t)는 **비선형**이 될 수 있습니다.

### 2.2 Velocity Field의 수학적 의미

#### 목표 속도장
```
u(z_t,t) = ∂z_t/∂t = α'(t)x + σ'(t)n
```

#### Flow Matching 관점에서의 모델
```
v_θ(z_t,t) ≈ E[u(z_t,t) | z_t, t]  (조건부 기대 속도)
```

이것이 SiT가 **score 대신 velocity**를 예측한다는 말의 정확한 수학적 의미입니다.

### 2.3 DiffPath 통계량의 자연스러운 치환

#### DDPM-DiffPath (노이즈 기반)
```python
# ε_k = ε̂_θ(z_{t_k}, t_k)로 계산하던 1·2차 통계
eps_sum = Σ ||ε_k||              # 누적 노이즈 크기
deps_dt = Σ ||ε_{k+1} - ε_k||    # 노이즈 변화율
```

#### SiT-DiffPath (속도 기반)
```python
# v_k = v_θ(z_{t_k}, t_k)로 동일한 형태로 계산
Speed: S^(1) = Σ ||v_k||Δt           # 누적 속도
Curv:  S^(2) = Σ ||v_{k+1} - v_k||   # 속도 변화율 (곡률)
```

#### 통계량 의미 비교
| 관점   | DDPM-DiffPath(노이즈/스코어)     | SiT-DiffPath(속도/경로)        |
|--------|------------------------------|-------------------------------|
| 측정대상 | ε̂ (확률적 구성요소)             | v_θ (기댓속도, 결정적)          |
| 민감도  | 확률적 복잡성, typical-set 편향 | 경로 기하·의미 변화, 곡률·발산   |
| 강점   | 저수준 통계의 예민함             | 고수준(semi-semantic) 구분력    |
| 약점   | Texture에 과대 likelihood     | 순수 픽셀기하만으로는 의미 둔감   |

**핵심**: 치환 자체는 수학적으로 일관되지만("경로 변화율 직접 관측"), **통계의 물리적 의미**가 달라집니다.

## 3. 현재 구현의 근본적 문제점

### 3.1 단순 치환의 한계
- **기존 접근**: 단순히 noise → velocity로 치환만 수행
- **간과된 점**: velocity field의 기하학적·의미론적 특성 무시
- **결과**: SiT 고유의 장점(Transformer 표현력, 안정적 경로)을 활용하지 못함

### 3.2 통계량 의미의 변질
```
DDPM (확률적)               →    SiT (결정론적)
---------------------------------------------------
확률적 불확실성 측정          →    기하학적 경로 형상 측정
Stochastic complexity      →    Geometric & semantic variation
Typical-set 편향           →    경로 곡률·발산 민감도
```

### 3.3 Optimal Transport 연결의 주의점
> ⚠️ **중요**: Flow matching/rectified-flow가 **2-Wasserstein OT와 일치**하려면 **특정 조건**(직선 보간 + 특정 손실/스케줄)이 필요합니다.
>
> 일반적인 SiT가 자동으로 OT 최적 운송을 **보장하지 않으므로**, "OT-cost 자체"보다는 **OT에서 영감 얻은 지표**(직진성/경로길이/곡률 정규화)를 사용하는 것이 안전합니다.

## 4. SiT 고유 특성 기반 새로운 접근법

### 4.1 Flow Matching 이론 활용

#### 4.1.1 Optimal Transport 관점
SiT는 optimal transport 이론에 기반:
```
C(x_0, x_1) = ||x_0 - x_1||²     # transport cost
π*(x_0, x_1) = optimal coupling
```

**OOD 탐지 활용**:
- ID 데이터는 낮은 transport cost distribution
- OOD 데이터는 높은 transport cost (비정상적 coupling)

#### 4.1.2 Flow Field 일관성
```python
# 이상적 velocity: 직선 interpolation
v_ideal(z_t, t) = x_1 - x_0

# 실제 model prediction
v_pred(z_t, t) = model(z_t, t)

# Flow field consistency
flow_consistency = ||v_pred - v_ideal||
```

### 4.2 제안하는 SiT-Specific 통계량

#### 4.2.1 Transport Efficiency Statistics
```python
# 1. Optimal Transport Cost
transport_cost = ||x_1 - x_0||²

# 2. Transport Efficiency
efficiency = ||∫v(z_t,t)dt|| / ||x_1 - x_0||

# 3. Path Curvature (직선에서의 편차)
curvature = ∫||dv/dt||dt

# 4. Flow Divergence
divergence = ∇·v(z_t, t)
```

#### 4.2.2 Interpolant Stability Statistics
```python
# 5. Interpolation Fidelity
fidelity = ||z(0) - x_0|| + ||z(1) - x_1||

# 6. Temporal Consistency
consistency = Var[v(z_t, t)] over t

# 7. Flow Smoothness
smoothness = ||∇v(z_t, t)||²

# 8. Conditional Stability (if class-conditional)
cond_stability = ||v(z_t,t|y) - v(z_t,t|y')||
```

### 4.3 기하학적 특성 활용

#### 4.3.1 Linear Manifold Hypothesis
```python
# SiT는 선형 interpolant → 데이터가 선형 manifold 구조 가정
# ID: 잘 정의된 선형 구조
# OOD: 선형 구조에서 벗어남

def linear_manifold_score(z_path):
    # Principal component analysis of path
    pca = PCA(n_components=1)
    pca.fit(z_path)

    # 1차원으로 설명되는 분산 비율
    linearity = pca.explained_variance_ratio_[0]
    return linearity
```

#### 4.3.2 Geometric Regularity
```python
def geometric_regularity(z_path):
    # 경로의 기하학적 규칙성 측정

    # 1. Path straightness
    direct_distance = ||z_path[-1] - z_path[0]||
    path_length = Σ||z_path[i+1] - z_path[i]||
    straightness = direct_distance / path_length

    # 2. Curvature concentration
    curvatures = compute_curvature(z_path)
    curvature_entropy = -Σp_i log p_i  # where p_i = curvature distribution

    return straightness, curvature_entropy
```

## 5. 설계 방법론

### 5.1 단계별 설계 접근법

#### Phase 1: 기초 검증
1. **Linear Path 특성 분석**
   - ID vs OOD에서 선형성 차이 실험적 검증
   - Transport cost distribution 분석

2. **기존 통계량 재평가**
   - DiffPath 통계량들의 SiT에서의 discriminative power 측정
   - 통계적 유의성 검증

#### Phase 2: SiT-Specific 설계
1. **Flow Matching 기반 통계량 개발**
   - Optimal transport cost 기반 metrics
   - Flow field consistency measures

2. **기하학적 특성 통계량**
   - Path linearity measures
   - Geometric regularity scores

#### Phase 3: 하이브리드 접근법
1. **Multi-Modal Statistics**
   - 기존 DiffPath + SiT-specific 통계량 결합
   - Ensemble scoring 방법론

2. **Adaptive Weighting**
   - 데이터셋별 최적 가중치 학습
   - Dynamic feature selection

### 5.2 구체적 구현 아키텍처

```python
class SiTOODDetector:
    def __init__(self):
        self.traditional_stats = DiffPathStatistics()  # 기존 통계량
        self.transport_stats = OptimalTransportStatistics()  # OT 기반
        self.geometric_stats = GeometricStatistics()  # 기하학적
        self.flow_stats = FlowFieldStatistics()  # Flow 기반

    def compute_features(self, x):
        # Multi-modal feature extraction
        z_path, v_path = self.sit_model.sample_path(x)

        features = {
            'traditional': self.traditional_stats(v_path),
            'transport': self.transport_stats(z_path),
            'geometric': self.geometric_stats(z_path),
            'flow': self.flow_stats(v_path, z_path)
        }
        return features

    def ood_score(self, features):
        # Ensemble scoring with learned weights
        scores = []
        for category, feats in features.items():
            score = self.category_scorers[category](feats)
            scores.append(self.weights[category] * score)
        return sum(scores)
```

### 5.3 이론적 정당화 방법

#### 5.3.1 Information-Theoretic Analysis
```python
# Mutual Information between path statistics and OOD labels
I(PathStats; OODLabel) = H(OODLabel) - H(OODLabel|PathStats)

# Compare: I_DDPM vs I_SiT
# Hypothesis: I_SiT < I_DDPM for naive adaptation
#           : I_SiT_optimized > I_DDPM for our method
```

#### 5.3.2 Optimal Transport Theory
```python
# Wasserstein distance between ID and OOD distributions
W_2(P_ID, P_OOD) = inf_γ ∫||x-y||²dγ(x,y)

# Hypothesis: SiT-specific stats better approximate W_2
```

## 6. 실험적 검증 계획

### 6.1 Ablation Studies
1. **개별 통계량 기여도 분석**
2. **Traditional vs SiT-specific 성능 비교**
3. **하이브리드 접근법 효과 검증**

### 6.2 Baseline 비교
- Original DiffPath (DDPM)
- Naive SiT adaptation (current)
- Our SiT-optimized method
- SITOOD (기존 SiT 기반 방법)

### 6.3 데이터셋 다양성
- Vision: CIFAR-10/100, ImageNet, CelebA
- Domain shift scenarios
- Various OOD types (semantic, covariate, domain)

## 7. 예상 한계점 및 대응 방안

### 7.1 잠재적 한계점
1. **선형 경로의 정보 제약**: 복잡한 OOD pattern 감지 어려움
2. **계산 복잡도**: 다중 통계량 계산의 오버헤드
3. **하이퍼파라미터 민감도**: 가중치 튜닝의 복잡성

### 7.2 대응 방안
1. **Hierarchical Statistics**: 다양한 resolution에서 통계량 계산
2. **Efficient Implementation**: GPU 최적화 및 병렬 처리
3. **AutoML 접근법**: 자동 하이퍼파라미터 최적화

## 8. 결론 및 향후 연구 방향

### 8.1 핵심 기여 예상
1. SiT 특성을 진정으로 활용한 첫 번째 OOD 탐지 방법론
2. Flow matching 이론과 OOD 탐지의 연결
3. 이론적으로 정당화된 SiT-specific 통계량 제안

### 8.2 향후 연구 방향
1. **다른 Flow-based 모델로의 확장** (Rectified Flow, etc.)
2. **Real-time OOD 탐지**를 위한 경량화 방법
3. **Conditional SiT**에서의 OOD 탐지 최적화

---

**중요**: 이 연구는 단순한 adaptation이 아닌, SiT의 본질적 특성을 이해하고 활용하는 근본적 접근법을 제안합니다. 기존 방법의 한계를 인정하고, 새로운 이론적 기반 위에서 설계된 방법론을 통해 더 효과적인 OOD 탐지가 가능할 것으로 기대됩니다.