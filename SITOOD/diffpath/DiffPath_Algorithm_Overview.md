# DiffPath: Out-of-Distribution Detection with Diffusion Models

## 개요 (Overview)

DiffPath는 2024년 NeurIPS에서 발표된 논문으로, **단일 unconditional 확산 모델(diffusion model)**을 사용하여 다양한 작업에서 Out-of-Distribution (OOD) 탐지를 수행하는 혁신적인 방법론입니다. 기존 방법들이 각 in-distribution 데이터셋마다 새로운 모델을 학습해야 하는 한계를 극복하고, 하나의 모델로 여러 OOD 탐지 작업을 수행할 수 있습니다.

- **논문 제목**: "Out-of-Distribution Detection with a Single Unconditional Diffusion Model"
- **발표**: NeurIPS 2024
- **arXiv**: https://arxiv.org/abs/2405.11881
- **코드**: https://github.com/clear-nus/diffpath

## 핵심 아이디어 (Core Idea)

DiffPath의 핵심 아이디어는 **확산 경로(diffusion path)의 변화율과 곡률**을 분석하는 것입니다:

1. **확산 경로**: 샘플을 표준 정규분포로 연결하는 확산 과정의 경로
2. **변화율 분석**: 서로 다른 분포에서 온 샘플들은 확산 경로의 변화율과 곡률이 다름
3. **단일 모델**: 하나의 unconditional 확산 모델로 다양한 OOD 탐지 작업 수행

## 알고리즘 상세 (Algorithm Details)

### 1. 통계량 계산 (Statistics Calculation)

코드 분석을 통해 DiffPath가 계산하는 주요 통계량들:

#### A. Epsilon (노이즈) 관련 통계량
```python
# 기본 epsilon 통계량
eps_sum = np.sum(eps, axis=(1,2,3,4))                    # ε의 합
eps_sum_abs = np.sum(np.abs(eps), axis=(1,2,3,4))        # |ε|의 합
eps_sum_sq = np.sum(eps**2, axis=(1,2,3,4))              # ε²의 합
eps_sum_sq_sqrt = np.sqrt(np.sum(eps**2, axis=(1,2,3,4))) # √(ε²의 합)
eps_sum_cb = np.sum(eps**3, axis=(1,2,3,4))              # ε³의 합
eps_sum_cb_cbrt = np.cbrt(np.sum(eps**3, axis=(1,2,3,4))) # ∛(ε³의 합)
```

#### B. 변화율 (Rate-of-change) 통계량
```python
# epsilon의 시간에 대한 변화율
eps_diff = np.diff(eps, axis=1) * n_ddim_steps           # dε/dt
deps_dt = np.sum(eps_diff, axis=(1,2,3,4))               # dε/dt의 합
deps_dt_abs = np.sum(np.abs(eps_diff), axis=(1,2,3,4))   # |dε/dt|의 합
deps_dt_sq = np.sum(eps_diff**2, axis=(1,2,3,4))         # (dε/dt)²의 합
deps_dt_sq_sqrt = np.sqrt(np.sum(eps_diff**2, axis=(1,2,3,4))) # √((dε/dt)²의 합)
deps_dt_cb = np.sum(eps_diff**3, axis=(1,2,3,4))         # (dε/dt)³의 합
deps_dt_cb_cbrt = np.cbrt(np.sum(eps_diff**3, axis=(1,2,3,4))) # ∛((dε/dt)³의 합)
```

### 2. DiffPath 변형 (DiffPath Variants)

#### A. DiffPath-1D
- **사용 통계량**: `deps_dt_sq_sqrt` (√((dε/dt)²의 합))
- **방법**: Kernel Density Estimation (KDE)
- **특징**: 단일 차원 통계량을 사용한 간단한 버전

```python
# DiffPath-1D에서 사용하는 통계량
s = d["deps_dt_sq_sqrt"]  # 핵심 1D 특성
```

#### B. DiffPath-6D
- **사용 통계량**: 6개 차원의 통계량 조합
  - `eps_sum`, `eps_sum_sq`, `eps_sum_cb`
  - `deps_dt`, `deps_dt_sq`, `deps_dt_cb`
- **방법**: Gaussian Mixture Model (GMM)
- **특징**: 더 풍부한 정보를 활용한 고차원 버전

```python
# DiffPath-6D에서 사용하는 6차원 특성
stacked = np.column_stack([eps, eps_sq, eps_cb, deps_dt, deps_dt_sq, deps_dt_cb])
```

### 3. 모델 학습 및 평가 파이프라인

#### A. 훈련 단계
1. **통계량 추출**: In-distribution 훈련 데이터에서 확산 경로 통계량 계산
2. **모델 학습**:
   - DiffPath-1D: KDE 모델 학습
   - DiffPath-6D: GMM 모델 하이퍼파라미터 그리드 서치 및 학습

#### B. 평가 단계
1. **테스트 통계량 계산**: ID/OOD 테스트 데이터에서 통계량 추출
2. **점수 계산**: 학습된 모델로 likelihood 점수 계산
3. **AUROC 평가**: ID와 OOD 점수를 비교하여 성능 측정

## 구현 세부사항 (Implementation Details)

### 1. 확산 과정 (Diffusion Process)
- **방법**: DDIM (Denoising Diffusion Implicit Models) 역방향 샘플링
- **기본 스텝**: 10 DDIM 스텝 사용
- **지원 모델**: ImageNet, CelebA 기반 확산 모델

### 2. 데이터셋 지원
- **ImageNet 계열**: 이미지 크기 조정 후 처리
- **CelebA**: 140x140 중앙 크롭 후 리사이징
- **기타**: CIFAR-10, SVHN, DTD(Textures), CIFAR-100

### 3. 하이퍼파라미터
- **KDE 대역폭**: 5 (DiffPath-1D)
- **GMM 구성요소**: 50, 100 (그리드 서치)
- **공분산 타입**: 'full', 'tied', 'diag', 'spherical'

## 핵심 장점 (Key Advantages)

1. **단일 모델 사용**: 여러 OOD 탐지 작업에 하나의 모델 재사용
2. **학습 비용 절약**: 새로운 in-distribution마다 모델 재학습 불필요
3. **강력한 성능**: 기존 개별 모델 방법들과 경쟁력 있는 성능
4. **다양성**: 1D와 6D 버전으로 복잡도와 성능 간 트레이드오프 제공

## 수학적 기반 (Mathematical Foundation)

DiffPath의 핵심 가정:
- **서로 다른 분포의 샘플들은 확산 경로에서 다른 기하학적 특성을 보임**
- **변화율 dε/dt와 곡률 정보가 분포 간 차이를 포착할 수 있음**
- **이러한 통계량들이 OOD 탐지에 효과적인 신호를 제공함**

## 파일 구조 설명

### 1. `ood_utils.py`
- 데이터 로딩 및 전처리 유틸리티
- 다양한 데이터셋 (CIFAR-10, CelebA, SVHN, DTD, CIFAR-100) 지원
- MPI 기반 분산 처리 지원

### 2. `save_train_statistics.py`
- In-distribution 훈련 데이터에서 확산 경로 통계량 추출
- 12가지 통계량 계산 및 저장

### 3. `save_test_statistics.py`
- 테스트 데이터 (ID/OOD)에서 확산 경로 통계량 추출
- 훈련과 동일한 통계량 계산

### 4. `eval_1d.py`
- DiffPath-1D 평가: `deps_dt_sq_sqrt` 통계량만 사용
- KDE 기반 likelihood 추정
- AUROC 성능 측정

### 5. `eval_6d.py`
- DiffPath-6D 평가: 6차원 통계량 조합 사용
- GMM 기반 likelihood 추정
- 그리드 서치를 통한 최적 하이퍼파라미터 탐색
- AUROC 성능 측정

## 실험적 검증 (Experimental Validation)

논문에서 보고된 결과:
- **다양한 OOD 벤치마크에서 경쟁력 있는 성능**
- **단일 모델로 여러 작업 수행 가능성 입증**
- **기존 개별 모델 방법들과 유사하거나 더 나은 성능**

이 방법론은 OOD 탐지 분야에서 중요한 발전을 나타내며, 실용적인 적용에서 큰 이점을 제공합니다.