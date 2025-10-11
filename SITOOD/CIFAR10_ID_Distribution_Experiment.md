# SiT-DiffPath v2: CIFAR-10 ID 분포 변경 실험

## 실험 개요

### 목적
ImageNet 사전학습 SiT 모델을 사용하여 **ID 분포를 CIFAR-10으로 변경**했을 때의 OOD 탐지 성능 변화를 분석

### 핵심 질문
1. **더 제한적인 ID 분포**가 OOD 탐지 성능을 향상시키는가?
2. **해상도 차이** (32x32 → 256x256)가 궤적 패턴에 미치는 영향은?
3. **ImageNet 사전학습 지식**이 다른 도메인에서도 유효한가?

---

## 🔑 핵심 아이디어: 도메인 전이 vs 모델 재학습

### **왜 SiT 모델 재학습이 불필요한가?**

**기존 접근법 (전통적 전이학습):**
```
ImageNet 모델 → Fine-tuning → CIFAR-10 특화 모델
문제: 대용량 계산, 시간 소모, 과적합 위험
```

**우리 접근법 (통계적 전이학습):**
```
ImageNet SiT (고정) → CIFAR-10 통계량 추출 → 새로운 통계 모델 학습
장점: 빠른 적응, 계산 효율성, 범용성 유지
```

### **실험의 혁신성**
- **모델 가중치 변경 없음**: SiT와 VAE는 완전히 고정
- **표현 공간 활용**: ImageNet 학습된 latent space에서 CIFAR-10 패턴 발견
- **통계적 적응**: 19차원 DiffPath 통계량으로 도메인 차이 포착

---

## 이론적 근거

### 1. 왜 ImageNet 사전학습 모델로 CIFAR-10 처리가 가능한가?

#### A. 계층적 표현 학습
```
CIFAR-10 Image (32x32)
    ↓ Upscaling
256x256 Image
    ↓ VAE Encoder (ImageNet 학습)
32x32x4 Latent (Domain-agnostic)
    ↓ SiT Model (ImageNet 학습)
Velocity Field (Universal patterns)
```

#### B. 클래스 포함 관계
```python
CIFAR-10 = {airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck}
ImageNet ⊃ CIFAR-10  # 모든 CIFAR-10 클래스가 ImageNet에 존재
```

#### C. VAE의 일반화 능력
- **의미적 일관성**: 고양이는 해상도와 관계없이 고양이로 인코딩
- **추상화 수준**: Latent space에서는 해상도보다 의미적 특징이 중요
- **재구성 목표**: 다양한 품질의 이미지를 동일한 객체로 매핑

### 2. SiT Velocity Field의 범용성

#### A. 물리적 직관
```python
v = SiT(z_t, t)  # "현재 latent에서 어떤 방향으로 이동해야 하는가?"
```

#### B. ImageNet 학습의 포괄성
- **1.2M 이미지**: 거의 모든 자연 객체 커버
- **다양한 변화 패턴**: 단순→복잡 객체의 변화 규칙 학습
- **일반적 이동 패턴**: 노이즈→클린 변환의 보편적 원리

---

## 실험 설계

### 1. 데이터 구성

#### A. ID 데이터 (변경)
```bash
# Before: ImageNet subset
--id_data_dir "/path/to/imagenet_val_k2"

# After: CIFAR-10
--id_data_dir "/path/to/cifar10_train"  # Training
--id_test_dir "/path/to/cifar10_test"   # Evaluation
```

#### B. OOD 데이터 (동일)
```bash
--ood_data_dirs "/path/to/ninco_data/NINCO/NINCO_OOD_classes"
# 추가 옵션: SVHN, CIFAR-100, ImageNet-O 등
```

### 2. 실험 조건

#### A. 모델 설정
- **SiT 모델**: ImageNet 사전학습 (고정) ⚠️ **재학습 불필요**
- **VAE**: ImageNet 사전학습 `sd-vae-ft-ema` (고정) ⚠️ **재학습 불필요**
- **통계 모델**: 새로 학습 (KDE, GMM) ✅ **이 부분만 새로 학습**

#### B. 전처리 파이프라인
```python
# CIFAR-10 → SiT 호환 변환
transforms.Compose([
    transforms.Lambda(lambda x: center_crop_arr(x, 256)),  # 32x32 → 256x256
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # [-1,1]
])
```

#### C. 하이퍼파라미터
- **공간**: Latent space
- **배치 크기**: 4-8 (메모리 효율성)
- **적분 단계**: 20 steps
- **특성**: Phase 1 + Phase 2 + Divergence (19차원)

---

## 예상 결과 및 가설

### 1. 성능 향상 가설

#### A. ID 분포 집중 효과
```
ImageNet (1000 classes, 복잡한 분포) → 넓은 통계 분포
CIFAR-10 (10 classes, 단순한 분포)  → 좁은 통계 분포
```
**예상**: ID 분포가 더 집중되어 **OOD와의 구분이 명확**해질 것

#### B. 해상도 정규화 효과
```
CIFAR-10: 모든 이미지가 32x32 → 256x256로 동일하게 업스케일
ImageNet: 다양한 해상도 → 256x256로 불균등하게 리사이즈
```
**예상**: 더 **일관된 전처리**로 통계 분포 안정성 향상

### 2. 메트릭별 예상

| 메트릭 | ImageNet 기준 | CIFAR-10 예상 | 근거 |
|--------|---------------|---------------|------|
| **AUROC** | 0.55-0.57 | **0.65-0.75** | ID 분포 집중 |
| **AUPR** | 0.77-0.79 | **0.80-0.85** | 명확한 경계 |
| **FPR95** | 0.93+ | **0.85-0.90** | False positive 감소 |

### 3. 방법별 예상 변화

```python
# 예상 성능 순위 변화
# Before: gmm_hybrid > kde_1d > ensemble > gmm_basic
# After:  gmm_hybrid >> kde_1d ≈ ensemble >> gmm_basic

# 핵심: gmm_hybrid의 압도적 우위 예상
# 이유: 19차원 특성이 단순한 CIFAR-10 패턴을 더 잘 포착
```

---

## 실행 계획

### 1. 데이터 준비

```bash
# CIFAR-10 다운로드 및 전처리
python prepare_cifar10.py \
    --output_dir "./data/cifar10" \
    --split_ratio 0.8  # train/test split
```

### 2. 모델 학습

```bash
# CIFAR-10 ID로 통계 모델 학습
python sit_diffpath_v2/scripts/train_sit_diffpath_v2.py \
    --id_data_dir "./data/cifar10/train" \
    --max_samples None \
    --sampling_strategy equal \
    --output_dir "./runs/cifar10_experiment" \
    --batch_size 8 \
    --space latent \
    --use_geometric True \
    --use_divergence True
```

### 3. 성능 평가

```bash
# CIFAR-10 vs NINCO 평가
python sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
    --model_path "./runs/cifar10_experiment/sit_diffpath_v2_model.pkl" \
    --id_data_dir "./data/cifar10/test" \
    --ood_data_dirs "./data/ninco_data/NINCO/NINCO_OOD_classes" \
    --max_samples 1000 \
    --batch_size 8 \
    --space latent \
    --output_dir "./runs/cifar10_evaluation"
```

---

## 분석 관점

### 1. 정량적 분석

#### A. 성능 지표 비교
```python
metrics_comparison = {
    'baseline_imagenet': {
        'kde_1d': {'auroc': 0.557, 'aupr': 0.787, 'fpr95': 0.940},
        'gmm_hybrid': {'auroc': 0.567, 'aupr': 0.782, 'fpr95': 0.933},
        'ensemble': {'auroc': 0.555, 'aupr': 0.775, 'fpr95': 0.932}
    },
    'cifar10_experiment': {
        # 실험 후 채우기
    }
}
```

#### B. 통계적 유의성 검증
- **Bootstrap 신뢰구간**: 성능 차이의 통계적 유의성
- **McNemar 테스트**: 분류 결과의 유의한 차이 여부

### 2. 정성적 분석

#### A. 궤적 패턴 시각화
```python
# CIFAR-10 vs ImageNet 궤적 비교
visualize_trajectories({
    'imagenet_cat': imagenet_trajectory,
    'cifar10_cat': cifar10_trajectory
})
```

#### B. 통계 분포 분석
```python
# 19차원 특성의 분포 변화
compare_feature_distributions({
    'S1_speed_sum': [imagenet_dist, cifar10_dist],
    'L_path_length': [imagenet_dist, cifar10_dist],
    'divergence_mean': [imagenet_dist, cifar10_dist]
})
```

### 3. 실패 사례 분석

#### A. 오분류 패턴
- **False Positive**: CIFAR-10이 OOD로 잘못 분류된 경우
- **False Negative**: NINCO가 ID로 잘못 분류된 경우

#### B. 특성 기여도 분석
```python
# 각 특성의 판별 기여도
feature_importance = analyze_discriminative_power(
    features=['S1_*', 'S2_*', 'L_*', 'eta_*', 'divergence_*']
)
```

---

## 확장 실험

### 1. 추가 ID 도메인 실험

#### A. 다른 제한적 도메인
```bash
# Medical Images
--id_data_dir "./data/chest_xray"

# Satellite Images
--id_data_dir "./data/satellite_images"

# Artistic Images
--id_data_dir "./data/wikiart"
```

#### B. ImageNet 서브셋
```bash
# Animals only
--id_data_dir "./data/imagenet_animals"

# Vehicles only
--id_data_dir "./data/imagenet_vehicles"
```

### 2. OOD 데이터 다양화

```bash
# CIFAR-10에 특화된 OOD
--ood_data_dirs "./data/svhn,./data/cifar100,./data/tiny_imagenet"

# Natural vs Synthetic OOD
--ood_data_dirs "./data/natural_ood,./data/synthetic_ood"
```

### 3. 방법론 개선 실험

#### A. 앙상블 가중치 최적화
```python
# CIFAR-10 특화 가중치 학습
optimal_weights = learn_ensemble_weights(
    id_data=cifar10_train,
    ood_data=validation_ood,
    methods=['kde_1d', 'gmm_hybrid']  # gmm_basic 제외
)
```

#### B. 특성 선택 최적화
```python
# 19차원 → 최적 차원 선택
selected_features = feature_selection(
    features=all_19_features,
    target=ood_labels,
    method='mutual_information'
)
```

---

## 예상 성과 및 기여

### 1. 학술적 기여

#### A. SiT-DiffPath 일반화 능력 검증
- **도메인 적응성**: 사전학습 모델의 범용성 확인
- **해상도 무관성**: 저해상도→고해상도 변환의 유효성
- **분포 집중 효과**: 제한적 ID가 OOD 탐지에 미치는 영향

#### B. 방법론적 인사이트
- **특성 중요도**: 어떤 DiffPath 통계가 가장 중요한가?
- **앙상블 최적화**: 도메인별 최적 조합 전략
- **전이학습 한계**: ImageNet → 다른 도메인의 성능 경계

#### C. **🚀 새로운 패러다임 제시**
- **"Zero-Shot Domain Adaptation"**: 모델 재학습 없는 도메인 적응
- **통계적 전이학습**: 기존 Fine-tuning의 효율적 대안
- **범용 OOD 탐지기**: 하나의 모델로 여러 도메인 지원

### 2. 실용적 기여

#### A. 계산 효율성
- **🔥 모델 재학습 불필요**: 통계 모델만 학습으로 빠른 적응
  - ImageNet SiT 학습: ~수주 GPU 시간
  - 통계 모델 학습: ~수분 CPU 시간
- **메모리 효율성**: 작은 데이터셋으로 실험 가능
- **배포 간소화**: 하나의 SiT 모델로 다양한 도메인 서비스

#### B. 응용 확장성
- **의료 이미지**: X-ray, MRI 등에 즉시 적응 가능
- **산업 이미지**: 제품 검사, 품질 관리 등 빠른 구축
- **보안 응용**: 이상 탐지, 위조 검출 등 실시간 적용
- **🎯 핵심**: 새로운 도메인마다 몇 분 안에 OOD 탐지기 구축 가능

---

## 실험 체크리스트

### 1. 사전 준비
- [ ] CIFAR-10 데이터셋 다운로드
- [ ] 전처리 파이프라인 구현
- [ ] 기존 ImageNet 결과 백업

### 2. 실험 실행
- [ ] CIFAR-10 통계 모델 학습
- [ ] 성능 평가 및 결과 저장
- [ ] 시각화 및 분석 코드 실행

### 3. 분석 및 정리
- [ ] 성능 지표 비교 분석
- [ ] 궤적 패턴 시각화
- [ ] 실패 사례 분석
- [ ] 결과 보고서 작성

### 4. 확장 실험 (선택)
- [ ] 다른 ID 도메인 실험
- [ ] 앙상블 가중치 최적화
- [ ] 특성 선택 실험

---

## 참고 자료

### 논문
- SiT: Scalable Interpolant Transformers
- Flow Matching for Generative Modeling
- DiffPath: Out-of-Distribution Detection via Path-Based Methods

### 코드
- `sit_diffpath_v2/`: 메인 구현체
- `scripts/train_sit_diffpath_v2.py`: 학습 스크립트
- `scripts/evaluate_sit_diffpath_v2.py`: 평가 스크립트

### 데이터셋
- CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html
- NINCO: https://github.com/deeplearning-wisc/ninco
- ImageNet: https://www.image-net.org/

---

*실험 실행 날짜: [날짜 입력]*
*실험자: [이름 입력]*
*버전: SiT-DiffPath v2.0*