# SiT-DiffPath: SiT 기반 DiffPath OOD 탐지 시스템

SiT (Scalable Interpolant Transformer) 모델을 사용하여 DiffPath 방법론을 구현한 Out-of-Distribution 탐지 시스템입니다.

## 🎯 주요 특징

- **SiT 기반**: Scalable Interpolant Transformer의 velocity prediction 활용
- **DiffPath 방법론**: 확산 경로의 기하학적 특성을 통한 OOD 탐지
- **다양한 통계량**: 기본 12가지 + 확장 6가지 통계량 지원
- **유연한 모델링**: 1D KDE, 6D GMM, Enhanced GMM 선택 가능
- **완전한 파이프라인**: 학습부터 평가까지 전체 워크플로우 제공

## 📁 프로젝트 구조

```
sit-diffpath/
├── core/                    # 핵심 모듈들
│   ├── reverse_sampler.py   # SiT 역방향 샘플링
│   ├── statistics.py        # 통계량 계산
│   └── ood_system.py        # 통합 OOD 시스템
├── utils/                   # 유틸리티 모듈들
│   ├── data_utils.py        # 데이터 로딩/전처리
│   └── eval_utils.py        # 평가 및 메트릭
├── scripts/                 # 실행 스크립트들
│   ├── train_sit_diffpath.py    # 모델 학습
│   └── evaluate_sit_diffpath.py # 모델 평가
├── examples/                # 사용 예시들
│   └── basic_usage.py       # 기본 사용법
├── configs/                 # 설정 파일들
│   ├── default.yaml         # 기본 설정
│   └── fast.yaml           # 빠른 테스트용
└── README.md               # 이 파일
```

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# 필요한 패키지 설치
pip install torch torchvision diffusers scikit-learn matplotlib tqdm pyyaml

# torchdiffeq (선택적, ODE solver 사용시)
pip install torchdiffeq
```

### 1.5. SiT 모델 설정

SiT-DiffPath는 `sit_adapter.py`를 통해 SiT 모델에 접근합니다:

**실제 SiT 모델 사용시:**
- `sit_adapter.py`가 SITOOD 루트에 있어야 함
- SiT 모델 파일과 체크포인트 필요
- `models`와 `train_utils` 모듈 필요

**데모/테스트용:**
- 실제 모델 없이도 FallbackSiTAdapter로 데모 실행 가능
- `fallback_on_error=True` 설정

```python
# 실제 모델 사용
sit_adapter = get_sit_adapter(fallback_on_error=False)

# 데모용 (실제 모델 없어도 됨)
sit_adapter = get_sit_adapter(fallback_on_error=True)
```

### 2. 기본 사용법

```python
import torch
from diffusers import AutoencoderKL
from sit_diffpath import SiTDiffPathOOD
from sit_diffpath.utils import get_sit_adapter

# 모델 로딩 (자동 폴백 포함)
sit_adapter = get_sit_adapter(
    cfg_scale=0.0,
    fallback_on_error=True  # 실제 모델 없으면 데모용 사용
)
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema")

# SiT-DiffPath 시스템 초기화
sit_diffpath = SiTDiffPathOOD(
    sit_adapter=sit_adapter,
    n_steps=50,
    use_enhanced=True
)

# ID 데이터로 학습
id_images = load_your_id_data()  # (N, 3, H, W)
sit_diffpath.fit(id_images, space="latent", vae=vae)

# OOD 점수 계산
test_images = load_your_test_data()
ood_scores = sit_diffpath.score(test_images, space="latent", vae=vae, method="enhanced")
```

### 3. 스크립트를 통한 사용

#### 모델 학습
```bash
python scripts/train_sit_diffpath.py \
    --id_data_dir /path/to/id/data \
    --output_dir ./results \
    --config configs/default.yaml \
    --batch_size 8
```

#### 모델 평가
```bash
python scripts/evaluate_sit_diffpath.py \
    --model_path ./results/sit_diffpath_model.pkl \
    --id_data_dir /path/to/id/test \
    --ood_data_dirs /path/to/ood1 /path/to/ood2 \
    --output_dir ./evaluation_results
```

## 📊 알고리즘 개요

### DiffPath 통계량

SiT-DiffPath는 velocity 기반 확산 경로에서 다음 통계량들을 추출합니다:

#### 기본 통계량 (12가지)
- **Velocity 관련 (6가지)**:
  - `v_sum`: velocity의 합
  - `v_sum_abs`: |velocity|의 합
  - `v_sum_sq`: velocity²의 합
  - `v_sum_sq_sqrt`: √(velocity²의 합)
  - `v_sum_cb`: velocity³의 합
  - `v_sum_cb_cbrt`: ∛(velocity³의 합)

- **변화율 관련 (6가지)**:
  - `dvs_dt`: dv/dt의 합
  - `dvs_dt_abs`: |dv/dt|의 합
  - `dvs_dt_sq`: (dv/dt)²의 합
  - `dvs_dt_sq_sqrt`: √((dv/dt)²의 합)  ← **핵심 1D 특성**
  - `dvs_dt_cb`: (dv/dt)³의 합
  - `dvs_dt_cb_cbrt`: ∛((dv/dt)³의 합)

#### 확장 통계량 (6가지)
- `weighted_v_sum`: 시간 가중 velocity 합
- `direction_consistency`: velocity 방향 일관성
- `avg_curvature`: 평균 경로 곡률
- `v_magnitude_range`: velocity 크기 범위
- `v_energy`: velocity 에너지 (시간 적분)
- `avg_acceleration`: 평균 가속도

### 모델링 방법

1. **1D KDE**: `dvs_dt_sq_sqrt` 단일 통계량으로 Kernel Density Estimation
2. **6D GMM**: 기본 6가지 통계량으로 Gaussian Mixture Model
3. **Enhanced GMM**: 기본 6가지 + 확장 6가지 통계량으로 GMM

## ⚙️ 설정 파일

### 기본 설정 (`configs/default.yaml`)
- 샘플링 스텝: 50
- 확장 통계량 활성화
- GMM 그리드 서치 적용

### 빠른 테스트 설정 (`configs/fast.yaml`)
- 샘플링 스텝: 20
- 확장 통계량 비활성화
- 간단한 GMM 설정

## 📈 성능 평가

시스템은 다음 메트릭들을 제공합니다:

- **AUROC**: Area Under ROC Curve
- **FPR95**: False Positive Rate at 95% True Positive Rate
- **AUPR-Out**: Average Precision for OOD detection
- **AUPR-In**: Average Precision for ID detection
- **Detection Error**: Minimum (FPR + FNR) / 2

Bootstrap 신뢰구간과 시각화도 자동으로 생성됩니다.

## 🔬 실험 예시

### CIFAR-10 vs SVHN 실험
```bash
# 1. CIFAR-10으로 모델 학습
python scripts/train_sit_diffpath.py \
    --id_data_dir ./data/cifar10 \
    --output_dir ./experiments/cifar10_model

# 2. SVHN에서 OOD 탐지 평가
python scripts/evaluate_sit_diffpath.py \
    --model_path ./experiments/cifar10_model/sit_diffpath_model.pkl \
    --id_data_dir ./data/cifar10_test \
    --ood_data_dirs ./data/svhn \
    --output_dir ./experiments/cifar10_vs_svhn
```

## ⚖️ 클래스별 균등 샘플링

SiT-DiffPath는 ImageNet 같은 다중 클래스 데이터셋에서 **클래스별 균등 샘플링**을 지원합니다:

### 샘플링 전략

1. **auto** (기본): 클래스 수에 따라 자동 선택
   - 1개 클래스: random
   - ≤10개 클래스: equal
   - ≤100개 클래스: proportional
   - >100개 클래스: weighted

2. **equal**: 모든 클래스에서 동일한 수 샘플링
3. **proportional**: 원본 비율 유지하며 샘플링
4. **weighted**: 적은 클래스에 더 많은 기회
5. **random**: 단순 무작위 샘플링

### 사용 예시

```bash
# 클래스별 균등 샘플링 (추천)
python scripts/train_sit_diffpath.py \
  --id_data_dir /path/to/imagenet \
  --max_samples 1000 \
  --sampling_strategy equal

# 원본 비율 유지
python scripts/train_sit_diffpath.py \
  --id_data_dir /path/to/imagenet \
  --max_samples 1000 \
  --sampling_strategy proportional
```

### 분석 정보

시스템이 자동으로 출력하는 정보:
- 클래스 수 및 분포 분석
- 샘플링 전/후 균형 상태
- 클래스별 최종 샘플 수

## 🐛 문제 해결

### 일반적인 문제들

1. **CUDA 메모리 부족**
   - `batch_size` 줄이기
   - `n_steps` 줄이기
   - `space="pixel"` 대신 `space="latent"` 사용

2. **느린 학습 속도**
   - `configs/fast.yaml` 사용
   - `use_enhanced=False` 설정
   - `max_samples` 제한

3. **낮은 성능**
   - `n_steps` 늘리기
   - `use_enhanced=True` 설정
   - GMM 하이퍼파라미터 조정

4. **클래스 불균형**
   - `sampling_strategy="equal"` 사용
   - `max_samples` 적절히 설정
   - 분석 정보 확인

## 📚 API 문서

### SiTDiffPathOOD 클래스

#### 초기화
```python
SiTDiffPathOOD(
    sit_adapter,           # SiTAdapter 인스턴스
    n_steps=50,           # 샘플링 스텝 수
    use_enhanced=True,    # 확장 통계량 사용
    integration_method="euler",  # 적분 방법
    device="auto"         # 디바이스
)
```

#### 주요 메서드
- `fit(id_train_images, ...)`: ID 데이터로 모델 학습
- `score(test_images, method="enhanced", ...)`: OOD 점수 계산
- `save_model(path)`: 모델 저장
- `load_model(path)`: 모델 로딩

## 🤝 기여하기

이 프로젝트에 기여하고 싶으시다면:

1. Fork 후 새 branch 생성
2. 변경사항 구현
3. 테스트 작성 및 실행
4. Pull Request 제출

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다.

## 📖 참고 문헌

- **DiffPath 논문**: "Out-of-Distribution Detection with a Single Unconditional Diffusion Model" (NeurIPS 2024)
- **SiT 논문**: "Scalable Interpolant Transformers"
- **SITOOD 시스템**: 본 프로젝트의 기반 시스템

## 📞 문의

- 이슈 리포팅: GitHub Issues
- 기술 질문: Discussions 탭 활용

---

**Happy OOD Detection with SiT-DiffPath! 🎉**