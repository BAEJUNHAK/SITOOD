# Fair Comparison Experimental Design
## SiT-DiffPath v2 vs DiffPath-1

**작성일**: 2025-10-07
**목적**: 두 OOD 탐지 방법론의 공정하고 과학적인 비교

---

## 📌 Executive Summary

본 문서는 **sit_diffpath_v2** (SiT 기반)와 **diffpath-1** (DDPM 기반) 두 OOD 탐지 방법을 공정하게 비교하기 위한 실험 설계를 제시합니다.

### 핵심 원칙
1. ✅ **동일한 데이터 분할**: 완전히 동일한 train/val/test split 사용
2. ✅ **통제된 하이퍼파라미터**: 공정한 튜닝 기회 제공
3. ✅ **다중 평가 지표**: AUROC, FPR95, AUPR, Inference Time
4. ✅ **통계적 유의성 검증**: Paired t-test, bootstrap confidence intervals
5. ✅ **재현 가능성**: Random seed 고정 및 상세 로깅

---

## 🎯 실험 목적 및 가설

### 주요 연구 질문 (RQ)

**RQ1**: SiT 기반 기하학적 통계가 DDPM 기반 노이즈 통계보다 OOD 탐지 성능이 우수한가?

**RQ2**: Phase 2 geometric features (L, η, κ̄)의 추가가 통계적으로 유의미한 성능 향상을 가져오는가?

**RQ3**: 계산 비용 대비 성능(efficiency) 측면에서 어느 방법이 더 실용적인가?

### 귀무가설 (H0)
> 동일한 조건에서 sit_diffpath_v2와 diffpath-1의 AUROC 평균 차이는 통계적으로 유의하지 않다 (p > 0.05).

---

## 🔬 실험 설계 Overview

### 3가지 실험 시나리오

| 시나리오 | 목적 | sit_diffpath_v2 설정 | diffpath-1 설정 | 비교 초점 |
|---------|------|---------------------|----------------|----------|
| **Scenario A** | 공정한 기본 비교 | Phase 1 only (4D) | 6D features | 통계량 효과 |
| **Scenario B** | Full capability | Phase 1+2 + Ensemble | 6D + Grid Search | 최대 성능 |
| **Scenario C** | 효율성 비교 | Fixed time budget | Fixed time budget | 실용성 |

---

## 📊 Scenario A: 공정한 기본 비교

### 목적
순수하게 **통계량의 효과**를 비교하기 위해 feature dimension과 classifier를 통일

### 실험 설정

#### sit_diffpath_v2 설정
```python
sit_v2_config = {
    'n_steps': 10,                    # ← diffpath-1과 동일
    'integration_method': 'heun',
    'use_geometric': False,           # Phase 1만 사용
    'use_divergence': False,
    'features': [
        'S1_speed_sum',
        'S1_speed_std',
        'S2_curv_sum',
        'S2_curv_std'
    ],  # 4D features
    'classifier': 'GMM',
    'gmm_params': {
        'n_components': [50, 100],
        'covariance_type': ['full', 'tied', 'diag', 'spherical'],
        'max_iter': 200
    }
}
```

#### diffpath-1 설정
```python
diffpath1_config = {
    'n_ddim_steps': 10,               # ← sit_v2와 동일
    'features': [
        'eps_sum',
        'eps_sq',
        'deps_dt',
        'deps_dt_sq'
    ],  # 4D features (6D에서 축소)
    'classifier': 'GMM',
    'gmm_params': {
        'n_components': [50, 100],
        'covariance_type': ['full', 'tied', 'diag', 'spherical'],
        'max_iter': 200
    }
}
```

### 통제 변수
- ✅ Feature dimension: **4D (both)**
- ✅ Classifier: **GMM with Grid Search**
- ✅ Sampling steps: **10 steps**
- ✅ Train/Val/Test split: **5000/1000/10000 (ID) vs 10000 (OOD)**

### 평가 프로토콜
```python
# Pseudo-code
for seed in [42, 43, 44, 45, 46]:  # 5 different random seeds
    set_random_seed(seed)

    # 데이터 분할 (동일한 split 사용)
    train_data, val_data, test_data = load_and_split(
        dataset='cifar10',
        train_size=5000,
        val_size=1000,
        test_size=10000,
        seed=seed
    )

    # 두 방법 모두 동일한 데이터로 학습
    sit_v2_detector.fit(train_data, val_data)
    diffpath1_detector.fit(train_data, val_data)

    # 평가
    for ood_dataset in ['svhn', 'cifar100', 'dtd', 'places365']:
        ood_data = load_ood_data(ood_dataset, size=10000, seed=seed)

        # 스코어 계산
        scores_sit_v2 = sit_v2_detector.score(test_data, ood_data)
        scores_dp1 = diffpath1_detector.score(test_data, ood_data)

        # 메트릭 계산
        auroc_sit_v2 = compute_auroc(scores_sit_v2)
        auroc_dp1 = compute_auroc(scores_dp1)

        fpr95_sit_v2 = compute_fpr95(scores_sit_v2)
        fpr95_dp1 = compute_fpr95(scores_dp1)

        # 추론 시간 측정
        time_sit_v2 = measure_inference_time(sit_v2_detector, test_data)
        time_dp1 = measure_inference_time(diffpath1_detector, test_data)

        # 결과 저장
        results.append({
            'seed': seed,
            'ood_dataset': ood_dataset,
            'sit_v2_auroc': auroc_sit_v2,
            'dp1_auroc': auroc_dp1,
            'sit_v2_fpr95': fpr95_sit_v2,
            'dp1_fpr95': fpr95_dp1,
            'sit_v2_time': time_sit_v2,
            'dp1_time': time_dp1
        })
```

### 통계적 검증
```python
from scipy.stats import ttest_rel

# Paired t-test (각 OOD 데이터셋별)
for ood in ['svhn', 'cifar100', 'dtd', 'places365']:
    sit_v2_aurocs = results[results['ood_dataset'] == ood]['sit_v2_auroc']
    dp1_aurocs = results[results['ood_dataset'] == ood]['dp1_auroc']

    t_stat, p_value = ttest_rel(sit_v2_aurocs, dp1_aurocs)

    print(f"{ood}:")
    print(f"  SiT-v2: {sit_v2_aurocs.mean():.3f} ± {sit_v2_aurocs.std():.3f}")
    print(f"  DP-1:   {dp1_aurocs.mean():.3f} ± {dp1_aurocs.std():.3f}")
    print(f"  Δ AUROC: {(sit_v2_aurocs - dp1_aurocs).mean():.3f}")
    print(f"  p-value: {p_value:.4f} {'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'n.s.'}")
```

---

## 🚀 Scenario B: Full Capability 비교

### 목적
각 방법의 **최대 성능**을 비교 (실전 배포 시 예상 성능)

### 실험 설정

#### sit_diffpath_v2 설정 (Full Power)
```python
sit_v2_full_config = {
    'n_steps': 20,                    # Phase 2를 위해 증가
    'integration_method': 'heun',
    'use_geometric': True,            # ← Phase 2 활성화
    'use_divergence': False,          # (계산 비용 고려하여 비활성)
    'ensemble_method': 'auto_weighted',  # ← Mutual info 기반 가중치 학습
    'ensemble_weights': {
        'kde_1d': 0.3,
        'gmm_basic': 0.3,
        'gmm_hybrid': 0.4
    }
}
```

#### diffpath-1 설정 (Full Power)
```python
diffpath1_full_config = {
    'n_ddim_steps': 20,               # sit_v2와 동일하게 증가
    'features': 'all_6d',             # 전체 6D 사용
    'gmm_params': {
        'n_components': [50, 100, 150],  # ← 탐색 범위 확장
        'covariance_type': ['full', 'tied', 'diag', 'spherical'],
        'max_iter': 300
    },
    'grid_search_cv': 10              # 10-fold CV
}
```

### 평가 프로토콜
- Scenario A와 동일한 데이터 분할 사용
- 5개 random seed로 반복
- 동일한 통계적 검증 적용

### 예상 결과 해석

| 결과 | 해석 |
|-----|------|
| sit_v2 > dp1 (p < 0.05) | Phase 2 geometric features가 유의미한 향상 제공 |
| sit_v2 ≈ dp1 (p > 0.05) | 기본 통계량만으로 충분, geometric features 불필요 |
| sit_v2 < dp1 (p < 0.05) | DDPM 노이즈 통계가 더 효과적 |

---

## ⚡ Scenario C: 효율성 비교 (Computational Budget)

### 목적
동일한 **계산 시간**을 부여했을 때 최대 성능 비교

### 실험 설정

#### Time Budget: 고정된 wall-clock time
```python
TIME_BUDGET_PER_IMAGE = 0.5  # seconds (예시)

# sit_diffpath_v2: n_steps 조절
for n_steps in [5, 10, 20, 50]:
    avg_time = measure_time(sit_v2, n_steps, sample_data)
    if avg_time <= TIME_BUDGET_PER_IMAGE:
        sit_v2_optimal_steps = n_steps
    else:
        break

# diffpath-1: n_ddim_steps 조절
for n_steps in [5, 10, 20, 50]:
    avg_time = measure_time(diffpath1, n_steps, sample_data)
    if avg_time <= TIME_BUDGET_PER_IMAGE:
        dp1_optimal_steps = n_steps
    else:
        break

print(f"Optimal steps under budget:")
print(f"  sit_v2: {sit_v2_optimal_steps} steps")
print(f"  dp1: {dp1_optimal_steps} steps")
```

### 평가 지표
- **AUROC per second**: `AUROC / inference_time`
- **Efficiency ratio**: `(AUROC_A - AUROC_B) / (Time_A - Time_B)`

---

## 📋 데이터셋 구성

### In-Distribution (ID)
- **Dataset**: CIFAR-10
- **Train**: 5,000 images (from train split)
- **Validation**: 1,000 images (from train split)
- **Test**: 10,000 images (official test split)

### Out-of-Distribution (OOD)

| Dataset | Description | Size | Difficulty |
|---------|-------------|------|------------|
| **SVHN** | Street View House Numbers | 26,032 | Easy |
| **CIFAR-100** | Semantic shift | 10,000 | Medium |
| **DTD** | Describable Textures | 1,880 | Hard |
| **Places365** | Scene images (resized) | 10,000 | Hard |

### 데이터 로딩 코드
```python
import torch
from torchvision import datasets, transforms

def load_data_splits(seed=42):
    """공정한 비교를 위한 데이터 분할"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # CIFAR-10 로드
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    cifar10_train = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    # Train/Val split (5000/1000)
    train_indices = torch.randperm(len(cifar10_train))[:5000]
    val_indices = torch.randperm(len(cifar10_train))[5000:6000]

    train_subset = torch.utils.data.Subset(cifar10_train, train_indices)
    val_subset = torch.utils.data.Subset(cifar10_train, val_indices)

    # Test split (official)
    cifar10_test = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    # OOD datasets
    svhn_test = datasets.SVHN(
        root='./data',
        split='test',
        download=True,
        transform=transform
    )

    cifar100_test = datasets.CIFAR100(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    return {
        'id_train': train_subset,
        'id_val': val_subset,
        'id_test': cifar10_test,
        'ood_svhn': svhn_test,
        'ood_cifar100': cifar100_test
    }
```

---

## 📈 평가 메트릭 및 통계 분석

### 주요 메트릭

#### 1. AUROC (Area Under ROC Curve)
```python
from sklearn.metrics import roc_auc_score

def compute_auroc(id_scores, ood_scores):
    """
    Higher ID scores = more in-distribution
    """
    y_true = np.concatenate([
        np.ones(len(id_scores)),   # ID = 1
        np.zeros(len(ood_scores))  # OOD = 0
    ])
    y_score = np.concatenate([id_scores, ood_scores])
    return roc_auc_score(y_true, y_score)
```

#### 2. FPR95 (False Positive Rate at 95% TPR)
```python
def compute_fpr95(id_scores, ood_scores):
    """
    FPR when TPR = 95%
    Lower is better
    """
    from sklearn.metrics import roc_curve

    y_true = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    idx = np.argmin(np.abs(tpr - 0.95))
    return fpr[idx]
```

#### 3. AUPR (Area Under Precision-Recall Curve)
```python
from sklearn.metrics import average_precision_score

def compute_aupr(id_scores, ood_scores):
    y_true = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])
    return average_precision_score(y_true, y_score)
```

### 통계적 유의성 검증

#### Paired t-test
```python
from scipy.stats import ttest_rel

def statistical_test(results_df, method_a='sit_v2', method_b='dp1'):
    """
    Paired t-test for each OOD dataset
    """
    summary = []

    for ood in results_df['ood_dataset'].unique():
        subset = results_df[results_df['ood_dataset'] == ood]

        scores_a = subset[f'{method_a}_auroc'].values
        scores_b = subset[f'{method_b}_auroc'].values

        t_stat, p_value = ttest_rel(scores_a, scores_b)
        mean_diff = (scores_a - scores_b).mean()

        summary.append({
            'ood_dataset': ood,
            'mean_diff': mean_diff,
            't_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        })

    return pd.DataFrame(summary)
```

#### Bootstrap Confidence Intervals
```python
from scipy.stats import bootstrap

def bootstrap_ci(scores, n_bootstrap=1000, ci=0.95):
    """
    Bootstrap 95% confidence interval
    """
    rng = np.random.default_rng(42)
    res = bootstrap(
        (scores,),
        np.mean,
        n_resamples=n_bootstrap,
        confidence_level=ci,
        random_state=rng
    )
    return res.confidence_interval
```

---

## 🛠️ 구현 가이드라인

### Step 1: 환경 설정
```bash
# 공통 환경
conda create -n ood_comparison python=3.8
conda activate ood_comparison

# sit_diffpath_v2 의존성
pip install torch torchvision numpy scipy scikit-learn

# diffpath-1 의존성
cd diffpath-1
pip install -r requirements.txt
```

### Step 2: 실험 실행 스크립트

#### `run_scenario_a.py`
```python
"""
Scenario A: Fair baseline comparison
"""
import numpy as np
import torch
from experiment_utils import load_data_splits, save_results

# 설정
CONFIG = {
    'scenario': 'A',
    'seeds': [42, 43, 44, 45, 46],
    'ood_datasets': ['svhn', 'cifar100', 'dtd', 'places365'],
    'n_steps': 10,
    'feature_dim': 4
}

def main():
    results = []

    for seed in CONFIG['seeds']:
        print(f"\n=== Running with seed {seed} ===")

        # 데이터 로드
        data = load_data_splits(seed=seed)

        # sit_diffpath_v2 초기화 (Phase 1 only)
        from sit_diffpath_v2 import SiTDiffPathV2
        sit_v2_detector = SiTDiffPathV2(
            sit_adapter=load_sit_adapter(),
            n_steps=10,
            use_geometric=False,  # Phase 1 only
            use_divergence=False
        )

        # diffpath-1 초기화
        from diffpath1.eval_4d import DiffPath4D
        dp1_detector = DiffPath4D(
            model=load_ddpm_model(),
            n_ddim_steps=10,
            feature_dim=4
        )

        # 학습
        print("Training detectors...")
        sit_v2_detector.fit(data['id_train'], data['id_val'])
        dp1_detector.fit(data['id_train'], data['id_val'])

        # 평가
        for ood_name in CONFIG['ood_datasets']:
            print(f"Evaluating on {ood_name}...")

            ood_data = data[f'ood_{ood_name}']

            # 스코어 계산
            id_scores_sit = sit_v2_detector.score(data['id_test'])
            ood_scores_sit = sit_v2_detector.score(ood_data)

            id_scores_dp1 = dp1_detector.score(data['id_test'])
            ood_scores_dp1 = dp1_detector.score(ood_data)

            # 메트릭
            result = {
                'seed': seed,
                'ood_dataset': ood_name,
                'sit_v2_auroc': compute_auroc(id_scores_sit, ood_scores_sit),
                'dp1_auroc': compute_auroc(id_scores_dp1, ood_scores_dp1),
                'sit_v2_fpr95': compute_fpr95(id_scores_sit, ood_scores_sit),
                'dp1_fpr95': compute_fpr95(id_scores_dp1, ood_scores_dp1),
            }

            results.append(result)
            print(f"  SiT-v2 AUROC: {result['sit_v2_auroc']:.4f}")
            print(f"  DP-1 AUROC:   {result['dp1_auroc']:.4f}")

    # 결과 저장
    save_results(results, 'scenario_a_results.csv')

    # 통계 분석
    perform_statistical_analysis(results)

if __name__ == '__main__':
    main()
```

### Step 3: 결과 분석 및 시각화

#### `analyze_results.py`
```python
"""
결과 분석 및 시각화
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_rel

def analyze_scenario_a():
    # 결과 로드
    df = pd.read_csv('scenario_a_results.csv')

    # 1. Summary statistics
    print("=== Summary Statistics ===")
    summary = df.groupby('ood_dataset').agg({
        'sit_v2_auroc': ['mean', 'std'],
        'dp1_auroc': ['mean', 'std']
    })
    print(summary)

    # 2. Paired t-test
    print("\n=== Statistical Significance Tests ===")
    for ood in df['ood_dataset'].unique():
        subset = df[df['ood_dataset'] == ood]

        t_stat, p_value = ttest_rel(
            subset['sit_v2_auroc'],
            subset['dp1_auroc']
        )

        mean_diff = (subset['sit_v2_auroc'] - subset['dp1_auroc']).mean()

        print(f"\n{ood}:")
        print(f"  Mean difference: {mean_diff:.4f}")
        print(f"  t-statistic: {t_stat:.4f}")
        print(f"  p-value: {p_value:.4f}")

        if p_value < 0.05:
            winner = "SiT-v2" if mean_diff > 0 else "DP-1"
            print(f"  ✓ {winner} is significantly better (p < 0.05)")
        else:
            print(f"  ✗ No significant difference (p >= 0.05)")

    # 3. 시각화
    plot_comparison(df)

def plot_comparison(df):
    """비교 시각화"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: AUROC comparison
    df_melted = df.melt(
        id_vars=['ood_dataset', 'seed'],
        value_vars=['sit_v2_auroc', 'dp1_auroc'],
        var_name='method',
        value_name='auroc'
    )

    sns.boxplot(
        data=df_melted,
        x='ood_dataset',
        y='auroc',
        hue='method',
        ax=axes[0]
    )
    axes[0].set_title('AUROC Comparison (Scenario A)')
    axes[0].set_ylabel('AUROC')
    axes[0].axhline(y=0.5, color='red', linestyle='--', alpha=0.3)

    # Plot 2: Difference plot
    for ood in df['ood_dataset'].unique():
        subset = df[df['ood_dataset'] == ood]
        diff = subset['sit_v2_auroc'] - subset['dp1_auroc']

        axes[1].scatter(
            [ood] * len(diff),
            diff,
            alpha=0.6,
            s=100
        )
        axes[1].errorbar(
            ood,
            diff.mean(),
            yerr=diff.std(),
            fmt='D',
            color='red',
            markersize=10,
            capsize=5
        )

    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=2)
    axes[1].set_title('AUROC Difference (SiT-v2 - DP-1)')
    axes[1].set_ylabel('Δ AUROC')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('scenario_a_comparison.png', dpi=300)
    print("\nPlot saved to 'scenario_a_comparison.png'")

if __name__ == '__main__':
    analyze_scenario_a()
```

---

## 📊 결과 보고 템플릿

### Table 1: Main Results (Scenario A)

| OOD Dataset | SiT-DiffPath v2 | DiffPath-1 | Δ AUROC | p-value | Significant |
|-------------|-----------------|------------|---------|---------|-------------|
| SVHN        | 0.XXX ± 0.XXX   | 0.XXX ± 0.XXX | +0.XXX | 0.XXX | ✓ / ✗ |
| CIFAR-100   | 0.XXX ± 0.XXX   | 0.XXX ± 0.XXX | +0.XXX | 0.XXX | ✓ / ✗ |
| DTD         | 0.XXX ± 0.XXX   | 0.XXX ± 0.XXX | +0.XXX | 0.XXX | ✓ / ✗ |
| Places365   | 0.XXX ± 0.XXX   | 0.XXX ± 0.XXX | +0.XXX | 0.XXX | ✓ / ✗ |
| **Average** | 0.XXX ± 0.XXX   | 0.XXX ± 0.XXX | +0.XXX | 0.XXX | ✓ / ✗ |

*Note: Values are mean ± std across 5 random seeds. Significance at α = 0.05.*

### Table 2: Computational Efficiency (Scenario C)

| Method | AUROC | Time (s/img) | AUROC/Time | Memory (GB) |
|--------|-------|--------------|------------|-------------|
| SiT-DiffPath v2 | 0.XXX | 0.XXX | 0.XXX | X.XX |
| DiffPath-1      | 0.XXX | 0.XXX | 0.XXX | X.XX |

---

## ✅ Checklist for Fair Comparison

### 실험 전
- [ ] Random seeds 고정 (42, 43, 44, 45, 46)
- [ ] 동일한 데이터 분할 생성 및 저장
- [ ] 환경 의존성 확인 (PyTorch version, CUDA version)
- [ ] Baseline 재현 성능 확인 (논문 보고 값과 비교)

### 실험 중
- [ ] 각 실험마다 로그 저장 (config, timestamp, results)
- [ ] 추론 시간 측정 (GPU warmup 후 평균)
- [ ] 중간 결과 체크포인트 저장
- [ ] GPU 메모리 사용량 모니터링

### 실험 후
- [ ] 통계적 유의성 검증 (paired t-test)
- [ ] Confidence intervals 계산 (bootstrap)
- [ ] Ablation study (각 구성 요소 효과)
- [ ] 재현 가능성 검증 (동일 seed로 재실행)

---

## 🎓 Expected Contributions

이 실험 설계를 통해 다음을 명확히 할 수 있습니다:

1. **방법론적 우위**: 어느 접근법(SiT vs DDPM)이 OOD 탐지에 더 효과적인가?
2. **Feature 효과**: Geometric features (L, η, κ̄)의 실제 기여도는?
3. **실용성**: 계산 비용 대비 성능 향상이 정당화되는가?
4. **일반화 능력**: 다양한 OOD 시나리오에서의 강건성은?

---

## 📚 References

1. Heng et al., "Out-of-Distribution Detection with a Single Unconditional Diffusion Model", NeurIPS 2024
2. Peebles & Xie, "Scalable Diffusion Models with Transformers (DiT)", ICCV 2023
3. Song et al., "Denoising Diffusion Implicit Models (DDIM)", ICLR 2021

---

## 📧 Contact

실험 진행 중 질문이나 이슈가 있으면 GitHub Issues에 남겨주세요.

**Last Updated**: 2025-10-07
