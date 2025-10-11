# 🚀 Enhanced OOD Detection System 사용 가이드

SiT/DiT 기반 OOD 탐지 시스템의 강화된 기능들을 소개합니다.

## 🆕 새로운 기능들

### 1. **Concat Aggregation**

- **기존**: 블록과 시간별 피처를 평균으로 집계 → 정보 손실
- **개선**: 연결(concat) 후 PCA로 차원 축소 → 다양성 보존
- **차원 예시**: D=1024, blocks={-4,-2}, t={0.35,0.55} → 4096 → PCA(256)

### 2. **KNN Scorer**

- Mahalanobis가 가우시안 가정에 의존할 때의 보완
- k-nearest neighbor 거리 기반 OOD 점수
- 비모수적 밀도 추정으로 경험적 분포에 적응

### 3. **Redesigned GMM**

- ⚠️ **중요**: GMM을 완전히 재설계했습니다
- **공간 일관성**: Mahalanobis와 동일한 PCA 공간에서 작동
- **전처리 일관성**: 동일한 L2 정규화 적용
- **다중 모드**: 가우시안 단일 모드를 다중 모드로 확장

### 4. **Ledoit-Wolf Covariance Shrinkage**

- 샘플 수가 적을 때 공분산 행렬 안정화
- ID tail 억제로 FPR 개선

### 5. **EVT/GPD Threshold**

- Extreme Value Theory 기반 임계값 설정
- 작은 표본에서 quantile보다 안정적

### 6. **Enhanced Ensemble**

- 🔄 **공통 PCA 공간**: 모든 스코어러가 동일한 공간에서 작동
- Mahalanobis + GMM + KNN 다중 앙상블
- rank/zscore/simple 방법 지원
- 유연한 가중치 설정

### 7. **Reproducibility Features**

- 샘플별 고정 noise 옵션
- 재현 가능한 실험 설정

## 📋 사용 예시

### Step 1: 모델 학습 (concat + 모든 기능)

```bash
# 최고 성능 설정 - concat aggregation + 모든 스코어러
python fit_id_stats.py \
    --save-dir ./artifacts_enhanced \
    --agg concat \
    --blocks "-4,-2" \
    --t-list "0.35,0.55" \
    --pca-dim 256 \
    --lambda-reg 1e-3 \
    --use-ledoit-wolf \
    --use-gmm \
    --gmm-k 10 \
    --use-knn \
    --knn-k 20 \
    --per-sample-noise \
    --max-samples 2000
```

### Step 2: 평가 (앙상블 + EVT)

```bash
# 앙상블 평가 - 모든 모델 + EVT 임계값
python score_split_enhanced.py \
    --artifacts ./artifacts_enhanced \
    --ensemble \
    --ensemble-method rank \
    --weights "maha:0.4,gmm:0.3,knn:0.3" \
    --use-evt \
    --evt-tail-fraction 0.1 \
    --target-fpr 0.05
```

### Step 3: 기본 설정 (간단히 시작)

```bash
# 기본 concat만 적용
python fit_id_stats.py \
    --save-dir ./artifacts_concat \
    --agg concat \
    --blocks "-4,-2" \
    --t-list "0.35,0.55"

# 기본 평가
python score_split_enhanced.py \
    --artifacts ./artifacts_concat
```

## 🔍 성능 비교 가이드

### 실험 Matrix

| Aggregation | Scorers      | Threshold | Expected Performance |
| ----------- | ------------ | --------- | -------------------- |
| mean        | Mahalanobis  | quantile  | 기준 성능            |
| concat      | Mahalanobis  | quantile  | +2~5% AUROC          |
| concat      | Maha+GMM     | quantile  | +3~7% AUROC          |
| concat      | Maha+GMM+KNN | EVT       | +5~10% AUROC         |

### 하이퍼파라미터 튜닝

1. **PCA 차원**: 128, 256, 512 시도
2. **정칙화**: λ = 1e-4, 1e-3, 1e-2 탐색
3. **블록 조합**: {-4,-2}, {-6,-4,-2}, {-8,-4} 비교
4. **시간 점**: {0.35,0.55}, {0.25,0.35,0.55,0.75} 비교

## 🎯 추천 설정

### Near-OOD (어려운 케이스)

```bash
# 모든 기능 활용 + 높은 차원
--agg concat --pca-dim 512 --use-ledoit-wolf \
--use-gmm --use-knn --ensemble --ensemble-method rank \
--blocks "-6,-4,-2" --t-list "0.25,0.35,0.55,0.75"
```

### Far-OOD (쉬운 케이스)

```bash
# 기본 concat으로 충분
--agg concat --blocks "-4,-2" --t-list "0.35,0.55"
```

### 빠른 실험

```bash
# 최소 설정
--agg concat --max-samples 500 --batch-size 64
```

## 📊 결과 해석

### 출력 예시

```
[RESULTS] 성능 지표:
[RESULTS] - AUROC: 0.8756
[RESULTS] - AUPR-Out: 0.8234
[RESULTS] - FPR95: 0.2145

[DETAILS] 개별 모델 성능:
[DETAILS] MAHA - AUROC: 0.8456, FPR95: 0.2567
[DETAILS] GMM - AUROC: 0.8234, FPR95: 0.2890
[DETAILS] KNN - AUROC: 0.8567, FPR95: 0.2345
[DETAILS] Ensemble (rank) - AUROC: 0.8756, FPR95: 0.2145

[CONFIG] - Aggregation: concat
[CONFIG] - 블록: (-4, -2)
[CONFIG] - 시간 t: (0.35, 0.55)
[CONFIG] - 임계값 방법: EVT/GPD (tail: 0.1)
```

### 성능 개선 지표

- **AUROC > 0.85**: 우수
- **FPR95 < 0.3**: 실용적
- **앙상블 > 개별**: 잘 작동하는 시스템

## ⚠️ 주의사항

1. **메모리**: concat 시 피처 차원이 4-8배 증가
2. **시간**: KNN은 추론 시 k-neighbor 검색 필요
3. **데이터**: ID 샘플 1000개 이상 권장 (EVT 안정성)
4. **재현성**: 동일한 seed와 데이터 순서 유지

## 🔧 트러블슈팅

### OOM 에러

```bash
--pca-dim 128 --batch-size 16 --max-samples 1000
```

### EVT 실패

```bash
# quantile로 폴백됨 - 정상
[WARNING] GPD 피팅 실패: ... quantile로 폴백.
```

### 성능 저하

- 데이터 품질 확인
- 블록/시간 조합 변경
- 앙상블 가중치 조정

---

**🎉 성공적인 실험을 위해서는 작은 설정부터 시작해서 점진적으로 확장하는 것을 추천합니다!**
