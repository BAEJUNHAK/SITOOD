# Quick Start: Fair Comparison

현재 sit_diffpath_v2 실험과 diffpath-1을 공정하게 비교하는 빠른 시작 가이드

---

## 🚀 빠른 실행 (5분 안에 시작)

### Step 1: 코드 패치 적용

```bash
# diffpath-1 코드에 max_samples 지원 추가
cd /path/to/sitood
python scripts/patch_diffpath1_for_fair_comparison.py
```

### Step 2: ImageNet DDPM 모델 다운로드

```bash
cd diffpath-1
wget https://openaipublic.blob.core.windows.net/diffusion/march-2021/imagenet64_uncond_100M_1500K.pt
```

### Step 3: 실험 실행

```bash
# 전체 실험 실행 (Scenario 1, 2, 3 모두)
bash scripts/run_fair_comparison.sh all

# 또는 개별 실행
bash scripts/run_fair_comparison.sh 1  # Scenario 1만
bash scripts/run_fair_comparison.sh 2  # Scenario 2만
bash scripts/run_fair_comparison.sh 3  # Scenario 3만
```

### Step 4: 결과 확인

```bash
# 비교 리포트 생성
bash scripts/run_fair_comparison.sh compare

# 결과 확인
cat ./runs/fair_comparison/comparison_report.md
```

---

## 📋 현재 설정과의 매칭

### 당신의 sit_diffpath_v2 설정
```bash
--n_steps 15
--use_geometric True
--use_divergence True
--max_samples 2000
--batch_size 16
```

### 매칭되는 diffpath-1 설정
```bash
--n_ddim_steps 15      # ← sit_v2의 n_steps와 동일
--max_samples 2000     # ← 동일한 샘플 수
--batch_size 16        # ← 동일한 배치 크기
```

---

## 🎯 3가지 비교 시나리오

### Scenario 1: 공정한 기본 비교
- **sit_v2**: Phase 1만 (기본 통계)
- **diffpath-1**: 6D features
- **목적**: 순수한 통계량 효과 비교

### Scenario 2: 최대 성능 비교
- **sit_v2**: Phase 1 + Phase 2 + Divergence (현재 실험)
- **diffpath-1**: 6D features (동일)
- **목적**: 각 방법의 최대 성능 비교

### Scenario 3: 일반화 성능
- 다중 OOD 데이터셋 (CIFAR-100, SVHN)
- **목적**: 일반화 능력 평가

---

## 📊 예상 결과

실험이 완료되면 다음과 같은 리포트가 생성됩니다:

```markdown
# Fair Comparison Results
## sit_diffpath_v2 vs diffpath-1

## Scenario 1: Baseline Comparison

| Method | AUROC | FPR95 | Time (s) |
|--------|-------|-------|----------|
| SiT-DiffPath v2 | 0.XXX | 0.XXX | X.XX |
| DiffPath-1 | 0.XXX | - | - |

**Δ AUROC**: +0.XXX (✅ SiT-v2)

## Scenario 2: Full Capability

| Method | AUROC | FPR95 | Time (s) |
|--------|-------|-------|----------|
| SiT-DiffPath v2 | 0.XXX | 0.XXX | X.XX |
| DiffPath-1 | 0.XXX | - | - |

**Δ AUROC**: +0.XXX (✅ SiT-v2)
```

---

## ⚠️ 중요 체크리스트

실험 전 확인:
- [ ] ImageNet DDPM 모델 다운로드 완료 (imagenet64_uncond_100M_1500K.pt)
- [ ] 데이터 경로 확인 (CIFAR-10, CIFAR-100, SVHN)
- [ ] GPU 메모리 충분 (최소 8GB)
- [ ] `scripts/run_fair_comparison.sh`의 경로 수정

실험 후 확인:
- [ ] 각 시나리오의 결과 파일 생성 확인
- [ ] AUROC 값이 0.5~1.0 범위인지 확인
- [ ] 추론 시간이 합리적인지 확인 (이미지당 0.5초 이내)

---

## 🔧 문제 해결

### 문제 1: "max_samples 파라미터를 찾을 수 없음"
```bash
# 패치가 제대로 적용되지 않음
python scripts/patch_diffpath1_for_fair_comparison.py
```

### 문제 2: "ImageNet 모델을 찾을 수 없음"
```bash
# run_fair_comparison.sh에서 경로 수정
# Line 23: IMAGENET_MODEL_PATH="/correct/path/to/imagenet64_uncond_100M_1500K.pt"
```

### 문제 3: GPU 메모리 부족
```bash
# batch_size 줄이기
# run_fair_comparison.sh의 BATCH_SIZE=16 → BATCH_SIZE=8
```

### 문제 4: 데이터 경로 오류
```bash
# run_fair_comparison.sh에서 데이터 경로 확인
# Lines 15-18: DATA_ROOT="/correct/path/to/data"
```

---

## 📈 추가 분석 (선택사항)

### Phase 2 효과 분석
```bash
# sit_diffpath_v2에서 Phase 2 효과만 확인
python SITOOD/sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
  --model_path "./runs/sit_diffpath_v2_with_divergence_cifar10/sit_diffpath_v2_model.pkl" \
  --id_data_dir "${CIFAR10_TEST}" \
  --ood_data_dirs "${CIFAR100_TEST}" \
  --output_dir "./runs/phase2_analysis" \
  --analyze_features True  # Phase별 기여도 분석
```

### 계산 시간 프로파일링
```python
import time

# sit_v2
start = time.time()
scores_sit_v2 = sit_v2_detector.score(test_data)
time_sit_v2 = time.time() - start

# diffpath-1
start = time.time()
scores_dp1 = dp1_detector.score(test_data)
time_dp1 = time.time() - start

print(f"SiT-v2: {time_sit_v2:.2f}s ({time_sit_v2/len(test_data)*1000:.1f}ms/img)")
print(f"DP-1:   {time_dp1:.2f}s ({time_dp1/len(test_data)*1000:.1f}ms/img)")
```

---

## 📚 참고 문서

- **전체 실험 설계**: `FAIR_COMPARISON_EXPERIMENTAL_DESIGN.md`
- **매칭된 실험 설정**: `FAIR_COMPARISON_MATCHED_EXPERIMENTS.md`
- **sit_diffpath_v2 문서**: `SITOOD/sit_diffpath_v2/README.md`
- **diffpath-1 문서**: `diffpath-1/README.md`

---

## 🎓 결과 해석 가이드

### Case 1: SiT-v2 >> DiffPath-1 (Δ AUROC > 0.05)
**의미**: SiT의 기하학적 접근이 명확히 우수
**행동**: SiT 기반 방법론 채택 권장

### Case 2: SiT-v2 ≈ DiffPath-1 (|Δ AUROC| < 0.02)
**의미**: 두 방법이 비슷한 성능
**행동**:
- 계산 효율성 비교 (추론 시간)
- 구현 복잡도 고려
- 확장성 평가 (다른 데이터셋)

### Case 3: SiT-v2 < DiffPath-1 (Δ AUROC < -0.02)
**의미**: DDPM 노이즈 통계가 더 효과적
**행동**:
- Phase 2 features 재검토
- Hyperparameter 튜닝
- 다른 OOD 데이터셋 테스트

---

## 💬 질문 및 지원

문제가 발생하면:
1. 체크리스트 확인
2. 문제 해결 섹션 참고
3. GitHub Issues 또는 이메일로 문의

**Happy Experimenting! 🚀**
