# Fair Comparison: Matched Experiments
## sit_diffpath_v2 vs diffpath-1 (실제 실험 기반)

**작성일**: 2025-10-07
**기준 실험**: 이미 실행된 sit_diffpath_v2 실험 설정

---

## 📋 현재 sit_diffpath_v2 실험 설정

### Training
```bash
python sit_diffpath_v2/scripts/train_sit_diffpath_v2.py \
  --id_data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10/train" \
  --output_dir "./runs/sit_diffpath_v2_with_divergence_cifar10" \
  --batch_size 16 \
  --n_steps 15 \
  --use_geometric True \
  --use_divergence True \
  --divergence_n_probes 2 \
  --max_samples 2000
```

### Evaluation
```bash
python sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
  --model_path "./runs/sit_diffpath_v2_with_divergence_cifar10/sit_diffpath_v2_model.pkl" \
  --id_data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10/test" \
  --ood_data_dirs "/content/drive/MyDrive/PIL개인연구/data/cifar100/test" \
  --sampling_strategy equal \
  --output_dir "./runs/evaluation_v2_balanced_with_divergence_cifar100" \
  --batch_size 16 \
  --max_samples 2000
```

### 핵심 파라미터
- **n_steps**: 15
- **max_samples (train)**: 2000
- **max_samples (test)**: 2000 (ID + OOD 각각)
- **batch_size**: 16
- **ID dataset**: CIFAR-10
- **OOD dataset**: CIFAR-100
- **Features**: Phase 1 + Phase 2 + Divergence (Full capability)

---

## 🎯 3가지 공정한 비교 시나리오

### Scenario 1: Matched Baseline (추천 🌟)
**목적**: 동일한 조건에서 기본 성능 비교

#### sit_diffpath_v2 설정 (Phase 1만)
```bash
python sit_diffpath_v2/scripts/train_sit_diffpath_v2.py \
  --id_data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10/train" \
  --output_dir "./runs/sit_v2_baseline_matched_cifar10" \
  --batch_size 16 \
  --n_steps 15 \
  --use_geometric False \
  --use_divergence False \
  --max_samples 2000
```

#### diffpath-1 대응 설정
```bash
# Step 1: Train statistics 계산
python save_train_statistics.py \
  --model imagenet \
  --data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10" \
  --dataset cifar10 \
  --model_path "/path/to/imagenet64_uncond_100M_1500K.pt" \
  --config configs/imagenet_model_config.yaml \
  --batch_size 16 \
  --n_ddim_steps 15 \
  --device 0 \
  --max_samples 2000

# Step 2: Test statistics 계산 (ID)
python save_test_statistics.py \
  --model imagenet \
  --data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10" \
  --dataset cifar10 \
  --model_path "/path/to/imagenet64_uncond_100M_1500K.pt" \
  --config configs/imagenet_model_config.yaml \
  --batch_size 16 \
  --n_ddim_steps 15 \
  --device 0 \
  --max_samples 2000

# Step 3: Test statistics 계산 (OOD)
python save_test_statistics.py \
  --model imagenet \
  --data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar100" \
  --dataset cifar100 \
  --model_path "/path/to/imagenet64_uncond_100M_1500K.pt" \
  --config configs/imagenet_model_config.yaml \
  --batch_size 16 \
  --n_ddim_steps 15 \
  --device 0 \
  --max_samples 2000

# Step 4: Evaluation
python eval_6d.py \
  --model imagenet \
  --in_dist cifar10 \
  --out_of_dist cifar100 \
  --n_ddim_steps 15
```

**통제 변수**:
- ✅ n_steps: 15 (both)
- ✅ max_samples: 2000 (both)
- ✅ batch_size: 16 (both)
- ✅ ID/OOD: CIFAR-10 vs CIFAR-100
- ✅ Feature level: Basic statistics (Phase 1 vs 6D)

---

### Scenario 2: Full Capability (현재 실험)
**목적**: 각 방법의 최대 성능 비교

#### sit_diffpath_v2 설정 (이미 실행됨)
```bash
# 이미 실행된 실험 사용
# Phase 1 + Phase 2 + Divergence
```

#### diffpath-1 대응 설정
```bash
# 동일한 명령어, 단 n_ddim_steps=15로 맞춤
python save_train_statistics.py \
  --model imagenet \
  --data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10" \
  --dataset cifar10 \
  --model_path "/path/to/imagenet64_uncond_100M_1500K.pt" \
  --config configs/imagenet_model_config.yaml \
  --batch_size 16 \
  --n_ddim_steps 15 \
  --device 0 \
  --max_samples 2000

python save_test_statistics.py \
  --model imagenet \
  --data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10" \
  --dataset cifar10 \
  --model_path "/path/to/imagenet64_uncond_100M_1500K.pt" \
  --config configs/imagenet_model_config.yaml \
  --batch_size 16 \
  --n_ddim_steps 15 \
  --device 0 \
  --max_samples 2000

python save_test_statistics.py \
  --model imagenet \
  --data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar100" \
  --dataset cifar100 \
  --model_path "/path/to/imagenet64_uncond_100M_1500K.pt" \
  --config configs/imagenet_model_config.yaml \
  --batch_size 16 \
  --n_ddim_steps 15 \
  --device 0 \
  --max_samples 2000

python eval_6d.py \
  --model imagenet \
  --in_dist cifar10 \
  --out_of_dist cifar100 \
  --n_ddim_steps 15
```

**통제 변수**:
- ✅ n_steps: 15 (both)
- ✅ max_samples: 2000 (both)
- ✅ sit_v2: Full features (Phase 1+2+Div)
- ✅ dp1: Full 6D features

---

### Scenario 3: Multi-OOD Evaluation
**목적**: 일반화 성능 평가

#### sit_diffpath_v2 평가 (다중 OOD)
```bash
# CIFAR-100
python sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
  --model_path "./runs/sit_diffpath_v2_with_divergence_cifar10/sit_diffpath_v2_model.pkl" \
  --id_data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10/test" \
  --ood_data_dirs "/content/drive/MyDrive/PIL개인연구/data/cifar100/test" \
  --sampling_strategy equal \
  --output_dir "./runs/eval_cifar100" \
  --batch_size 16 \
  --max_samples 2000

# SVHN
python sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
  --model_path "./runs/sit_diffpath_v2_with_divergence_cifar10/sit_diffpath_v2_model.pkl" \
  --id_data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10/test" \
  --ood_data_dirs "/content/drive/MyDrive/PIL개인연구/data/svhn/test" \
  --sampling_strategy equal \
  --output_dir "./runs/eval_svhn" \
  --batch_size 16 \
  --max_samples 2000

# DTD (Textures)
python sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
  --model_path "./runs/sit_diffpath_v2_with_divergence_cifar10/sit_diffpath_v2_model.pkl" \
  --id_data_dir "/content/drive/MyDrive/PIL개인연구/data/cifar10/test" \
  --ood_data_dirs "/content/drive/MyDrive/PIL개인연구/data/dtd/test" \
  --sampling_strategy equal \
  --output_dir "./runs/eval_dtd" \
  --batch_size 16 \
  --max_samples 2000
```

#### diffpath-1 대응 평가
```bash
# SVHN
python save_test_statistics.py \
  --model imagenet \
  --data_dir "/content/drive/MyDrive/PIL개인연구/data/svhn" \
  --dataset svhn \
  --model_path "/path/to/imagenet64_uncond_100M_1500K.pt" \
  --config configs/imagenet_model_config.yaml \
  --batch_size 16 \
  --n_ddim_steps 15 \
  --device 0 \
  --max_samples 2000

python eval_6d.py \
  --model imagenet \
  --in_dist cifar10 \
  --out_of_dist svhn \
  --n_ddim_steps 15

# DTD
python save_test_statistics.py \
  --model imagenet \
  --data_dir "/content/drive/MyDrive/PIL개인연구/data/dtd" \
  --dataset dtd \
  --model_path "/path/to/imagenet64_uncond_100M_1500K.pt" \
  --config configs/imagenet_model_config.yaml \
  --batch_size 16 \
  --n_ddim_steps 15 \
  --device 0 \
  --max_samples 2000

python eval_6d.py \
  --model imagenet \
  --in_dist cifar10 \
  --out_of_dist dtd \
  --n_ddim_steps 15
```

---

## 🚨 중요: diffpath-1 코드 수정 필요

diffpath-1은 기본적으로 `max_samples` 파라미터를 지원하지 않습니다. 공정한 비교를 위해 **코드 수정이 필요**합니다.

### 수정 1: `save_train_statistics.py`
```python
# Line 17 이후에 추가
def create_argparser():
    defaults = dict(
        model="imagenet",
        config="configs/imagenet_model_config.yaml",
        batch_size=256,
        n_ddim_steps=10,
        device=0,
        data_dir="",
        dataset="",
        model_path="",
        max_samples=None,  # ← 추가
    )
    # ...

# Line 47 이후 수정
print(f"Loading {dataset_name}")
dataloader = load_data(args.dataset, args.data_dir, args.batch_size, args.image_size, train=True)

# ← 샘플 제한 추가
if args.max_samples is not None:
    total_samples = 0
    limited_dataloader = []
    for data in dataloader:
        limited_dataloader.append(data)
        total_samples += data[0].shape[0]
        if total_samples >= args.max_samples:
            break
    dataloader = limited_dataloader
    print(f"Limited to {total_samples} samples")
```

### 수정 2: `save_test_statistics.py`
```python
# 동일한 수정 적용
```

### 수정 3: `ood_utils.py` (load_data 함수)
```python
def load_data(dataset, data_dir, batch_size, image_size, train=True, max_samples=None):
    """
    max_samples: 최대 로드할 샘플 수 (None이면 전체)
    """
    # 기존 코드...

    if max_samples is not None:
        # Subset 생성
        indices = list(range(min(max_samples, len(dataset))))
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"Dataset limited to {len(dataset)} samples")

    # DataLoader 생성
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=train, ...)
    return dataloader
```

---

## 📊 결과 비교 프레임워크

### 자동 비교 스크립트
```python
"""
compare_results.py
두 방법의 결과를 자동으로 비교
"""
import json
import numpy as np
from scipy.stats import ttest_ind

def load_results(sit_v2_path, diffpath1_path):
    """결과 로드"""
    # sit_diffpath_v2 결과
    with open(sit_v2_path, 'r') as f:
        sit_v2_results = json.load(f)

    # diffpath-1 결과 (수동으로 파싱 필요)
    # eval_6d.py 출력을 파일로 리다이렉트한 경우
    with open(diffpath1_path, 'r') as f:
        lines = f.readlines()
        # "DiffPath 6D AUROC: 0.XXX" 파싱
        for line in lines:
            if "AUROC" in line:
                dp1_auroc = float(line.split(":")[-1].strip())

    return sit_v2_results, {'auroc': dp1_auroc}

def compare_methods(scenario='scenario2'):
    """비교 실행"""
    print(f"\n=== {scenario.upper()} Results ===\n")

    # CIFAR-100
    sit_v2_results = load_results(
        f"./runs/eval_cifar100/results.json",
        f"./diffpath-1/eval_cifar100_output.txt"
    )

    print(f"CIFAR-10 (ID) vs CIFAR-100 (OOD):")
    print(f"  SiT-DiffPath v2 AUROC: {sit_v2_results[0]['auroc']:.4f}")
    print(f"  DiffPath-1 AUROC:      {sit_v2_results[1]['auroc']:.4f}")
    print(f"  Δ AUROC: {sit_v2_results[0]['auroc'] - sit_v2_results[1]['auroc']:+.4f}")

    # 추가 OOD 데이터셋...

if __name__ == '__main__':
    compare_methods('scenario2')
```

---

## 🔄 실행 순서 (Recommended Workflow)

### Phase 1: Baseline Comparison (Scenario 1)
```bash
# 1. sit_diffpath_v2 (Phase 1만)
bash run_sit_v2_baseline.sh

# 2. diffpath-1
bash run_diffpath1_matched.sh

# 3. 결과 비교
python compare_results.py --scenario baseline
```

### Phase 2: Full Capability (Scenario 2)
```bash
# 1. sit_diffpath_v2 (이미 실행됨)
# 기존 결과 사용

# 2. diffpath-1
bash run_diffpath1_matched.sh  # 동일한 스크립트

# 3. 결과 비교
python compare_results.py --scenario full
```

### Phase 3: Multi-OOD (Scenario 3)
```bash
# 1. sit_diffpath_v2 다중 OOD 평가
bash run_sit_v2_multi_ood.sh

# 2. diffpath-1 다중 OOD 평가
bash run_diffpath1_multi_ood.sh

# 3. 종합 비교
python compare_results.py --scenario multi_ood
```

---

## 📝 체크리스트

### sit_diffpath_v2
- [x] Training 완료 (2000 samples, 15 steps)
- [ ] Phase 1 only 재실행 (Scenario 1용)
- [ ] 다중 OOD 평가 (SVHN, DTD)
- [ ] 결과 JSON 저장 확인

### diffpath-1
- [ ] 코드 수정 (`max_samples` 지원)
- [ ] ImageNet DDPM 모델 체크포인트 다운로드 (imagenet64_uncond_100M_1500K.pt)
- [ ] Train statistics 계산 (2000 samples, 15 steps)
- [ ] Test statistics 계산 (ID: 2000, OOD: 2000)
- [ ] Evaluation 실행 (CIFAR-100, SVHN, DTD)
- [ ] 결과 로깅 (파일로 저장)

### 비교 분석
- [ ] 결과 파싱 스크립트 작성
- [ ] Paired t-test 실행
- [ ] 시각화 (AUROC 비교 그래프)
- [ ] 추론 시간 측정 및 비교
- [ ] 최종 보고서 작성

---

## 🎯 예상 결과 해석 가이드

### Case 1: sit_v2 > diffpath1 (Scenario 1)
**해석**: Phase 1 기본 통계만으로도 SiT의 velocity 기반 접근이 DDPM 노이즈 기반보다 효과적
**행동**: Phase 2 효과 추가 분석 (Scenario 2)

### Case 2: sit_v2 ≈ diffpath1 (Scenario 1)
**해석**: 기본 통계 수준에서는 비슷한 성능
**행동**: Scenario 2에서 Phase 2 geometric features의 효과 확인

### Case 3: sit_v2 (Phase 1+2) >> diffpath1 (Scenario 2)
**해석**: Geometric features가 큰 성능 향상 제공
**결론**: SiT의 기하학적 특성이 OOD 탐지에 유리

### Case 4: sit_v2 ≈ diffpath1 (Scenario 2)
**해석**: Full capability 상태에서도 비슷한 성능
**결론**: 방법론 차이가 실질적 성능 차이로 이어지지 않음
**추천**: 계산 효율성(추론 시간)으로 우선순위 결정

---

## 💡 추가 제안

### 1. Ablation Study
```bash
# sit_diffpath_v2: Phase 1 vs Phase 1+2 vs Phase 1+2+Div
python run_ablation.py \
  --configs "baseline,geometric,full" \
  --output_dir "./runs/ablation_study"
```

### 2. 샘플 수 민감도 분석
```bash
# max_samples를 변경하면서 실험
for samples in 500 1000 2000 5000; do
    python train_and_eval.py --max_samples $samples
done
```

### 3. 계산 비용 프로파일링
```python
import time

# 추론 시간 측정
start = time.time()
scores = detector.score(test_data)
elapsed = time.time() - start

print(f"Inference time: {elapsed:.2f}s")
print(f"Time per image: {elapsed/len(test_data)*1000:.2f}ms")
```

---

## 📧 문의 및 이슈

실험 진행 중 문제가 발생하면 다음을 확인하세요:
1. 데이터 경로가 올바른지
2. 모델 체크포인트가 존재하는지
3. GPU 메모리가 충분한지 (batch_size 조절)
4. Python 버전 및 패키지 버전 호환성

**Last Updated**: 2025-10-07
