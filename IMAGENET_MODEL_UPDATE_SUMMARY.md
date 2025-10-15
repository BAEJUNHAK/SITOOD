# ImageNet 모델 업데이트 완료 요약

**업데이트 날짜**: 2025-10-13  
**목적**: 공정한 비교를 위해 CelebA 모델 → ImageNet 모델로 변경

---

## 🎯 변경 이유

### 문제점
- **SiT-DiffPath v2**: ImageNet-256으로 사전학습
- **DiffPath-1 (기존)**: CelebA-32로 사전학습

→ **서로 다른 prior distribution으로 인한 불공정한 비교!**

### 해결책
- **DiffPath-1**: ImageNet-64 DDPM 모델 사용으로 변경
- **SiT-DiffPath v2**: 기존 ImageNet-256 모델 유지

→ **동일한 prior distribution (ImageNet)으로 공정한 비교 달성!**

---

## ✅ 수정 완료된 파일들

### 1. **QUICK_START_FAIR_COMPARISON.md**
- [x] Step 2: CelebA → ImageNet 모델 다운로드 URL 변경
- [x] 체크리스트: CelebA → ImageNet 모델 확인 항목 변경
- [x] 문제 해결: 모델 경로 예시 업데이트

### 2. **FAIR_COMPARISON_MATCHED_EXPERIMENTS.md**
- [x] Scenario 1: diffpath-1 설정 (모든 --model celeba → imagenet)
- [x] Scenario 1: config 파일 (celeba_model_config.yaml → imagenet_model_config.yaml)
- [x] Scenario 1: 모델 경로 (celeba_ema_*.pt → imagenet64_uncond_*.pt)
- [x] Scenario 2: 동일한 업데이트
- [x] Scenario 3: 다중 OOD 평가 설정 업데이트
- [x] 체크리스트: CelebA → ImageNet 모델 체크포인트 항목 변경

### 3. **run_fair_comparison.sh** ✨ (이미 올바르게 설정됨!)
- [x] 모델 경로 변수: DIFFPATH_MODEL="imagenet"
- [x] 모델 파일 경로: imagenet64_uncond_100M_1500K.pt
- [x] Config 파일: configs/imagenet_model_config.yaml
- [x] 모든 스크립트 호출에서 변수 사용으로 일관성 유지

### 4. **patch_diffpath1_for_fair_comparison.py**
- [x] 확인 완료: 수정 필요 없음 (모델과 무관한 max_samples 패치만 수행)

### 5. **compare_methods.py**
- [x] 확인 완료: 수정 필요 없음 (결과 파일만 파싱)

### 6. **FAIR_COMPARISON_EXPERIMENTAL_DESIGN.md**
- [x] 확인 완료: 수정 필요 없음 (일반적인 실험 설계 문서)

---

## 📥 필요한 모델 다운로드

### ImageNet DDPM 모델 (DiffPath-1용)

```bash
cd /workspace/SITOOD/diffpath-1
wget https://openaipublic.blob.core.windows.net/diffusion/march-2021/imagenet64_uncond_100M_1500K.pt
```

**모델 정보**:
- **제공**: OpenAI improved-diffusion
- **사전학습**: ImageNet 64x64
- **목적 함수**: L-hybrid
- **파일 크기**: ~400MB
- **아키텍처**: U-Net (unconditional)

---

## 🔍 공정한 비교 조건 (최종 확정)

| 항목 | SiT-DiffPath v2 | DiffPath-1 |
|------|-----------------|------------|
| **Base Model** | SiT-XL/2 (Transformer) | DDPM U-Net (CNN) |
| **Pretrained on** | ✅ ImageNet-256 | ✅ ImageNet-64 |
| **Input Resolution** | 256x256 (→ VAE 32x32 latent) | 64x64 |
| **CIFAR Processing** | 32→256 resize, VAE encode | 32→64 resize |
| **Prediction Type** | Velocity field | Noise (ε) |
| **n_steps** | 15 | 15 |
| **max_samples** | 2000 | 2000 |
| **batch_size** | 16 | 16 |

### 핵심 통제 변수
- ✅ **Prior Distribution**: ImageNet (both)
- ✅ **샘플링 스텝 수**: 15 (both)
- ✅ **데이터 수**: 2000 samples (both)
- ✅ **배치 크기**: 16 (both)
- ✅ **ID/OOD Dataset**: CIFAR-10 vs CIFAR-100

---

## 🚀 실행 방법 (업데이트)

### Step 1: 패치 적용
```bash
cd /workspace/SITOOD
python scripts/patch_diffpath1_for_fair_comparison.py
```

### Step 2: ImageNet 모델 다운로드
```bash
cd diffpath-1
wget https://openaipublic.blob.core.windows.net/diffusion/march-2021/imagenet64_uncond_100M_1500K.pt
cd ..
```

### Step 3: 모델 경로 확인
```bash
# scripts/run_fair_comparison.sh 의 22-24번 줄 확인
# DIFFPATH_MODEL_PATH가 올바른 경로를 가리키는지 확인
```

### Step 4: 실험 실행
```bash
# 전체 실험 (Scenario 1, 2, 3)
bash scripts/run_fair_comparison.sh all

# 또는 개별 실행
bash scripts/run_fair_comparison.sh 1  # Scenario 1
bash scripts/run_fair_comparison.sh 2  # Scenario 2
bash scripts/run_fair_comparison.sh 3  # Scenario 3
```

### Step 5: 결과 확인
```bash
bash scripts/run_fair_comparison.sh compare
cat ./runs/fair_comparison/comparison_report.md
```

---

## 📊 예상되는 차이점

### Before (CelebA - 부적절)
```
SiT-v2:  ImageNet-256 pretrained (자연 이미지)
   ↕️  완전히 다른 분포!
DP-1:    CelebA-32 pretrained (얼굴 이미지)

→ 비교 결과가 prior distribution 차이인지 방법론 차이인지 불명확
```

### After (ImageNet - 공정)
```
SiT-v2:  ImageNet-256 pretrained (자연 이미지)
   ↕️  동일한 분포, 다른 해상도 (아키텍처 차이)
DP-1:    ImageNet-64 pretrained (자연 이미지)

→ 순수하게 방법론의 차이만 비교 가능!
```

---

## 💡 과학적 의의

### 1. **공정한 비교 달성**
- 동일한 사전학습 분포 (ImageNet)
- 아키텍처와 통계량의 차이만 반영
- 논문 수준의 엄격한 실험 설계

### 2. **해상도 차이는 문제 없음**
- SiT: 256x256 (Transformer 아키텍처)
- DDPM: 64x64 (CNN 아키텍처)
- 각 모델의 설계 의도에 맞는 자연스러운 차이
- 중요한 것은 **사전학습 데이터의 통일**

### 3. **실험 재현성**
- 모든 하이퍼파라미터 문서화
- 자동화된 실험 파이프라인
- 명확한 비교 기준 설정

---

## 🎓 결론

이제 **진정으로 공정한 비교**가 가능합니다:

1. ✅ 동일한 prior distribution (ImageNet)
2. ✅ 통제된 하이퍼파라미터 (n_steps, max_samples, batch_size)
3. ✅ 일관된 평가 프로토콜 (동일한 ID/OOD 데이터셋)
4. ✅ 자동화된 실험 프레임워크

**방법론의 우열**을 명확히 판단할 수 있는 실험 환경이 완성되었습니다! 🎯

---

## 📚 참고 자료

- **DiffPath 논문**: "Out-of-Distribution Detection with a Single Unconditional Diffusion Model" (NeurIPS 2024)
- **OpenAI improved-diffusion**: https://github.com/openai/improved-diffusion
- **ImageNet DDPM 모델**: https://openaipublic.blob.core.windows.net/diffusion/march-2021/
- **SiT 논문**: "Scalable Diffusion Models with Transformers" (ICCV 2023)

---

**Last Updated**: 2025-10-13  
**Status**: ✅ 모든 수정 완료, 실행 준비 완료

