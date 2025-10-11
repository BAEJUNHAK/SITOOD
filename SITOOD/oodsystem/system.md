# SiT 중간 피처 기반 OOD 탐지 시스템 (Markdown 설계서)

> **무엇을 하려는 시스템인가?**
> **프리트레인 SiT(=DiT 백본, 28블록)를 그대로 사용**하여, 이미지가 \*\*ID(학습 분포)\*\*인지 \*\*OOD(분포 밖)\*\*인지 판별합니다.
> 픽셀 차이가 아니라 \*\*모델 내부의 “의미 표현(중간 피처)”\*\*을 벡터로 뽑아 \*\*표현-우도(마할라노비스/GMM)\*\*로 측정하고, 필요하면 \*\*벡터장 신호(SN/TC/분산)\*\*를 보조로 결합합니다.
> **SiT를 재학습하지 않으며**, ID 데이터로는 \*\*통계(PCA/μ/Σ 또는 GMM)\*\*만 가볍게 피팅합니다.

---

## 0) 핵심 아이디어 한 줄

**후반 Transformer 블록의 중간 피처**를 몇 개의 시간 $t$에서 뽑아 **벡터화 → PCA(256) → 마할라노비스(또는 GMM)** 로 **표현-우도**를 만들고, (선택) **SN/TC/분산**을 보조로 **랭크 앙상블**한다.

---

## 1) 전제 / 가정

* **모델**: Pretrained **SiT-XL/2** (DiT 28 레이어)
* **입력 공간**: **latent**(SD VAE 인코더 mean) 또는 **pixel**(모델 기대에 따름)
* **조건**: **unconditional (CFG=0)** 사용 (라벨 누수 방지)
* **해상도**: 256×256 (프리트레인 스펙에 맞춤)
* **경로(Interpolant)**: 학습 시와 동일(보통 **Linear**);
  $x_t=\alpha(t)\,x+\sigma(t)\,\epsilon$, $t\in[0,1]$
* **시간 셋**: $T=\{0.35,0.55,(0.75)\}$ (처음엔 2개로 시작 권장)
* **노이즈**: 표현 추출용 **ε 시드 고정 1개**(또는 ε/−ε 쌍)

---

## 2) 데이터 분할(공정성)

* **ID-train**: 통계 피팅(PCA/μ/Σ, 또는 GMM)
* **ID-val**: 하이퍼/임계(λ, K, PCA차원, t/블록) 결정
* **ID-test**: 리포트용
* **OOD-test**: **평가 전용** (튜닝 금지)
* *(있으면)* **near / far OOD** 태깅 후 분리 보고

---

## 3) 파이프라인 단계별

### 3.1 전처리

* 이미지 → (latent 모델이면) **VAE mean 인코딩** → $z\in\mathbb{R}^{4\times32\times32}$
* 픽셀 모델이면 그대로 사용

### 3.2 $x_t$ 생성

* 각 $t\in T$에 대해
  $x_t=\alpha(t)\,x+\sigma(t)\,\epsilon$ (학습 시 경로 정의와 동일한 함수 사용)
* ε는 **고정 시드**로 생성(재현성)

### 3.3 SiT 1회 forward + **후반 블록 후킹**

* 입력: $(x_t, t)$
* 한 번 forward 시 **28 블록 전체**를 통과
* **후반 블록**(예: **L−4**, 필요 시 **L−6/L−2** 추가)의 **출력**을 후킹

  * 출력이 $(B,N,D)$: **토큰 평균** → $(B,D)$
  * 출력이 $(B,C,H,W)$: **공간 평균** → $(B,D)$
* 같은 이미지의 여러 $t$에서 얻은 벡터를 **평균**(간단·튼튼)

  * 성능 최대로: **\[블록×t] concat → PCA** 후 사용

### 3.4 피처 후처리

* **PCA 256차**(`fit`은 **ID-train**만, 이후 `transform`)
* **L2 정규화**

### 3.5 점수 모델(표현-우도)

* **마할라노비스(기본)**

  * **fit**: $\mu, \Sigma$ (ID-train), **정칙화** $\Sigma\leftarrow \Sigma+\lambda I$
  * **스코어**: $M(f)=(f-\mu)^\top\Sigma^{-1}(f-\mu)$ (**↑ OOD**)
  * λ는 **ID-val**에서 $10^{-4}\sim10^{-2}$ 스윕(기본 $10^{-3}$)
* **GMM(선택)**

  * K=10부터, `diag` → 필요시 `tied`
  * **스코어**: $-\log p_{\text{GMM}}(f)$ (**↑ OOD**)

### 3.6 보조 신호(선택)

* **SN**: $\mathbb{E}_\epsilon\|v_t\|$ (크기 신호)
* **TC**: 시드 간 코사인 **일관성** → OOD 쪽으로는 **1−TC**
* **WAIC-분산**: $\mathrm{Var}_\epsilon[\|\hat\epsilon-\epsilon\|^2]$ (ε-head 있을 때)
* 각 $t$별로 표준화한 뒤 **랭크 앙상블**(z-score→rank 평균)로 표현-우도와 결합

### 3.7 임계(Threshold) 캘리브레이션

* **ID-val** 점수로만 결정

  * 간단: 상위 **q% 컷**(예: FPR≈5%)
  * 안정: \*\*EVT(GPD)\*\*로 ID tail 피팅(표본 적으면 quantile 권장)

### 3.8 평가/리포트

* **AUROC / AUPR-Out / FPR95**
* **near / far OOD** 분리 보고, **부트스트랩 95% CI**
* **Ablation**: 블록, $t$, PCA 차, λ, GMM K, 보조 신호 on/off

---

## 4) 최소 의사코드

```python
# 준비
sit.eval(); vae.eval()
T = [0.35, 0.55]             # 필요 시 0.75 추가
LATE_BLOCKS = [-4]           # 성능↑: [-6, -4, -2]
CFG = 0                      # unconditional

def extract_midfeat_batch(imgs):
    # latent 모델이면 VAE mean, 픽셀 모델이면 그대로
    x_base = vae_mean(imgs)  # (B,4,32,32) or (B,3,256,256)
    vecs = []
    for t in T:
        x_t = alpha(t)*x_base + sigma(t)*fixed_eps_like(x_base)  # 학습과 동일 경로
        v = hook_and_forward(sit, x_t, t, blocks=LATE_BLOCKS)    # (B,D), 토큰/공간 평균
        vecs.append(v)
    return torch.stack(vecs,0).mean(0)  # t-평균 (B,D)

# 1) ID-train 피팅
F_tr = concat([extract_midfeat_batch(imgs) for imgs in id_train_loader])  # (N,D)
PCA.fit(F_tr); Ftr = l2(PCA.transform(F_tr))
mu, Sigma_inv = fit_mahalanobis(Ftr, lam=1e-3)        # or gmm.fit(Ftr)

# 2) 스코어링
def score(imgs):
    F = extract_midfeat_batch(imgs)
    F = l2(PCA.transform(F))
    maha = mahalanobis(F, mu, Sigma_inv)              # ↑ OOD
    # gmm_nll = -gmm.score_samples(F)                 # ↑ OOD
    return maha

# 3) 임계(=ID-val만)
tau = np.quantile(score(id_val_imgs), 0.95)           # FPR≈5%

# 4) 추론
s_id  = score(id_test_imgs)
s_ood = score(ood_test_imgs)
pred_is_ood = (s_ood >= tau)
```

---

## 5) 시작 하이퍼(권장)

* **t**: {0.35, 0.55} (필요 시 0.75 추가)
* **후킹 블록**: L−4 (더 원하면 L−6/L−2 추가)
* **PCA**: 256D
* **마할라 λ**: 1e−3 (ID-val에서 1e−4 \~ 1e−2 스윕)
* **GMM**: K=10, `diag`
* **SN/TC MC 샘플**: 6–8 (표현 추출용 ε는 고정 1개로 충분)

---

## 6) 런타임/운영 팁

* **배치** 크게, **혼합정밀(AMP)**: forward는 bfloat16/FP16, 통계 계산은 FP32
* **캐싱**: VAE mean, 중간 피처, PCA 변환 결과 저장 → 튜닝 반복 가속
* **0-shot 모드**(ID 통계 없이): **배치-kNN 거리 + SN/TC**를 **랭크 앙상블**
  (절대 임계는 어려우나, **랭킹 기반 탐지**는 가능)
* **드리프트 감시**: 운영 점수 vs ID-val 점수 **KS-test**로 감시

---

## 7) 산출물(Artifacts) 저장 목록

* **PCA** 객체
* **μ, Σ⁻¹**(마할라) 또는 **GMM** 파라미터
* **임계 τ**(ID-val 기반), 사용 **t / 블록 목록**, 전처리 스펙
* 성능 리포트(ROC/PR/FPR95), ablation 표, 시각화(예: UMAP)

---

## 8) 왜 이 시스템인가? (직관 요약)

* **후반 블록 중간 피처**는 “**무엇/어디/얼마나 복원할지**”가 응축된 **의미 좌표**입니다.
* **ID**는 이 좌표계에서 **전형적 군집**을 이루고, **OOD**는 **멀어짐** → **마할라/우도**로 자연스럽게 분리.
* **재학습 없이 빠르고 안정적**이며, 필요하면 \*\*벡터장 일관성(SN/TC/분산)\*\*이나 **얕은 재투영+표현 거리**를 보조로 붙여 **견고성**을 높일 수 있습니다.

---

## 9) 빠른 체크리스트

* [ ] SiT/vae `.eval()` + CFG=0
* [ ] `T={0.35,0.55}` (추가로 0.75 검토)
* [ ] 후킹 블록 `L−4` (필요 시 `L−6/L−2`)
* [ ] **ID-train**으로 PCA(256) `fit` + 마할라(λ 스윕) 또는 GMM `fit`
* [ ] **ID-val**로 임계 τ(quantile/EVT)
* [ ] AUROC/AUPR-Out/FPR95 + near/far 분리 보고
* [ ] 아티팩트 저장 + 드리프트 감시

---

원하면, 이 설계를 **당신 코드 구조**(예: `quick_vnorm_probe.py`, `sit_adapter.py`)에 맞게 함수 시그니처/호출 지점까지 바로 붙일 수 있도록 구체 코드로도 정리해 줄게.
