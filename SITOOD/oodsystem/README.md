# 사용법 요약

README.md (요약 사용법)
# SiT 중간 피처 기반 OOD — 실전 파이프라인

## 1) 환경
```bash
pip install torch numpy scikit-learn

2) 정확 매칭: sit_binding.py 수정

여러분 sit_adapter.py / quick_vnorm_probe.py의 구조에 맞춰
PROFILE 값을 "ADAPTER_CLASS", "FACTORY_FUNCS", "DIRECT_MODEL" 중 하나로 바꾸고,
필요시 생성자 인자 1~2줄을 채우세요.

latent 모델이면 vae.encode_mean(x)를 반드시 연결하세요.

3) ID 통계 피팅
python fit_id_stats.py --save-dir ./artifacts \
  --pca-dim 256 --lambda-reg 1e-3 \
  --t-list 0.35,0.55 --blocks -4 \
  --batch-size 32
# (GMM 추가 시) --use-gmm --gmm-k 10 --gmm-cov diag

4) 스코어링 & 리포트
python score_split.py --artifacts ./artifacts --batch-size 32 --target-fpr 0.05

권장 하이퍼

t_list: 0.35,0.55 (필요 시 0.75 추가)

blocks: -4 (필요 시 -6,-4,-2)

PCA: 256D, λ=1e-3 (ID-val에서 1e-4~1e-2 스윕)

메모

본 파이프라인은 SiT 재학습 없이, 후반 블록 중간 피처를 t 몇 개에서 뽑아
PCA(256) → 마할라(or GMM) 로 표현-우도를 산출합니다.

임계값은 ID-val만으로 캘리브레이션하세요(공정성).


---

# 연결 체크리스트 (정확 매칭 포인트)

- `sit_adapter.py`에서
  - **SiT 본체**: `nn.Module`로 얻기 (예: `SiTAdapter().model` / `load_pretrained_sit()` 등)
  - **forward**: `sit(x_t, t)` 또는 `forward_with_t(x_t, t)` 중 하나
  - **VAE mean 인코더**: `encode_mean(x)` (latent 모델인 경우)
- `quick_vnorm_probe.py`에서 쓰는 **데이터 로더**를 `fit_id_stats.py` / `score_split.py`의
  `load_*_tensors(...)` 부분에 연결

---

원한다면, 당신이 쓰는 `sit_adapter.py` 내부의 **클래스/함수 이름**을 알려주면  
`PROFILE`과 생성자 인자를 **정확히 채운 버전**으로 재정리해 줄게.
::contentReference[oaicite:0]{index=0}