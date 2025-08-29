# quick_vnorm_probe.py — pixel/latent switch + progress/ETA
import os, argparse, importlib, csv, json, numpy as np, torch, random, math, time
from torchvision import transforms
from PIL import Image
from sklearn.metrics import roc_auc_score
from typing import List
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 서버 환경에서도 작동하도록

EXTS={".jpg",".jpeg",".png",".bmp",".webp",".JPEG",".JPG",".PNG"}

def scan(root):
    paths=[]
    for dp,_,fs in os.walk(root):
        for f in fs:
            if os.path.splitext(f)[1] in EXTS:
                paths.append(os.path.join(dp,f))
    return sorted(paths)

def load_img(path, size=256):
    img=Image.open(path).convert("RGB")
    tf = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ])
    x=tf(img)*2-1  # [-1,1]
    return x

def bootstrap_auc(y_true, y_pred, B=500, seed=0):
    rng=np.random.default_rng(seed)
    n=len(y_true); aucs=[]
    idx=np.arange(n)
    for _ in range(B):
        bs=rng.choice(idx, size=n, replace=True)
        aucs.append(roc_auc_score(y_true[bs], y_pred[bs]))
    return float(np.percentile(aucs,2.5)), float(np.percentile(aucs,97.5))

def plot_distributions(zs_in, zs_out, separation_analysis, auc, out_dir):
    """ID vs OOD 분포 히스토그램 생성"""
    try:
        plt.figure(figsize=(12, 8))
        
        # 히스토그램 생성
        bins = np.linspace(min(zs_in.min(), zs_out.min()), 
                          max(zs_in.max(), zs_out.max()), 50)
        
        plt.hist(zs_in, bins=bins, alpha=0.7, label='ID (In-Distribution)', 
                color='blue', density=True, edgecolor='black', linewidth=0.5)
        plt.hist(zs_out, bins=bins, alpha=0.7, label='OOD (Out-of-Distribution)', 
                color='red', density=True, edgecolor='black', linewidth=0.5)
        
        # 통계선 추가
        plt.axvline(zs_in.mean(), color='blue', linestyle='--', alpha=0.8, 
                   label=f'ID 평균: {zs_in.mean():.3f}')
        plt.axvline(zs_out.mean(), color='red', linestyle='--', alpha=0.8, 
                   label=f'OOD 평균: {zs_out.mean():.3f}')
        
        # 분리선 (FPR 5% 임계값) - 방향성 고려
        ood_higher = separation_analysis["ood_higher"]
        if ood_higher:
            threshold_95 = np.percentile(zs_in, 95)
            label_text = f'FPR 5% 임계값 (↑): {threshold_95:.3f}'
        else:
            threshold_95 = np.percentile(zs_in, 5)
            label_text = f'FPR 5% 임계값 (↓): {threshold_95:.3f}'
        
        plt.axvline(threshold_95, color='green', linestyle=':', linewidth=2, 
                   label=label_text)
        
        plt.xlabel('Velocity Norm (표준화된 값)')
        plt.ylabel('확률 밀도')
        plt.title(f'ID vs OOD 분포 비교\n'
                 f'AUC: {auc:.3f}, 분리 간격: {separation_analysis["separation_gap"]:.3f}, '
                 f'겹침 비율: {separation_analysis["overlap_ratio"]:.1%}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 저장
        plot_path = os.path.join(out_dir, "distribution_histogram.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return plot_path
    except Exception as e:
        print(f"[WARNING] 히스토그램 생성 실패: {e}")
        return None

@torch.inference_mode()
def encode_vae(vae, x, scale=0.18215):
    """
    VAE 결정론적 인코딩 (mean 사용)
    이중 노이즈 문제를 방지하기 위해 sample() 대신 mean 사용
    """
    posterior = vae.encode((x+1)/2)
    return posterior.latent_dist.mean * scale  # (B,4,32,32)

@torch.inference_mode()
def vnorm_for_paths(paths: List[str], batch, size, adapter, t, device,
                    pred_mode: str, mc_eps: int, desc: str,
                    space: str, vae=None, vae_scale: float=0.18215):
    vals=[]
    n = len(paths)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    num_batches = math.ceil(n / batch)
    pbar = tqdm(total=num_batches*mc_eps, desc=desc, leave=False)

    for bi in range(0, n, batch):
        batch_paths=paths[bi:bi+batch]
        x=torch.stack([load_img(p,size) for p in batch_paths]).to(device)  # [-1,1]
        tb=torch.full((x.shape[0],), t, device=device, dtype=x.dtype)

        # pixel or latent base
        if space == "pixel":
            base = x  # (B,3,256,256)
        elif space == "latent":
            if vae is None:
                raise RuntimeError("VAE is required for latent space.")
            base = encode_vae(vae, x, scale=vae_scale)  # (B,4,32,32)
        else:
            raise ValueError("space must be 'pixel' or 'latent'")

        acc = torch.zeros((base.shape[0],), device="cpu", dtype=torch.float32)
        for _ in range(mc_eps):
            alpha, sigma = adapter.alpha_sigma(tb)
            eps = torch.randn_like(base)
            zt  = alpha.view(-1,1,1,1)*base + sigma.view(-1,1,1,1)*eps

            pred = adapter.predict(zt, tb)  # velocity or eps
            if pred_mode == "velocity":
                v = pred
            elif pred_mode == "noise":
                a = alpha.view(-1,1,1,1); s = sigma.view(-1,1,1,1)
                v = ((a*a + s*s)/a) * pred - (s/a) * zt
            else:
                raise ValueError("pred_mode must be 'velocity' or 'noise'")
            acc += v.flatten(1).norm(dim=1).detach().cpu()
            pbar.update(1)
        acc /= float(mc_eps)
        vals.append(acc.numpy())
        pbar.set_postfix_str(f"batch {bi//batch+1}/{num_batches}")
    pbar.close()
    return np.concatenate(vals,0)

def main():
    ap=argparse.ArgumentParser("SiT velocity-norm OOD probe with pixel/latent switch")
    ap.add_argument("--val_root", required=True)
    ap.add_argument("--in_root",  required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--adapter", default="sit_adapter:SiTAdapter")
    ap.add_argument("--t_list", type=str, default="0.5")
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--mc_eps", type=int, default=20)
    ap.add_argument("--pred_mode", choices=["auto","velocity","noise"], default="velocity")
    ap.add_argument("--space", choices=["auto","pixel","latent"], default="latent",
                    help="auto tries pixel first and falls back to latent if model demands 32x32")
    ap.add_argument("--vae_model", default="stabilityai/sd-vae-ft-ema")
    ap.add_argument("--vae_scale", type=float, default=0.18215)

    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="./runs/vnorm_probe")
    args=ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device="cuda" if torch.cuda.is_available() else "cpu"

    # adapter (CFG=0 권장)
    module_name, class_name = args.adapter.split(":")
    Adapter = getattr(importlib.import_module(module_name), class_name)
    adp = Adapter(cfg_scale=0.0)

    # pred_mode
    adapter_mode = getattr(adp, "prediction_mode", None)
    pred_mode = adapter_mode if (args.pred_mode=="auto" and adapter_mode in ("velocity","noise")) else \
                (args.pred_mode if args.pred_mode!="auto" else "velocity")

    # space 결정
    space = args.space
    vae = None
    if space == "auto":
        # 간단한 휴리스틱: 모델이 32 입력만 받는다면 latent 필요
        # 사용자 리포에서 256→32 mismatch가 났으므로 latent로 강제
        space = "latent"
    if space == "latent":
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(args.vae_model).to(device).eval()
        for p in vae.parameters(): p.requires_grad_(False)

    # 데이터
    val_paths=scan(args.val_root)
    in_paths =scan(args.in_root)
    out_paths=scan(args.out_root)

    # 로그
    def steps(paths): return math.ceil(len(paths)/args.batch) * args.mc_eps
    t_values=[float(x) for x in args.t_list.split(",") if x.strip()!=""]
    total_steps = (steps(val_paths)+steps(in_paths)+steps(out_paths)) * len(t_values)
    print(f"[INFO] adapter.prediction_mode={adapter_mode}  Using pred_mode={pred_mode}")
    print(f"[INFO] space={space}  (vae_model={args.vae_model} scale={args.vae_scale} deterministic=True)")
    print(f"[INFO] #val={len(val_paths)}  #in={len(in_paths)}  #out={len(out_paths)}")
    print(f"[INFO] t_list={t_values}  batch={args.batch}  mc_eps={args.mc_eps}")
    print(f"[INFO] estimated total inner-steps ≈ {total_steps}")

    logs={"t_values": t_values, "splits":{"val":len(val_paths),"in":len(in_paths),"out":len(out_paths)}, "space":space}

    start_time = time.time()
    vnorm_val=[]; vnorm_in=[]; vnorm_out=[]
    for t in t_values:
        vnorm_val.append(vnorm_for_paths(val_paths, args.batch, args.image_size, adp, t, device, pred_mode, args.mc_eps, desc=f"t={t:.2f} [val]", space=space, vae=vae, vae_scale=args.vae_scale))
        vnorm_in.append( vnorm_for_paths(in_paths,  args.batch, args.image_size, adp, t, device, pred_mode, args.mc_eps, desc=f"t={t:.2f} [in ]", space=space, vae=vae, vae_scale=args.vae_scale))
        vnorm_out.append(vnorm_for_paths(out_paths, args.batch, args.image_size, adp, t, device, pred_mode, args.mc_eps, desc=f"t={t:.2f} [out]", space=space, vae=vae, vae_scale=args.vae_scale))
        elapsed = time.time() - start_time
        done_steps = (t_values.index(t)+1) * (steps(val_paths)+steps(in_paths)+steps(out_paths))
        eta = elapsed * (total_steps/done_steps - 1) if done_steps>0 else float('nan')
        print(f"[INFO] finished t={t:.2f}  elapsed={elapsed/60:.1f}m  ETA≈{eta/60:.1f}m")

    # 표준화 → 집계 → AUC
    zs_in_list=[]; zs_out_list=[]; per_t_stats=[]
    for ti, t in enumerate(t_values):
        mu = float(vnorm_val[ti].mean())
        sd = float(vnorm_val[ti].std() + 1e-12)
        per_t_stats.append({"t":t,"mu":mu,"sd":sd})
        zs_in_list.append( (vnorm_in[ti]-mu)/sd )
        zs_out_list.append((vnorm_out[ti]-mu)/sd )

    min_len = min([len(z) for z in zs_in_list] + [len(z) for z in zs_out_list])
    zs_in  = np.mean(np.stack([z[:min_len] for z in zs_in_list],0), axis=0)
    zs_out = np.mean(np.stack([z[:min_len] for z in zs_out_list],0), axis=0)

    # 기본 통계 분석
    id_stats = {
        "mean": float(zs_in.mean()),
        "std": float(zs_in.std()),
        "median": float(np.median(zs_in)),
        "min": float(zs_in.min()),
        "max": float(zs_in.max()),
        "q25": float(np.percentile(zs_in, 25)),
        "q75": float(np.percentile(zs_in, 75))
    }
    
    ood_stats = {
        "mean": float(zs_out.mean()),
        "std": float(zs_out.std()),
        "median": float(np.median(zs_out)),
        "min": float(zs_out.min()),
        "max": float(zs_out.max()),
        "q25": float(np.percentile(zs_out, 25)),
        "q75": float(np.percentile(zs_out, 75))
    }
    
    # 분포 방향성 자동 탐지
    mean_difference = float(zs_out.mean() - zs_in.mean())
    ood_higher = int(mean_difference > 0)  # OOD가 더 높은 값을 가지는가? (0 or 1)
    
    # 방향성에 따른 분리 간격 계산
    if ood_higher:
        separation_gap = float(zs_out.min() - zs_in.max())
    else:
        separation_gap = float(zs_in.min() - zs_out.max())
    
    # 실제 분포 겹침 계산 (범위 기반)
    overlap_start = float(max(zs_in.min(), zs_out.min()))
    overlap_end = float(min(zs_in.max(), zs_out.max()))
    overlap_exists = int(overlap_start < overlap_end)  # 0 or 1
    
    if overlap_exists:
        total_range = float(max(zs_in.max(), zs_out.max()) - min(zs_in.min(), zs_out.min()))
        overlap_ratio = float((overlap_end - overlap_start) / total_range) if total_range > 0 else 0.0
    else:
        overlap_ratio = 0.0
    
    # 방향성을 고려한 TPR@FPR 계산
    fpr_targets = [0.01, 0.05, 0.1]  # 1%, 5%, 10% FPR
    tpr_at_fpr = {}
    for fpr in fpr_targets:
        if ood_higher:
            # OOD가 더 높은 값: 높은 임계값으로 분류
            threshold = np.percentile(zs_in, (1-fpr)*100)
            tpr = float(np.mean(zs_out > threshold))
        else:
            # OOD가 더 낮은 값: 낮은 임계값으로 분류
            threshold = np.percentile(zs_in, fpr*100)
            tpr = float(np.mean(zs_out < threshold))
        tpr_at_fpr[f"tpr_at_fpr{int(fpr*100)}"] = tpr
    
    separation_analysis = {
        "separation_gap": separation_gap,
        "mean_difference": mean_difference,
        "ood_higher": ood_higher,
        "overlap_exists": overlap_exists,
        "overlap_ratio": overlap_ratio,
        "tpr_at_fpr": tpr_at_fpr
    }

    # 모든 쌍별 AUC 계산
    min_len_all = min([len(z) for z in zs_in_list] + [len(z) for z in zs_out_list] + [len(vnorm_val[0])])
    zs_val = np.mean(np.stack([(vnorm_val[ti] - mu)/sd for ti, (t, mu, sd) in enumerate([(t_stats["t"], t_stats["mu"], t_stats["sd"]) for t_stats in per_t_stats])], 0), axis=0)[:min_len_all]
    zs_in_trimmed = zs_in[:min_len_all]
    zs_out_trimmed = zs_out[:min_len_all]
    
    # 1. Val vs In AUC (시스템 검증용 - 0.5에 가까워야 함)
    y_val_in = np.array([0]*len(zs_val) + [1]*len(zs_in_trimmed))
    s_val_in = np.concatenate([zs_val, zs_in_trimmed], 0)
    auc_val_in = roc_auc_score(y_val_in, s_val_in)
    
    # 2. Val vs Out AUC (기준 성능) - 방향성 고려
    y_val_out = np.array([0]*len(zs_val) + [1]*len(zs_out_trimmed))
    if ood_higher:
        s_val_out = np.concatenate([zs_val, zs_out_trimmed], 0)
    else:
        s_val_out = np.concatenate([-zs_val, -zs_out_trimmed], 0)  # 방향 뒤집기
    auc_val_out = roc_auc_score(y_val_out, s_val_out)
    
    # 3. In vs Out AUC (실제 OOD 탐지 성능) - 방향성 고려
    y_in_out = np.array([0]*len(zs_in_trimmed) + [1]*len(zs_out_trimmed))
    if ood_higher:
        s_in_out = np.concatenate([zs_in_trimmed, zs_out_trimmed], 0)
    else:
        s_in_out = np.concatenate([-zs_in_trimmed, -zs_out_trimmed], 0)  # 방향 뒤집기
    auc_in_out = roc_auc_score(y_in_out, s_in_out)
    
    # 시스템 검증 로직
    sanity_check = {
        "val_vs_in_close_to_half": int(abs(auc_val_in - 0.5) < 0.05),  # 0 or 1
        "val_in_deviation": float(abs(auc_val_in - 0.5)),
        "system_status": "PASS" if abs(auc_val_in - 0.5) < 0.05 else "WARNING"
    }
    
    # AUC 결과 정리
    auc_results = {
        "val_vs_in": auc_val_in,
        "val_vs_out": auc_val_out, 
        "in_vs_out": auc_in_out,
        "legacy_auc": auc_in_out  # 기존 auc와 동일
    }
    
    logs["per_t_stats"]=per_t_stats
    logs["id_stats"]=id_stats
    logs["ood_stats"]=ood_stats
    logs["separation_analysis"]=separation_analysis
    logs["auc_results"]=auc_results
    logs["sanity_check"]=sanity_check
    logs["auc"]=auc_in_out  # 하위 호환성

    if args.bootstrap>0:
        # In vs Out에 대한 bootstrap (기존 동작 유지)
        lo, hi = bootstrap_auc(y_in_out, s_in_out, B=args.bootstrap, seed=args.seed)
        logs["auc_ci95"]=[lo,hi]
        
        # 모든 AUC에 대한 bootstrap
        lo_val_in, hi_val_in = bootstrap_auc(y_val_in, s_val_in, B=args.bootstrap, seed=args.seed)
        lo_val_out, hi_val_out = bootstrap_auc(y_val_out, s_val_out, B=args.bootstrap, seed=args.seed)
        
        auc_bootstrap = {
            "val_vs_in_ci95": [lo_val_in, hi_val_in],
            "val_vs_out_ci95": [lo_val_out, hi_val_out],
            "in_vs_out_ci95": [lo, hi]
        }
        logs["auc_bootstrap"] = auc_bootstrap

    with open(os.path.join(args.out_dir,"vnorm_probe_log.json"),"w",encoding="utf-8") as f:
        json.dump(logs,f,indent=2)
    
    # 히스토그램 생성
    plot_path = plot_distributions(zs_in_trimmed, zs_out_trimmed, separation_analysis, auc_in_out, args.out_dir)
    if plot_path:
        logs["histogram_path"] = plot_path
    
    # 상세한 결과 출력
    print("\n" + "="*60)
    print("OOD 탐지 성능 분석 결과")
    print("="*60)
    
    print(f"\n📊 기본 통계:")
    print(f"ID   - 평균: {id_stats['mean']:.3f}, 표준편차: {id_stats['std']:.3f}, 중위수: {id_stats['median']:.3f}")
    print(f"OOD  - 평균: {ood_stats['mean']:.3f}, 표준편차: {ood_stats['std']:.3f}, 중위수: {ood_stats['median']:.3f}")
    
    print(f"\n🔍 분리 정도:")
    ood_higher = separation_analysis["ood_higher"]
    direction = "OOD > ID" if ood_higher else "OOD < ID"
    print(f"분포 방향: {direction}")
    if ood_higher:
        print(f"ID 최대값: {id_stats['max']:.3f}")
        print(f"OOD 최소값: {ood_stats['min']:.3f}")
    else:
        print(f"ID 최소값: {id_stats['min']:.3f}")
        print(f"OOD 최대값: {ood_stats['max']:.3f}")
    print(f"분리 간격: {separation_gap:.3f} {'(완전 분리!)' if separation_gap > 0 else '(겹침 있음)'}")
    print(f"평균 차이: {mean_difference:.3f}")
    
    print(f"\n📈 겹침 분석:")
    print(f"분포 겹침: {'있음' if overlap_exists else '없음'}")
    if overlap_exists:
        print(f"겹침 비율: {overlap_ratio:.1%}")
    
    print(f"\n🔍 시스템 검증:")
    sanity_status = logs["sanity_check"]["system_status"]
    val_in_auc = logs["auc_results"]["val_vs_in"]
    val_in_dev = logs["sanity_check"]["val_in_deviation"]
    status_icon = "✅" if sanity_status == "PASS" else "⚠️"
    print(f"Val vs In AUC: {val_in_auc:.3f} (편차: {val_in_dev:.3f}) {status_icon}")
    print(f"시스템 상태: {sanity_status}")
    if sanity_status == "WARNING":
        print("⚠️  주의: Val과 In 데이터가 0.5에서 많이 벗어남. 데이터 분할이나 정규화 확인 필요!")
    
    print(f"\n🎯 모든 AUC 성능:")
    auc_results = logs["auc_results"]
    print(f"Val vs In:  {auc_results['val_vs_in']:.3f} (시스템 검증용)")
    print(f"Val vs Out: {auc_results['val_vs_out']:.3f} (기준 성능)")
    print(f"In vs Out:  {auc_results['in_vs_out']:.3f} (실제 OOD 탐지 성능)")
    
    # Bootstrap 신뢰구간 출력 (문제가 있던 부분 재작성)
    if args.bootstrap > 0:
        print(f"\n📊 95% 신뢰구간:")
        if "auc_bootstrap" in logs:
            boot = logs["auc_bootstrap"]
            print(f"Val vs In:  [{boot['val_vs_in_ci95'][0]:.3f}, {boot['val_vs_in_ci95'][1]:.3f}]")
            print(f"Val vs Out: [{boot['val_vs_out_ci95'][0]:.3f}, {boot['val_vs_out_ci95'][1]:.3f}]")
            print(f"In vs Out:  [{boot['in_vs_out_ci95'][0]:.3f}, {boot['in_vs_out_ci95'][1]:.3f}]")
        else:
            ci_low, ci_high = logs.get("auc_ci95", [0, 0])
            print(f"In vs Out:  [{ci_low:.3f}, {ci_high:.3f}]")

    
    print(f"\n📈 실용적 성능 (TPR@FPR):")
    tpr_at_fpr = separation_analysis["tpr_at_fpr"]
    print(f"FPR 1%에서 TPR: {tpr_at_fpr['tpr_at_fpr1']:.1%}")
    print(f"FPR 5%에서 TPR: {tpr_at_fpr['tpr_at_fpr5']:.1%}")
    print(f"FPR 10%에서 TPR: {tpr_at_fpr['tpr_at_fpr10']:.1%}")
    
    if plot_path:
        print(f"\n📊 시각화:")
        print(f"분포 히스토그램: {plot_path}")
    
    print("="*60)

if __name__=="__main__":
    main()
