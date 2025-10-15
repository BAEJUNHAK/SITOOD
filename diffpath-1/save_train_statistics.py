import argparse
import numpy as np

from improved_diffusion import dist_util
from improved_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)
from ood_utils import load_data, dict2namespace
from tqdm import tqdm
import yaml
import os


def main():

    args = create_argparser().parse_args()
    dist_util.setup_dist(args.device)
    args.timestep_respacing = f"ddim{args.n_ddim_steps}"
    assert args.model in ["imagenet", "celeba"]
    
    with open(args.config, 'r') as fp:
        config = yaml.safe_load(fp)
    config = dict2namespace(config)

    # merge config into args
    for arg_name, arg_value in vars(config).items():
        setattr(args, arg_name, arg_value)

    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    print(f"loading model from {args.model_path}")
    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )
    model.to(dist_util.dev())
    model.eval()

    if args.model == 'imagenet':
        dataset_name = args.dataset + "_resized"
    else:
        dataset_name = args.dataset
    print(f"Loading {dataset_name}")
    dataloader = load_data(args.dataset, args.data_dir, args.batch_size, args.image_size, train=True)
    reverse_sample_fn = diffusion.ddim_reverse_sample_loop
    n_ddim_steps = len(diffusion.betas)
    
    # statistics of diffusion path to save
    eps_sum_arr = [] # sum of eps
    eps_sum_abs_arr = [] # sum of eps absolute val
    eps_sum_sq_arr = [] # sum of eps squared
    eps_sum_sq_sqrt_arr = [] # sum of eps squared square root
    eps_sum_cb_arr = [] # sum of eps cubed
    eps_sum_cb_cbrt_arr = [] # sum of eps cubed cube root
    
    deps_dt_arr = [] # sum of rate-of-change deps/dt
    deps_dt_abs_arr = [] # sum of deps/dt absolute val
    deps_dt_sq_arr = [] # sum of deps/dt squared
    deps_dt_sq_sqrt_arr = [] # sum of deps/dt squared square root
    deps_dt_cb_arr = [] # sum of deps/dt cubed 
    deps_dt_cb_cbrt_arr = [] # sum of deps/dt cubed cube root
    
    
    # Apply max_samples limit with balanced class sampling
    if args.max_samples is not None:
        print(f"Limiting dataset to {args.max_samples} samples with BALANCED class sampling...")
        
        from torch.utils.data import Subset, DataLoader as TorchDataLoader
        import numpy as np
        
        # Get base dataset from dataloader
        base_dataset = dataloader.dataset
        if hasattr(base_dataset, 'dataset'):
            # If it's a Subset, get the original dataset
            original_dataset = base_dataset.dataset
            original_indices = base_dataset.indices if hasattr(base_dataset, 'indices') else list(range(len(base_dataset)))
        else:
            original_dataset = base_dataset
            original_indices = list(range(len(base_dataset)))
        
        # Extract labels
        labels = None
        if hasattr(original_dataset, 'targets'):
            labels = np.array(original_dataset.targets)
        elif hasattr(original_dataset, 'labels'):
            labels = np.array(original_dataset.labels)
        
        if labels is not None and len(labels) > 0:
            # Apply indices if subset
            if len(original_indices) < len(labels):
                labels = labels[original_indices]
            
            # Class-balanced sampling
            unique_classes = np.unique(labels)
            n_classes = len(unique_classes)
            samples_per_class = args.max_samples // n_classes
            
            print(f"  → Detected {n_classes} classes")
            print(f"  → Target: {samples_per_class} samples per class")
            
            selected_indices = []
            np.random.seed(42)  # For reproducibility
            
            for cls in unique_classes:
                cls_mask = (labels == cls)
                cls_indices = np.where(cls_mask)[0]
                
                # Sample from this class
                n_to_sample = min(samples_per_class, len(cls_indices))
                sampled = np.random.choice(cls_indices, size=n_to_sample, replace=False)
                
                # Map back to original indices if needed
                if len(original_indices) < len(original_dataset):
                    sampled = [original_indices[i] for i in sampled]
                
                selected_indices.extend(sampled)
            
            # If we need more samples (due to rounding), randomly add more
            remaining = args.max_samples - len(selected_indices)
            if remaining > 0:
                all_indices_set = set(original_indices)
                used_indices_set = set(selected_indices)
                unused = list(all_indices_set - used_indices_set)
                
                if len(unused) > 0:
                    additional = np.random.choice(unused, size=min(remaining, len(unused)), replace=False)
                    selected_indices.extend(additional.tolist())
            
            # Create balanced dataset
            balanced_dataset = Subset(original_dataset, selected_indices)
            
            # Create new dataloader with balanced dataset
            dataloader = TorchDataLoader(
                balanced_dataset,
                batch_size=args.batch_size,
                shuffle=False,  # Already sampled
                num_workers=1,
                drop_last=False
            )
            
            print(f"  ✓ Balanced sampling completed: {len(selected_indices)} samples")
            
            # Verify balance
            sampled_labels = labels[selected_indices] if len(original_indices) == len(labels) else [labels[original_indices.index(i) if i in original_indices else i] for i in selected_indices]
            class_counts = {int(cls): int(np.sum(sampled_labels == cls)) for cls in unique_classes}
            print(f"  ✓ Class distribution: {class_counts}")
            
        else:
            # Fallback: sequential sampling if no label info
            print("  ⚠️  Warning: No label information found, using sequential sampling")
            limited_data = []
            total_samples = 0
            temp_loader = dataloader
            for data in temp_loader:
                limited_data.append(data)
                total_samples += data[0].shape[0]
                if total_samples >= args.max_samples:
                    break
            dataloader = limited_data
            print(f"  → Limited to {total_samples} samples (sequential)")

    for data in tqdm(dataloader, f"encoding {args.dataset} with {args.timestep_respacing} and calculating all statistics"):
        x0 = data[0].to(dist_util.dev())
        _, eps = reverse_sample_fn(
            model,
            x0.shape,
            x0,
            clip_denoised=args.clip_denoised,
            model_kwargs=None,
            return_eps=True,
            return_xt=False
        )
        eps = [x.cpu().numpy() for x in eps]
        eps = np.array(eps).transpose(1,0,2,3,4) # B, T, C, H, W
        eps_sum = np.sum(eps, axis=(1,2,3,4))
        eps_sum_abs = np.sum(np.abs(eps), axis=(1,2,3,4))
        eps_sum_sq = np.sum(eps**2, axis=(1,2,3,4))
        eps_sum_sq_sqrt = np.sqrt(np.sum(eps**2, axis=(1,2,3,4)))
        eps_sum_cb = np.sum(eps**3, axis=(1,2,3,4))
        eps_sum_cb_cbrt = np.cbrt(np.sum(eps**3, axis=(1,2,3,4)))
        eps_sum_arr.extend(eps_sum.tolist())
        eps_sum_abs_arr.extend(eps_sum_abs.tolist())
        eps_sum_sq_arr.extend(eps_sum_sq.tolist())
        eps_sum_sq_sqrt_arr.extend(eps_sum_sq_sqrt.tolist())
        eps_sum_cb_arr.extend(eps_sum_cb.tolist())
        eps_sum_cb_cbrt_arr.extend(eps_sum_cb_cbrt.tolist())

        eps_diff = np.diff(eps, axis=1) * n_ddim_steps # ep 5
        deps_dt = np.sum(eps_diff, axis=(1,2,3,4))
        deps_dt_abs = np.sum(np.abs(eps_diff), axis=(1,2,3,4))
        deps_dt_sq = np.sum(eps_diff**2, axis=(1,2,3,4))
        deps_dt_sq_sqrt = np.sqrt(np.sum(eps_diff**2, axis=(1,2,3,4)))
        deps_dt_cb = np.sum(eps_diff**3, axis=(1,2,3,4))
        deps_dt_cb_cbrt = np.cbrt(np.sum(eps_diff**3, axis=(1,2,3,4)))
        deps_dt_arr.extend(deps_dt.tolist())
        deps_dt_abs_arr.extend(deps_dt_abs.tolist())
        deps_dt_sq_arr.extend(deps_dt_sq.tolist())
        deps_dt_sq_sqrt_arr.extend(deps_dt_sq_sqrt.tolist())
        deps_dt_cb_arr.extend(deps_dt_cb.tolist())
        deps_dt_cb_cbrt_arr.extend(deps_dt_cb_cbrt.tolist())
    
    eps_sum_arr = np.array(eps_sum_arr)
    eps_sum_abs_arr = np.array(eps_sum_abs_arr)
    eps_sum_sq_arr = np.array(eps_sum_sq_arr)
    eps_sum_sq_sqrt_arr = np.array(eps_sum_sq_sqrt_arr)
    eps_sum_cb_arr = np.array(eps_sum_cb_arr)
    eps_sum_cb_cbrt_arr = np.array(eps_sum_cb_cbrt_arr)
    deps_dt_arr = np.array(deps_dt_arr)
    deps_dt_abs_arr = np.array(deps_dt_abs_arr)
    deps_dt_sq_arr = np.array(deps_dt_sq_arr)
    deps_dt_sq_sqrt_arr = np.array(deps_dt_sq_sqrt_arr)
    deps_dt_cb_arr = np.array(deps_dt_cb_arr)
    deps_dt_cb_cbrt_arr = np.array(deps_dt_cb_cbrt_arr)

    save_dir = f"train_statistics_{args.model}_model/{args.timestep_respacing}"
    os.makedirs(save_dir, exist_ok=True)
    np.savez_compressed(os.path.join(save_dir, args.dataset), eps_sum=eps_sum_arr, eps_sum_abs=eps_sum_abs_arr, eps_sum_sq=eps_sum_sq_arr, 
                        eps_sum_sq_sqrt=eps_sum_sq_sqrt_arr, eps_sum_cb=eps_sum_cb_arr, eps_sum_cb_cbrt = eps_sum_cb_cbrt_arr, 
                        deps_dt=deps_dt_arr, deps_dt_abs = deps_dt_abs_arr, deps_dt_sq=deps_dt_sq_arr, 
                        deps_dt_sq_sqrt=deps_dt_sq_sqrt_arr, deps_dt_cb=deps_dt_cb_arr, deps_dt_cb_cbrt=deps_dt_cb_cbrt_arr)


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
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_samples', type=int, default=None, help='Maximum number of samples to use')
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()