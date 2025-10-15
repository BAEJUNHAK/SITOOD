"""
Patch diffpath-1 code to support max_samples parameter
공정한 비교를 위해 diffpath-1 코드에 max_samples 지원 추가
"""
import os
import sys

def patch_save_train_statistics():
    """save_train_statistics.py 수정"""
    file_path = "diffpath-1/save_train_statistics.py"

    if not os.path.exists(file_path):
        print(f"❌ {file_path} not found!")
        return False

    with open(file_path, 'r') as f:
        content = f.read()

    # 1. argparser에 max_samples 추가
    if "max_samples" not in content:
        content = content.replace(
            'parser = argparse.ArgumentParser()',
            '''parser = argparse.ArgumentParser()
    parser.add_argument('--max_samples', type=int, default=None, help='Maximum number of samples to use')'''
        )

    # 2. dataloader에 max_samples 적용 (클래스별 균등 샘플링)
    if "Limited to" not in content:
        insert_point = content.find("for data in tqdm(dataloader")
        if insert_point != -1:
            before = content[:insert_point]
            after = content[insert_point:]

            patch_code = '''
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

    '''
            content = before + patch_code + after

    # 백업 및 저장
    backup_path = file_path + ".backup"
    if not os.path.exists(backup_path):
        with open(backup_path, 'w') as f:
            with open(file_path, 'r') as orig:
                f.write(orig.read())
        print(f"✓ Backup created: {backup_path}")

    with open(file_path, 'w') as f:
        f.write(content)

    print(f"✓ Patched: {file_path}")
    return True


def patch_save_test_statistics():
    """save_test_statistics.py 수정"""
    file_path = "diffpath-1/save_test_statistics.py"

    if not os.path.exists(file_path):
        print(f"❌ {file_path} not found!")
        return False

    with open(file_path, 'r') as f:
        content = f.read()

    # save_train_statistics와 동일한 패치 적용 (클래스별 균등 샘플링)
    if "max_samples" not in content:
        content = content.replace(
            'parser = argparse.ArgumentParser()',
            '''parser = argparse.ArgumentParser()
    parser.add_argument('--max_samples', type=int, default=None, help='Maximum number of samples to use')'''
        )

    if "Limited to" not in content:
        insert_point = content.find("for data in tqdm(dataloader")
        if insert_point != -1:
            before = content[:insert_point]
            after = content[insert_point:]

            patch_code = '''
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

    '''
            content = before + patch_code + after

    # 백업 및 저장
    backup_path = file_path + ".backup"
    if not os.path.exists(backup_path):
        with open(backup_path, 'w') as f:
            with open(file_path, 'r') as orig:
                f.write(orig.read())
        print(f"✓ Backup created: {backup_path}")

    with open(file_path, 'w') as f:
        f.write(content)

    print(f"✓ Patched: {file_path}")
    return True


def main():
    print("=" * 60)
    print("Patching diffpath-1 for fair comparison")
    print("=" * 60)

    success = True
    success &= patch_save_train_statistics()
    success &= patch_save_test_statistics()

    if success:
        print("\n✅ All patches applied successfully!")
        print("\n⚠️  Original files backed up with .backup extension")
        print("    To restore: mv file.py.backup file.py")
    else:
        print("\n❌ Some patches failed. Check error messages above.")
        sys.exit(1)


if __name__ == '__main__':
    main()
