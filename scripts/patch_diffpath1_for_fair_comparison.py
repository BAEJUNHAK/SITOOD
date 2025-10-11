"""
Patch diffpath-1 code to support max_samples parameter
공정한 비교를 위해 diffpath-1 코드에 max_samples 지원 추가
"""
import os
import sys

def patch_save_train_statistics():
    """save_train_statistics.py 수정"""
    file_path = "../diffpath-1/save_train_statistics.py"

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

    # 2. dataloader에 max_samples 적용
    if "Limited to" not in content:
        insert_point = content.find("for data in tqdm(dataloader")
        if insert_point != -1:
            before = content[:insert_point]
            after = content[insert_point:]

            patch_code = '''
    # Apply max_samples limit
    if args.max_samples is not None:
        print(f"Limiting dataset to {args.max_samples} samples...")
        limited_data = []
        total_samples = 0
        temp_loader = dataloader
        for data in temp_loader:
            limited_data.append(data)
            total_samples += data[0].shape[0]
            if total_samples >= args.max_samples:
                break
        dataloader = limited_data
        print(f"Limited to {total_samples} samples")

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
    file_path = "../diffpath-1/save_test_statistics.py"

    if not os.path.exists(file_path):
        print(f"❌ {file_path} not found!")
        return False

    with open(file_path, 'r') as f:
        content = f.read()

    # save_train_statistics와 동일한 패치 적용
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
    # Apply max_samples limit
    if args.max_samples is not None:
        print(f"Limiting dataset to {args.max_samples} samples...")
        limited_data = []
        total_samples = 0
        temp_loader = dataloader
        for data in temp_loader:
            limited_data.append(data)
            total_samples += data[0].shape[0]
            if total_samples >= args.max_samples:
                break
        dataloader = limited_data
        print(f"Limited to {total_samples} samples")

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
