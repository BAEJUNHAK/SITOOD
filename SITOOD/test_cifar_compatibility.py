#!/usr/bin/env python3
"""
CIFAR 호환성 테스트 스크립트
- CIFAR 데이터 로딩 테스트
- center_crop_arr 32x32 → 256x256 업스케일링 테스트
- 전체 전처리 파이프라인 검증
"""

import os
import torch
import torchvision
from torchvision import transforms
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# center_crop_arr 함수 (SiT와 동일)
def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM (same as SiT).
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


def test_cifar_loading():
    """CIFAR-10 데이터 로딩 테스트"""
    print("=" * 50)
    print("CIFAR-10 데이터 로딩 테스트")
    print("=" * 50)

    # CIFAR-10 다운로드 (테스트용 소량)
    cifar_dir = "./temp_cifar_test"
    os.makedirs(cifar_dir, exist_ok=True)

    try:
        # CIFAR-10 데이터셋 다운로드 (훈련용 일부만)
        transform_basic = transforms.Compose([
            transforms.ToTensor()
        ])

        dataset = torchvision.datasets.CIFAR10(
            root=cifar_dir,
            train=True,
            download=True,
            transform=transform_basic
        )

        print(f"✓ CIFAR-10 데이터셋 로딩 성공: {len(dataset)} 샘플")
        print(f"✓ 클래스 수: {len(dataset.classes)}")
        print(f"✓ 클래스 이름: {dataset.classes}")

        # 첫 번째 샘플 확인
        sample_image, sample_label = dataset[0]
        print(f"✓ 샘플 이미지 크기: {sample_image.shape}")  # torch.Size([3, 32, 32])
        print(f"✓ 샘플 라벨: {sample_label} ({dataset.classes[sample_label]})")

        return dataset

    except Exception as e:
        print(f"✗ CIFAR-10 로딩 실패: {e}")
        return None


def test_center_crop_upscaling():
    """center_crop_arr 32x32 → 256x256 업스케일링 테스트"""
    print("\n" + "=" * 50)
    print("center_crop_arr 업스케일링 테스트")
    print("=" * 50)

    # 32x32 테스트 이미지 생성
    test_array = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    test_pil = Image.fromarray(test_array)

    print(f"✓ 입력 이미지 크기: {test_pil.size}")  # (32, 32)

    try:
        # center_crop_arr로 256x256 변환
        upscaled_pil = center_crop_arr(test_pil, 256)
        print(f"✓ 업스케일링 성공: {test_pil.size} → {upscaled_pil.size}")

        # 배열로 변환하여 검증
        upscaled_array = np.array(upscaled_pil)
        print(f"✓ 최종 배열 크기: {upscaled_array.shape}")  # (256, 256, 3)

        return True

    except Exception as e:
        print(f"✗ 업스케일링 실패: {e}")
        return False


def test_sit_preprocessing_pipeline():
    """SiT 호환 전처리 파이프라인 테스트"""
    print("\n" + "=" * 50)
    print("SiT 호환 전처리 파이프라인 테스트")
    print("=" * 50)

    # CIFAR-10에서 샘플 가져오기
    cifar_dir = "./temp_cifar_test"

    try:
        # PIL 이미지로 로딩하는 변환
        transform_pil = transforms.Compose([
            transforms.ToPILImage()
        ])

        dataset = torchvision.datasets.CIFAR10(
            root=cifar_dir,
            train=True,
            download=False,  # 이미 다운로드됨
            transform=None  # 원본 PIL 이미지
        )

        # 첫 번째 샘플 (PIL 이미지)
        sample_pil, label = dataset[0]
        print(f"✓ 원본 CIFAR 이미지: {sample_pil.size}, 모드: {sample_pil.mode}")

        # SiT 호환 전처리 파이프라인
        sit_transform = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, 256)),  # Same as SiT
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # [-1, 1] same as SiT
        ])

        # 전처리 적용
        processed_tensor = sit_transform(sample_pil)
        print(f"✓ 전처리 완료: {processed_tensor.shape}")  # torch.Size([3, 256, 256])
        print(f"✓ 값 범위: [{processed_tensor.min():.3f}, {processed_tensor.max():.3f}]")  # [-1, 1]

        # 배치 형태로 변환
        batch_tensor = processed_tensor.unsqueeze(0)  # (1, 3, 256, 256)
        print(f"✓ 배치 텐서: {batch_tensor.shape}")

        return True

    except Exception as e:
        print(f"✗ 전처리 파이프라인 실패: {e}")
        return False


def test_imagedataset_compatibility():
    """ImageDataset 클래스 호환성 테스트"""
    print("\n" + "=" * 50)
    print("ImageDataset 호환성 테스트")
    print("=" * 50)

    # CIFAR-10을 이미지 파일로 저장하여 ImageDataset 테스트
    cifar_dir = "./temp_cifar_test"
    image_dir = "./temp_cifar_images"
    os.makedirs(image_dir, exist_ok=True)

    try:
        # CIFAR-10 데이터셋 로딩
        dataset = torchvision.datasets.CIFAR10(
            root=cifar_dir,
            train=True,
            download=False,
            transform=None
        )

        # 몇 개 샘플을 이미지 파일로 저장
        print("✓ CIFAR 샘플들을 이미지 파일로 저장 중...")
        for i in range(10):  # 10개만 테스트
            pil_image, label = dataset[i]
            class_name = dataset.classes[label]

            # 클래스별 디렉토리 생성
            class_dir = os.path.join(image_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)

            # 이미지 저장
            save_path = os.path.join(class_dir, f"sample_{i:03d}.png")
            pil_image.save(save_path)

        print(f"✓ 테스트 이미지 저장 완료: {image_dir}")

        # 이제 sit_diffpath_v2의 데이터 로더로 테스트
        import sys
        sys.path.append('./sit_diffpath_v2')

        from utils.data_utils import scan_image_files, load_image

        # 이미지 파일 스캔
        image_paths = scan_image_files(image_dir)
        print(f"✓ 스캔된 이미지 파일: {len(image_paths)}개")

        if len(image_paths) > 0:
            # 첫 번째 이미지 로딩 테스트
            first_path = image_paths[0]
            print(f"✓ 테스트 파일: {first_path}")

            # SiT 호환 로딩
            tensor = load_image(first_path, size=256, normalize=True)
            print(f"✓ 이미지 로딩 성공: {tensor.shape}")
            print(f"✓ 값 범위: [{tensor.min():.3f}, {tensor.max():.3f}]")

        return True

    except Exception as e:
        print(f"✗ ImageDataset 호환성 테스트 실패: {e}")
        return False


def main():
    """전체 테스트 실행"""
    print("CIFAR 호환성 전체 테스트 시작")
    print("=" * 60)

    results = {}

    # 1. CIFAR 데이터 로딩 테스트
    dataset = test_cifar_loading()
    results['cifar_loading'] = dataset is not None

    # 2. center_crop_arr 업스케일링 테스트
    results['upscaling'] = test_center_crop_upscaling()

    # 3. SiT 전처리 파이프라인 테스트
    results['preprocessing'] = test_sit_preprocessing_pipeline()

    # 4. ImageDataset 호환성 테스트
    results['imagedataset'] = test_imagedataset_compatibility()

    # 결과 요약
    print("\n" + "=" * 60)
    print("테스트 결과 요약")
    print("=" * 60)

    for test_name, success in results.items():
        status = "✓ 성공" if success else "✗ 실패"
        print(f"{test_name:20s}: {status}")

    all_passed = all(results.values())
    print(f"\n전체 테스트 결과: {'✓ 모든 테스트 통과' if all_passed else '✗ 일부 테스트 실패'}")

    if all_passed:
        print("\n🎉 CIFAR 실험 준비 완료!")
        print("   다음 단계: python sit_diffpath_v2/scripts/train_sit_diffpath_v2.py 실행")
    else:
        print("\n⚠️  일부 문제가 발견되었습니다. 위 결과를 확인하세요.")

    # 임시 파일 정리
    import shutil
    try:
        if os.path.exists("./temp_cifar_test"):
            shutil.rmtree("./temp_cifar_test")
        if os.path.exists("./temp_cifar_images"):
            shutil.rmtree("./temp_cifar_images")
        print("\n✓ 임시 파일 정리 완료")
    except:
        pass


if __name__ == "__main__":
    main()