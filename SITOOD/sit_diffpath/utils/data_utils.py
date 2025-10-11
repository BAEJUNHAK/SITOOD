"""
데이터 로딩 및 전처리 유틸리티
"""

import os
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from typing import List, Tuple, Optional
from tqdm import tqdm
from .balanced_sampling import smart_sampling, analyze_class_distribution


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


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPEG", ".JPG", ".PNG", ".BMP", ".WEBP"}


def scan_image_files(root_dir: str) -> List[str]:
    """
    디렉토리에서 이미지 파일들을 재귀적으로 스캔

    Args:
        root_dir: 루트 디렉토리 경로

    Returns:
        List[str]: 이미지 파일 경로들 (정렬됨)
    """
    image_paths = []

    for dp, _, files in os.walk(root_dir):
        for file in files:
            if os.path.splitext(file)[1] in SUPPORTED_EXTENSIONS:
                image_paths.append(os.path.join(dp, file))

    return sorted(image_paths)


def load_image(image_path: str, size: int = 256, normalize: bool = True) -> torch.Tensor:
    """
    단일 이미지 로딩 및 전처리

    Args:
        image_path: 이미지 파일 경로
        size: 리사이즈할 크기
        normalize: [-1, 1] 정규화 여부

    Returns:
        torch.Tensor: (C, H, W) 형태의 이미지 텐서
    """
    img = Image.open(image_path).convert("RGB")

    transform_list = [
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, size)),  # Same as SiT
        transforms.ToTensor(),
    ]

    if normalize:
        # [0, 1] → [-1, 1] (same as SiT)
        transform_list.append(transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]))

    transform = transforms.Compose(transform_list)
    return transform(img)


def load_dataset(
    data_paths: List[str],
    size: int = 256,
    normalize: bool = True,
    max_samples: Optional[int] = None,
    show_progress: bool = True
) -> torch.Tensor:
    """
    이미지 경로 리스트로부터 데이터셋 로딩

    Args:
        data_paths: 이미지 파일 경로들
        size: 리사이즈할 크기
        normalize: [-1, 1] 정규화 여부
        max_samples: 최대 샘플 수 (None이면 제한 없음)
        show_progress: 진행률 표시

    Returns:
        torch.Tensor: (N, C, H, W) 형태의 데이터셋
    """
    if max_samples is not None:
        data_paths = data_paths[:max_samples]

    images = []

    iterator = tqdm(data_paths, desc="Loading images") if show_progress else data_paths

    for path in iterator:
        try:
            img_tensor = load_image(path, size=size, normalize=normalize)
            images.append(img_tensor)
        except Exception as e:
            print(f"[WARNING] 이미지 로딩 실패 {path}: {e}")
            continue

    if len(images) == 0:
        raise ValueError("로딩된 이미지가 없습니다.")

    return torch.stack(images, dim=0)


def prepare_batch(
    images: torch.Tensor,
    batch_size: int,
    shuffle: bool = False,
    drop_last: bool = False
) -> List[torch.Tensor]:
    """
    이미지 텐서를 배치 단위로 분할

    Args:
        images: (N, C, H, W) 이미지 텐서
        batch_size: 배치 크기
        shuffle: 셔플 여부
        drop_last: 마지막 불완전한 배치 제거 여부

    Returns:
        List[torch.Tensor]: 배치 리스트
    """
    n_samples = len(images)

    if shuffle:
        indices = torch.randperm(n_samples)
        images = images[indices]

    batches = []
    for i in range(0, n_samples, batch_size):
        batch = images[i:i+batch_size]

        if drop_last and len(batch) < batch_size:
            break

        batches.append(batch)

    return batches


class DatasetLoader:
    """
    편리한 데이터셋 로더 클래스 (클래스별 균등 샘플링 지원)
    """

    def __init__(
        self,
        root_dirs: List[str],
        size: int = 256,
        normalize: bool = True,
        max_samples_per_dir: Optional[int] = None,
        sampling_strategy: str = "auto"
    ):
        """
        Args:
            root_dirs: 데이터셋 루트 디렉토리들
            size: 이미지 크기
            normalize: 정규화 여부
            max_samples_per_dir: 디렉토리당 최대 샘플 수
            sampling_strategy: 샘플링 전략 ("auto", "equal", "proportional", "weighted", "random")
        """
        self.root_dirs = root_dirs
        self.size = size
        self.normalize = normalize
        self.max_samples_per_dir = max_samples_per_dir
        self.sampling_strategy = sampling_strategy

        # 이미지 경로들 스캔
        self.all_paths = {}
        for root_dir in root_dirs:
            if not os.path.exists(root_dir):
                print(f"[WARNING] 디렉토리가 존재하지 않음: {root_dir}")
                continue

            paths = scan_image_files(root_dir)

            # 클래스 분포 분석 (max_samples 적용 전)
            if len(paths) > 0:
                analysis = analyze_class_distribution(paths)
                print(f"[INFO] {os.path.basename(root_dir)} 분석:")
                print(f"  - 총 {analysis['total_samples']} 샘플, {analysis['n_classes']} 클래스")
                print(f"  - 클래스별 샘플 수: 최소 {analysis['min_samples_per_class']}, 최대 {analysis['max_samples_per_class']}")
                print(f"  - 균형 상태: {analysis['balance_status']} (비율: {analysis['class_balance_ratio']:.3f})")

            # 스마트 샘플링 적용
            if max_samples_per_dir is not None and len(paths) > max_samples_per_dir:
                print(f"[INFO] 스마트 샘플링 적용: {len(paths)} → {max_samples_per_dir} (전략: {sampling_strategy})")
                paths = smart_sampling(paths, max_samples_per_dir, sampling_strategy)

                # 샘플링 후 분석
                if len(paths) > 0:
                    post_analysis = analyze_class_distribution(paths)
                    print(f"[INFO] 샘플링 후: {post_analysis['n_classes']} 클래스, 균형 상태: {post_analysis['balance_status']}")

            self.all_paths[root_dir] = paths
            print(f"[INFO] {root_dir}: 최종 {len(paths)} 이미지 선택")

    def load_single_dataset(self, root_dir: str, show_progress: bool = True) -> torch.Tensor:
        """단일 디렉토리에서 데이터셋 로딩"""
        if root_dir not in self.all_paths:
            raise ValueError(f"Unknown root directory: {root_dir}")

        return load_dataset(
            self.all_paths[root_dir],
            size=self.size,
            normalize=self.normalize,
            show_progress=show_progress
        )

    def load_all_datasets(self, show_progress: bool = True) -> dict:
        """모든 디렉토리에서 데이터셋 로딩"""
        datasets = {}

        for root_dir in self.all_paths:
            print(f"\n[INFO] Loading dataset from {root_dir}")
            datasets[root_dir] = self.load_single_dataset(root_dir, show_progress)

        return datasets

    def get_dataset_info(self) -> dict:
        """데이터셋 정보 반환"""
        info = {}
        for root_dir, paths in self.all_paths.items():
            info[root_dir] = {
                'n_images': len(paths),
                'sample_paths': paths[:5] if len(paths) > 5 else paths
            }
        return info


def create_balanced_split(
    datasets: dict,
    train_ratio: float = 0.8,
    random_seed: int = 42
) -> Tuple[dict, dict]:
    """
    데이터셋들을 균형잡힌 train/test로 분할

    Args:
        datasets: {name: tensor} 형태의 데이터셋 딕셔너리
        train_ratio: 훈련 데이터 비율
        random_seed: 랜덤 시드

    Returns:
        (train_datasets, test_datasets): 분할된 데이터셋들
    """
    torch.manual_seed(random_seed)

    train_datasets = {}
    test_datasets = {}

    for name, data in datasets.items():
        n_samples = len(data)
        n_train = int(n_samples * train_ratio)

        # 랜덤 셔플
        indices = torch.randperm(n_samples)

        train_datasets[name] = data[indices[:n_train]]
        test_datasets[name] = data[indices[n_train:]]

        print(f"[INFO] {name}: {n_train} train, {n_samples - n_train} test")

    return train_datasets, test_datasets


def save_dataset(dataset: torch.Tensor, save_path: str):
    """데이터셋을 파일로 저장"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(dataset, save_path)
    print(f"[INFO] 데이터셋 저장: {save_path} (shape: {dataset.shape})")


def load_saved_dataset(load_path: str) -> torch.Tensor:
    """저장된 데이터셋 로딩"""
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"데이터셋 파일이 없습니다: {load_path}")

    dataset = torch.load(load_path)
    print(f"[INFO] 데이터셋 로딩: {load_path} (shape: {dataset.shape})")
    return dataset