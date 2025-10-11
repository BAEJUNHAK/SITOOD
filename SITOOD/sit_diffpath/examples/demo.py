#!/usr/bin/env python3
"""
SiT-DiffPath 시연용 스크립트

더미 데이터를 사용하여 전체 파이프라인을 보여주는 실행 가능한 데모입니다.
실제 데이터 없이도 시스템의 작동 방식을 확인할 수 있습니다.

사용법:
  python examples/demo.py
"""

import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# 패키지 경로 추가
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

# SiT-DiffPath 모듈들
from sit_diffpath.core.reverse_sampler import SiTReverseSampler
from sit_diffpath.core.statistics import SiTDiffPathStatistics, SiTEnhancedStatistics
from sit_diffpath.core.ood_system import SiTDiffPathOOD
from sit_diffpath.utils.eval_utils import compute_ood_metrics, plot_score_distribution


class MockSiTAdapter:
    """
    실제 SiT 모델 없이도 데모를 실행하기 위한 Mock 어댑터
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def predict(self, x_t, t):
        """Mock velocity 예측"""
        # ID 데이터와 OOD 데이터에서 다른 패턴의 velocity 생성
        batch_size = x_t.shape[0]

        # t 값에 따라 다른 velocity 패턴 생성
        t_val = t.mean().item() if t.dim() > 0 else float(t)

        # ID 데이터는 더 구조적인 velocity (낮은 노이즈)
        # OOD 데이터는 더 무작위적인 velocity (높은 노이즈)

        # 간단한 패턴: ID는 중심으로 향하는 경향, OOD는 무작위
        center_x, center_y = x_t.shape[-2] // 2, x_t.shape[-1] // 2

        # Gradient towards center for ID-like behavior
        y_coords, x_coords = torch.meshgrid(
            torch.arange(x_t.shape[-2], device=x_t.device),
            torch.arange(x_t.shape[-1], device=x_t.device),
            indexing='ij'
        )

        grad_y = (center_x - y_coords.float()) * 0.01
        grad_x = (center_y - x_coords.float()) * 0.01

        # 배치 크기에 맞춰 확장
        grad_y = grad_y.unsqueeze(0).unsqueeze(0).expand(batch_size, x_t.shape[1], -1, -1)
        grad_x = grad_x.unsqueeze(0).unsqueeze(0).expand(batch_size, x_t.shape[1], -1, -1)

        # ID vs OOD 구별을 위한 신호
        # 입력의 평균값으로 ID/OOD 추정 (더미 신호)
        input_mean = x_t.mean(dim=(1,2,3), keepdim=True)
        is_id_like = input_mean > 0  # 양수면 ID-like로 가정

        # ID-like: 구조적 velocity, OOD-like: 무작위 velocity
        if is_id_like.any():
            structured_velocity = torch.stack([grad_x[:, 0], grad_y[:, 0], torch.zeros_like(grad_x[:, 0])], dim=1)
            structured_velocity += torch.randn_like(structured_velocity) * 0.1  # 작은 노이즈
        else:
            structured_velocity = torch.randn_like(x_t) * 0.5  # 큰 노이즈

        # 시간에 따른 변화
        time_factor = np.sin(t_val * np.pi) + 1.0  # [0, 2] 범위
        velocity = structured_velocity * time_factor

        return velocity

    def alpha_sigma(self, t):
        """Linear interpolant: α(t) = t, σ(t) = 1-t"""
        t_clamped = t.clamp(0, 0.999)
        alpha = t_clamped
        sigma = 1.0 - t_clamped
        return alpha, sigma


class MockVAE:
    """Mock VAE 인코더"""

    def __init__(self, device):
        self.device = device

    def encode(self, x):
        """Mock 인코딩: 단순히 다운샘플링"""
        # (B, 3, H, W) -> (B, 4, H//8, W//8)
        encoded = torch.nn.functional.avg_pool2d(x, kernel_size=8)
        # 채널 수를 4로 맞춤
        if encoded.shape[1] == 3:
            # 패딩으로 4채널 만들기
            padding = torch.zeros(encoded.shape[0], 1, encoded.shape[2], encoded.shape[3], device=self.device)
            encoded = torch.cat([encoded, padding], dim=1)

        class MockDist:
            def __init__(self, data):
                self.mean = data

        class MockPosterior:
            def __init__(self, data):
                self.latent_dist = MockDist(data)

        return MockPosterior(encoded)


def generate_dummy_data(n_samples=16, image_size=256, device="cpu"):
    """
    더미 데이터 생성
    ID 데이터: 구조가 있는 이미지들
    OOD 데이터: 노이즈가 많은 이미지들
    """

    def create_structured_images(n, size, noise_level=0.3):
        """구조가 있는 이미지들 생성 (ID용)"""
        images = torch.zeros(n, 3, size, size, device=device)

        for i in range(n):
            # 기본 패턴 생성
            center_x, center_y = size // 2, size // 2
            radius = size // 4 + np.random.randint(-size//8, size//8)

            # 원형 패턴
            y, x = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device), indexing='ij')
            dist = torch.sqrt((x - center_x)**2 + (y - center_y)**2)
            circle = (dist < radius).float()

            # 각 채널에 다른 패턴
            images[i, 0] = circle * (0.5 + np.random.random() * 0.5)  # 빨강
            images[i, 1] = (1 - circle) * (0.3 + np.random.random() * 0.4)  # 초록
            images[i, 2] = torch.sin(dist / 10) * 0.3 + 0.5  # 파랑

            # 작은 노이즈 추가
            images[i] += torch.randn_like(images[i]) * noise_level

        return torch.tanh(images)  # [-1, 1] 범위로 정규화

    def create_noisy_images(n, size, noise_level=1.0):
        """노이즈가 많은 이미지들 생성 (OOD용)"""
        # 완전한 가우시안 노이즈
        images = torch.randn(n, 3, size, size, device=device) * noise_level

        # 가끔 이상한 패턴 추가
        for i in range(n):
            if np.random.random() < 0.3:  # 30% 확률로 이상한 패턴
                # 무작위 줄무늬
                stripe_dir = np.random.choice(['horizontal', 'vertical', 'diagonal'])
                if stripe_dir == 'horizontal':
                    for row in range(0, size, 20):
                        images[i, :, row:row+5, :] += np.random.random() * 2 - 1
                elif stripe_dir == 'vertical':
                    for col in range(0, size, 20):
                        images[i, :, :, col:col+5] += np.random.random() * 2 - 1

        return torch.tanh(images)  # [-1, 1] 범위로 정규화

    # ID 데이터: 구조적 패턴
    id_data = create_structured_images(n_samples, image_size, noise_level=0.2)

    # OOD 데이터: 노이즈가 많은 패턴
    ood_data = create_noisy_images(n_samples, image_size, noise_level=0.8)

    return id_data, ood_data


def save_sample_images(id_data, ood_data, save_dir):
    """샘플 이미지들 저장"""
    os.makedirs(save_dir, exist_ok=True)

    # ID 샘플
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    fig.suptitle('Sample Images: ID (Top) vs OOD (Bottom)')

    for i in range(4):
        # ID 이미지
        img_id = (id_data[i].cpu().numpy().transpose(1, 2, 0) + 1) / 2  # [-1,1] -> [0,1]
        axes[0, i].imshow(np.clip(img_id, 0, 1))
        axes[0, i].set_title(f'ID {i+1}')
        axes[0, i].axis('off')

        # OOD 이미지
        img_ood = (ood_data[i].cpu().numpy().transpose(1, 2, 0) + 1) / 2
        axes[1, i].imshow(np.clip(img_ood, 0, 1))
        axes[1, i].set_title(f'OOD {i+1}')
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'sample_images.png'), dpi=150, bbox_inches='tight')
    plt.close()


def demo_statistics_extraction():
    """통계량 추출 데모"""
    print("\n" + "="*50)
    print("통계량 추출 데모")
    print("="*50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Mock 어댑터 생성
    mock_adapter = MockSiTAdapter()

    # 역방향 샘플러 생성
    sampler = SiTReverseSampler(mock_adapter, n_steps=10, device=device)

    # 더미 데이터 생성
    id_data, ood_data = generate_dummy_data(n_samples=4, image_size=64, device=device)

    print(f"[INFO] ID 데이터 형태: {id_data.shape}")
    print(f"[INFO] OOD 데이터 형태: {ood_data.shape}")

    # ID 데이터에서 velocity 경로 추출
    print("\n[INFO] ID 데이터에서 velocity 경로 추출 중...")
    id_velocities = sampler.reverse_sample_with_velocity_path(id_data, show_progress=True)
    print(f"[INFO] 추출된 velocity 시퀀스 길이: {len(id_velocities)}")

    # 기본 통계량 계산
    print("\n[INFO] 기본 통계량 계산 중...")
    id_basic_stats = SiTDiffPathStatistics.compute_velocity_statistics(id_velocities)

    # 확장 통계량 계산
    t_sequence = torch.linspace(0.001, 0.999, len(id_velocities), device=device)
    id_enhanced_stats = SiTEnhancedStatistics.compute_interpolant_statistics(id_velocities, t_sequence)

    print(f"\n[INFO] 계산된 통계량들:")
    print(f"  기본 통계량: {len(id_basic_stats)}개")
    for name, values in id_basic_stats.items():
        print(f"    {name}: 평균={values.mean():.3f}, 표준편차={values.std():.3f}")

    print(f"  확장 통계량: {len(id_enhanced_stats)}개")
    for name, values in id_enhanced_stats.items():
        print(f"    {name}: 평균={values.mean():.3f}, 표준편차={values.std():.3f}")

    return id_basic_stats, id_enhanced_stats


def demo_full_pipeline():
    """전체 파이프라인 데모"""
    print("\n" + "="*50)
    print("전체 파이프라인 데모")
    print("="*50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Mock 모델들 생성
    mock_adapter = MockSiTAdapter()
    mock_vae = MockVAE(device)

    # SiT-DiffPath 시스템 생성
    sit_diffpath = SiTDiffPathOOD(
        sit_adapter=mock_adapter,
        n_steps=15,
        use_enhanced=True,
        device=device
    )

    print(f"[INFO] 시스템 초기화 완료")

    # 더미 데이터 생성
    print(f"\n[INFO] 더미 데이터 생성 중...")
    id_train, ood_test = generate_dummy_data(n_samples=12, image_size=128, device=device)
    id_test, _ = generate_dummy_data(n_samples=8, image_size=128, device=device)

    # 샘플 이미지 저장
    os.makedirs("./demo_results", exist_ok=True)
    save_sample_images(id_train, ood_test, "./demo_results")
    print(f"[INFO] 샘플 이미지 저장: ./demo_results/sample_images.png")

    # 모델 학습
    print(f"\n[INFO] ID 데이터로 모델 학습 중...")
    sit_diffpath.fit(
        id_train_images=id_train,
        space="latent",
        vae=mock_vae,
        batch_size=4,
        show_progress=True
    )

    print(f"[INFO] 모델 학습 완료!")
    print(f"[INFO] 사용 가능한 방법들: {sit_diffpath._get_available_methods()}")

    # 점수 계산
    print(f"\n[INFO] OOD 점수 계산 중...")

    methods = ["1d", "6d", "enhanced"]
    results = {}

    for method in methods:
        if method not in sit_diffpath._get_available_methods():
            print(f"[WARNING] {method} 방법을 사용할 수 없습니다.")
            continue

        print(f"  {method} 방법으로 점수 계산 중...")

        # ID 테스트 점수
        id_scores = sit_diffpath.score(
            id_test, space="latent", vae=mock_vae, method=method, batch_size=4
        )

        # OOD 점수
        ood_scores = sit_diffpath.score(
            ood_test, space="latent", vae=mock_vae, method=method, batch_size=4
        )

        # 성능 평가
        metrics = compute_ood_metrics(id_scores, ood_scores)
        results[method] = {
            'id_scores': id_scores,
            'ood_scores': ood_scores,
            'metrics': metrics
        }

        print(f"    AUROC: {metrics['auroc']:.3f}")
        print(f"    FPR95: {metrics['fpr95']:.3f}")

    # 결과 시각화
    print(f"\n[INFO] 결과 시각화 중...")
    for method, result in results.items():
        plot_path = f"./demo_results/{method}_distribution.png"
        plot_score_distribution(
            result['id_scores'], result['ood_scores'], plot_path,
            title=f"SiT-DiffPath {method.upper()} Method (Demo)"
        )
        print(f"[INFO] 저장: {plot_path}")

    # 모델 저장
    model_path = "./demo_results/demo_model.pkl"
    sit_diffpath.save_model(model_path)
    print(f"[INFO] 모델 저장: {model_path}")

    return results


def main():
    print("="*70)
    print("SiT-DiffPath 시스템 데모")
    print("="*70)
    print("이 데모는 더미 데이터를 사용하여 SiT-DiffPath의 전체 워크플로우를 보여줍니다.")
    print("실제 SiT 모델이나 VAE 없이도 시스템의 작동 방식을 확인할 수 있습니다.")

    try:
        # 1. 통계량 추출 데모
        basic_stats, enhanced_stats = demo_statistics_extraction()

        # 2. 전체 파이프라인 데모
        results = demo_full_pipeline()

        # 3. 결과 요약
        print("\n" + "="*70)
        print("데모 결과 요약")
        print("="*70)

        best_method = max(results.keys(), key=lambda x: results[x]['metrics']['auroc'])
        best_auroc = results[best_method]['metrics']['auroc']

        print(f"최고 성능 방법: {best_method.upper()}")
        print(f"최고 AUROC: {best_auroc:.3f}")

        print(f"\n생성된 파일들:")
        print(f"  - ./demo_results/sample_images.png: 샘플 이미지들")
        for method in results.keys():
            print(f"  - ./demo_results/{method}_distribution.png: {method.upper()} 점수 분포")
        print(f"  - ./demo_results/demo_model.pkl: 학습된 모델")

        print(f"\n[INFO] 데모 완료! 🎉")
        print(f"[INFO] 실제 데이터로 실험하려면 examples/basic_usage.py를 참고하세요.")

    except Exception as e:
        print(f"\n[ERROR] 데모 실행 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()