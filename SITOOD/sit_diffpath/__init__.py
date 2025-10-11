"""
SiT-DiffPath: SiT 모델 기반 DiffPath OOD 탐지 시스템

이 패키지는 Scalable Interpolant Transformer (SiT) 모델을 사용하여
DiffPath 방법론을 구현한 Out-of-Distribution 탐지 시스템입니다.

핵심 구성요소:
- SiTReverseSampler: SiT 모델용 역방향 샘플링 및 velocity 경로 추출
- SiTDiffPathStatistics: velocity 기반 DiffPath 통계량 계산
- SiTDiffPathOOD: 통합 OOD 탐지 시스템
"""

__version__ = "0.1.0"
__author__ = "SiTOOD Team"

from .core.reverse_sampler import SiTReverseSampler
from .core.statistics import SiTDiffPathStatistics, SiTEnhancedStatistics
from .core.ood_system import SiTDiffPathOOD
from .utils.data_utils import load_dataset, prepare_batch
from .utils.eval_utils import compute_ood_metrics, bootstrap_auc

__all__ = [
    "SiTReverseSampler",
    "SiTDiffPathStatistics",
    "SiTEnhancedStatistics",
    "SiTDiffPathOOD",
    "load_dataset",
    "prepare_batch",
    "compute_ood_metrics",
    "bootstrap_auc"
]