# CLAUDE.md

이 파일은 Claude Code (claude.ai/code)가 이 리포지토리에서 작업할 때 참고할 가이드를 제공합니다.

## 프로젝트 개요

이 프로젝트는 NeurIPS 2024 논문 "Out-of-Distribution Detection with a Single Unconditional Diffusion Model"의 공식 **DiffPath** 구현체입니다. 확산 모델 경로의 1차 및 2차 미분(변화율과 곡률)을 분석하여 분포 외 샘플을 탐지하는 프로젝트입니다.

코드베이스는 OpenAI의 improved-diffusion 프레임워크를 기반으로 하며, 조건부가 아닌 확산 모델을 사용한 OOD 탐지에 초점을 맞춥니다.

## 아키텍처

### 핵심 구성 요소

- `improved_diffusion/` - 메인 확산 프레임워크 (OpenAI의 improved-diffusion 기반)
  - `gaussian_diffusion.py` - 핵심 확산 프로세스 구현
  - `unet.py` - U-Net 모델 아키텍처
  - `script_util.py` - 모델 생성 유틸리티
  - `train_util.py` - 훈련 루프 구현
  - `respace.py` - DDIM 샘플링 및 타임스텝 관리

- `ood_utils.py` - 데이터 로딩 및 MPI 병렬화를 위한 OOD 전용 유틸리티
- `configs/` - 다양한 모델 설정을 위한 YAML 구성 파일
  - `celeba_model_config.yaml` - CelebA 32x32 모델 설정
  - `imagenet_model_config.yaml` - ImageNet 64x64 모델 설정

### 주요 스크립트

- `train.py` - YAML 설정 지원으로 확산 모델 훈련
- `save_train_statistics.py` - 훈련 데이터에 대한 확산 경로 통계 계산 및 저장
- `save_test_statistics.py` - 테스트 데이터에 대한 확산 경로 통계 계산 및 저장
- `eval_6d.py` - 6차원 경로 특성을 사용한 OOD 탐지 수행
- `eval_1d.py` - 1차원 경로 특성을 사용한 OOD 탐지 수행

## 개발 명령어

### 환경 설정
```bash
conda create --name diffpath python=3.8
pip install -r requirements.txt
```

### 훈련
```bash
python train.py --config configs/celeba_model_config.yaml --data_dir /path/to/dataset --dataset celeba --batch_size 64 --lr 1e-4
```

### 통계 계산
```bash
# 훈련 통계
python save_train_statistics.py --model celeba --data_dir /path/to/data --dataset cifar10 --model_path /path/to/checkpoint --config configs/celeba_model_config.yaml --batch_size 256 --n_ddim_steps 10 --device 0

# 테스트 통계
python save_test_statistics.py --model celeba --data_dir /path/to/data --dataset svhn --model_path /path/to/checkpoint --config configs/celeba_model_config.yaml --batch_size 256 --n_ddim_steps 10 --device 0
```

### OOD 평가
```bash
# 6D 평가 (권장)
python eval_6d.py --model celeba --in_dist cifar10 --out_of_dist svhn --n_ddim_steps 10

# 1D 평가
python eval_1d.py --model celeba --in_dist cifar10 --out_of_dist svhn --n_ddim_steps 10
```

## 주요 구현 세부사항

- 결정론적 확산 경로를 위한 DDIM 샘플링 사용
- 다중 GPU에서 분산 처리를 위한 MPI 지원
- YAML 파일을 이용한 설정 기반 접근법
- 6차원 특성으로 계산되는 통계: [eps, eps_sq, eps_cb, deps_dt, deps_dt_sq, deps_dt_cb]
- 다양한 데이터셋 지원: CelebA, CIFAR10, SVHN, DTD, CIFAR100
- `.pt` 형식의 모델 체크포인트 지원

## 모델 체크포인트

- CelebA 32x32: HuggingFace에서 다운로드 또는 `wget https://huggingface.co/ajrheng/diffpath/resolve/main/celeba_ema_0.9999_499999.pt` 사용
- ImageNet 64x64: OpenAI의 improved-diffusion 리포지토리에서 다운로드

## 통계 저장

- 훈련 통계 저장 위치: `train_statistics_{model}_model/ddim{steps}/`
- 테스트 통계 저장 위치: `test_statistics_{model}_model/ddim{steps}/`
- 형식: 확산 경로 특성을 포함하는 `.npz` 파일