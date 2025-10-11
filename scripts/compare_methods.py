"""
compare_methods.py
sit_diffpath_v2와 diffpath-1의 결과를 자동으로 비교하고 리포트 생성
"""
import os
import sys
import json
import re
import argparse
import numpy as np
from typing import Dict, List
from pathlib import Path


def parse_sit_v2_results(results_dir: str) -> Dict:
    """sit_diffpath_v2 결과 파싱"""
    results_file = os.path.join(results_dir, "results.json")

    if not os.path.exists(results_file):
        print(f"⚠️  Warning: {results_file} not found")
        return {}

    with open(results_file, 'r') as f:
        results = json.load(f)

    return results


def parse_diffpath1_results(results_file: str) -> Dict:
    """diffpath-1 텍스트 출력 파싱"""
    if not os.path.exists(results_file):
        print(f"⚠️  Warning: {results_file} not found")
        return {}

    with open(results_file, 'r') as f:
        content = f.read()

    # "DiffPath 6D AUROC: 0.XXX" 패턴 추출
    pattern = r"DiffPath 6D AUROC:\s*([\d.]+)"
    match = re.search(pattern, content)

    if match:
        auroc = float(match.group(1))
        return {'auroc': auroc}
    else:
        print(f"⚠️  Warning: Could not parse AUROC from {results_file}")
        return {}


def generate_comparison_report(
    scenario1_results: Dict,
    scenario2_results: Dict,
    scenario3_results: Dict,
    output_file: str
):
    """비교 리포트 생성"""

    report = []
    report.append("# Fair Comparison Results")
    report.append("## sit_diffpath_v2 vs diffpath-1\n")
    report.append(f"**Generated**: {Path().absolute()}\n")
    report.append("---\n")

    # ========================================
    # Scenario 1: Baseline Comparison
    # ========================================
    report.append("## Scenario 1: Baseline Comparison (Phase 1 only)\n")
    report.append("**Configuration**:")
    report.append("- sit_diffpath_v2: Phase 1 only (S^(1), S^(2))")
    report.append("- diffpath-1: 6D features")
    report.append("- n_steps: 15")
    report.append("- max_samples: 2000\n")

    if scenario1_results:
        sit_v2 = scenario1_results.get('sit_v2', {})
        dp1 = scenario1_results.get('diffpath1', {})

        report.append("### Results (CIFAR-10 vs CIFAR-100)\n")
        report.append("| Method | AUROC | FPR95 | Time (s) |")
        report.append("|--------|-------|-------|----------|")

        sit_auroc = sit_v2.get('auroc', 'N/A')
        sit_fpr95 = sit_v2.get('fpr95', 'N/A')
        sit_time = sit_v2.get('inference_time', 'N/A')

        dp1_auroc = dp1.get('auroc', 'N/A')

        report.append(f"| SiT-DiffPath v2 | {sit_auroc:.4f} | {sit_fpr95:.4f} | {sit_time:.2f} |")
        report.append(f"| DiffPath-1 | {dp1_auroc:.4f} | - | - |")

        # Difference
        if isinstance(sit_auroc, float) and isinstance(dp1_auroc, float):
            diff = sit_auroc - dp1_auroc
            winner = "✅ SiT-v2" if diff > 0 else "✅ DiffPath-1"
            report.append(f"\n**Δ AUROC**: {diff:+.4f} ({winner})\n")
    else:
        report.append("⚠️  No results available\n")

    # ========================================
    # Scenario 2: Full Capability
    # ========================================
    report.append("\n---\n")
    report.append("## Scenario 2: Full Capability Comparison\n")
    report.append("**Configuration**:")
    report.append("- sit_diffpath_v2: Phase 1 + Phase 2 + Divergence")
    report.append("- diffpath-1: 6D features (same as Scenario 1)")
    report.append("- n_steps: 15")
    report.append("- max_samples: 2000\n")

    if scenario2_results:
        sit_v2 = scenario2_results.get('sit_v2', {})
        dp1 = scenario2_results.get('diffpath1', {})

        report.append("### Results (CIFAR-10 vs CIFAR-100)\n")
        report.append("| Method | AUROC | FPR95 | Time (s) |")
        report.append("|--------|-------|-------|----------|")

        sit_auroc = sit_v2.get('auroc', 'N/A')
        sit_fpr95 = sit_v2.get('fpr95', 'N/A')
        sit_time = sit_v2.get('inference_time', 'N/A')

        dp1_auroc = dp1.get('auroc', 'N/A')

        report.append(f"| SiT-DiffPath v2 | {sit_auroc:.4f} | {sit_fpr95:.4f} | {sit_time:.2f} |")
        report.append(f"| DiffPath-1 | {dp1_auroc:.4f} | - | - |")

        # Difference
        if isinstance(sit_auroc, float) and isinstance(dp1_auroc, float):
            diff = sit_auroc - dp1_auroc
            winner = "✅ SiT-v2" if diff > 0 else "✅ DiffPath-1"
            report.append(f"\n**Δ AUROC**: {diff:+.4f} ({winner})\n")
    else:
        report.append("⚠️  No results available\n")

    # ========================================
    # Scenario 3: Multi-OOD
    # ========================================
    report.append("\n---\n")
    report.append("## Scenario 3: Multi-OOD Evaluation\n")
    report.append("**Configuration**: Full capability on multiple OOD datasets\n")

    if scenario3_results:
        report.append("### Results Summary\n")
        report.append("| OOD Dataset | SiT-v2 AUROC | DiffPath-1 AUROC | Δ AUROC |")
        report.append("|-------------|--------------|------------------|---------|")

        for ood_name, results in scenario3_results.items():
            sit_auroc = results.get('sit_v2', {}).get('auroc', 0)
            dp1_auroc = results.get('diffpath1', {}).get('auroc', 0)
            diff = sit_auroc - dp1_auroc

            report.append(f"| {ood_name} | {sit_auroc:.4f} | {dp1_auroc:.4f} | {diff:+.4f} |")

        report.append("")
    else:
        report.append("⚠️  No results available\n")

    # ========================================
    # Summary and Conclusion
    # ========================================
    report.append("\n---\n")
    report.append("## Summary\n")
    report.append("### Key Findings\n")

    # Scenario 1 분석
    if scenario1_results:
        sit_v2 = scenario1_results.get('sit_v2', {})
        dp1 = scenario1_results.get('diffpath1', {})

        if 'auroc' in sit_v2 and 'auroc' in dp1:
            diff_s1 = sit_v2['auroc'] - dp1['auroc']

            if abs(diff_s1) < 0.01:
                report.append("1. **Scenario 1 (Baseline)**: 두 방법의 성능이 거의 동일 (차이 < 0.01)")
            elif diff_s1 > 0:
                report.append(f"1. **Scenario 1 (Baseline)**: SiT-v2가 {diff_s1:.3f} 높은 AUROC (Phase 1만으로도 우수)")
            else:
                report.append(f"1. **Scenario 1 (Baseline)**: DiffPath-1이 {-diff_s1:.3f} 높은 AUROC")

    # Scenario 2 분석
    if scenario2_results:
        sit_v2 = scenario2_results.get('sit_v2', {})
        dp1 = scenario2_results.get('diffpath1', {})

        if 'auroc' in sit_v2 and 'auroc' in dp1:
            diff_s2 = sit_v2['auroc'] - dp1['auroc']

            # Scenario 1과 비교
            if scenario1_results:
                sit_v2_s1 = scenario1_results.get('sit_v2', {}).get('auroc', 0)
                improvement = sit_v2['auroc'] - sit_v2_s1

                if improvement > 0.02:
                    report.append(f"2. **Scenario 2 (Full)**: Phase 2 features가 {improvement:.3f} 성능 향상 제공")
                else:
                    report.append(f"2. **Scenario 2 (Full)**: Phase 2 features의 효과 미미 ({improvement:+.3f})")

    # Scenario 3 분석
    if scenario3_results:
        report.append("3. **Scenario 3 (Multi-OOD)**: 다양한 OOD 데이터셋에서의 일반화 성능 확인됨")

    report.append("\n### Recommendations\n")
    report.append("- 실험 결과에 따라 적절한 방법 선택")
    report.append("- 계산 비용 vs 성능 트레이드오프 고려")
    report.append("- 추가 OOD 데이터셋으로 검증 권장\n")

    # ========================================
    # 파일 저장
    # ========================================
    report_content = "\n".join(report)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_content)

    print(f"✅ Comparison report saved to: {output_file}")

    # 콘솔 출력
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    print(report_content)


def main():
    parser = argparse.ArgumentParser(description="Compare sit_diffpath_v2 and diffpath-1 results")
    parser.add_argument('--scenario1_dir', type=str, required=True)
    parser.add_argument('--scenario2_dir', type=str, required=True)
    parser.add_argument('--scenario3_dir', type=str, required=True)
    parser.add_argument('--output_file', type=str, default='comparison_report.md')

    args = parser.parse_args()

    # ========================================
    # 결과 파싱
    # ========================================

    # Scenario 1
    scenario1_results = {}
    if os.path.exists(args.scenario1_dir):
        scenario1_results['sit_v2'] = parse_sit_v2_results(
            os.path.join(args.scenario1_dir, 'sit_v2_results_cifar100')
        )
        scenario1_results['diffpath1'] = parse_diffpath1_results(
            os.path.join(args.scenario1_dir, 'diffpath1_results_cifar100.txt')
        )

    # Scenario 2
    scenario2_results = {}
    if os.path.exists(args.scenario2_dir):
        scenario2_results['sit_v2'] = parse_sit_v2_results(
            os.path.join(args.scenario2_dir, 'sit_v2_results_cifar100')
        )
        # diffpath-1은 Scenario 1과 동일
        scenario2_results['diffpath1'] = scenario1_results.get('diffpath1', {})

    # Scenario 3
    scenario3_results = {}
    if os.path.exists(args.scenario3_dir):
        # SVHN
        scenario3_results['SVHN'] = {
            'sit_v2': parse_sit_v2_results(
                os.path.join(args.scenario3_dir, 'sit_v2_results_svhn')
            ),
            'diffpath1': parse_diffpath1_results(
                os.path.join(args.scenario3_dir, 'diffpath1_results_svhn.txt')
            )
        }

    # ========================================
    # 리포트 생성
    # ========================================
    generate_comparison_report(
        scenario1_results,
        scenario2_results,
        scenario3_results,
        args.output_file
    )


if __name__ == '__main__':
    main()
