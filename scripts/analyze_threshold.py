#!/usr/bin/env python3
"""
Threshold tuning analysis from closed-loop session logs.

This script analyzes session logs to recommend optimal confidence thresholds:
1. Plots confidence distributions for successful/forced trials
2. Analyzes false-positive rate vs threshold
3. Recommends optimal threshold based on accuracy/speed tradeoff
4. Generates calibration report

Usage:
    python scripts/analyze_threshold.py --session logs/session_subjectB_thresh005.json
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import json
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def analyze_session_log(session_log_path):
    """
    Analyze session log and recommend threshold.
    
    Returns
    -------
    dict
        Analysis results with recommendations
    """
    with open(session_log_path, 'r') as f:
        session_data = json.load(f)
    
    trials = session_data['trials']
    parameters = session_data['parameters']
    summary = session_data['summary']
    
    logger.info(f"Analyzing session log: {session_log_path}")
    logger.info(f"Subject: {summary['subject']}, Trials: {summary['n_trials']}")
    logger.info(f"Current threshold: {parameters['confidence_threshold']}")
    logger.info(f"Current success rate: {summary['success_rate']:.1%}")
    
    # Extract confidence metrics
    successful_trials = [t for t in trials if t.get('success')]
    forced_trials = [t for t in trials if t.get('forced')]
    
    min_confs_success = [t['min_confidence'] for t in successful_trials]
    min_confs_forced = [t['min_confidence'] for t in forced_trials]
    
    row_confs = [t['row_confidence'] for t in trials if 'row_confidence' in t]
    col_confs = [t['col_confidence'] for t in trials if 'col_confidence' in t]
    min_confs = [t['min_confidence'] for t in trials if 'min_confidence' in t]
    avg_confs = [t['avg_confidence'] for t in trials if 'avg_confidence' in t]
    
    # Analyze threshold sweep
    thresholds = np.linspace(0.0, 1.0, 51)
    success_rates = []
    avg_cycles = []
    
    for thresh in thresholds:
        # Count how many trials would succeed with this threshold
        successes = sum(1 for t in trials if t['min_confidence'] >= thresh)
        success_rate = successes / len(trials) if trials else 0
        success_rates.append(success_rate)
        
        # Estimate avg cycles (assuming confirmation needed above threshold)
        # This is simplified - real cycles depend on confirmation logic
        avg_cycle = 2.0 if success_rate > 0 else 3.0  # Placeholder
        avg_cycles.append(avg_cycle)
    
    # Find optimal threshold (maximize success rate while keeping forced decisions low)
    # Target: 90% success rate or best achievable
    target_success_rate = 0.90
    
    # Find threshold that gives closest to target success rate
    idx_optimal = np.argmin([abs(sr - target_success_rate) for sr in success_rates])
    optimal_threshold = thresholds[idx_optimal]
    optimal_success_rate = success_rates[idx_optimal]
    
    # Also find conservative threshold (95th percentile of forced trial confidences)
    if min_confs_forced:
        conservative_threshold = np.percentile(min_confs_forced, 95)
    else:
        conservative_threshold = np.percentile(min_confs, 25)
    
    # And aggressive threshold (25th percentile of successful trial confidences)
    if min_confs_success:
        aggressive_threshold = np.percentile(min_confs_success, 25)
    else:
        aggressive_threshold = np.percentile(min_confs, 75)
    
    logger.info(f"\nConfidence distribution:")
    logger.info(f"  All trials - Min confidence: {np.mean(min_confs):.3f} ± {np.std(min_confs):.3f}")
    logger.info(f"  Successful trials: {np.mean(min_confs_success):.3f} ± {np.std(min_confs_success):.3f}" if min_confs_success else "  No successful trials")
    logger.info(f"  Forced trials: {np.mean(min_confs_forced):.3f} ± {np.std(min_confs_forced):.3f}" if min_confs_forced else "  No forced trials")
    
    logger.info(f"\nThreshold recommendations:")
    logger.info(f"  Aggressive (fast, more false moves): {aggressive_threshold:.3f}")
    logger.info(f"  Balanced (recommended): {optimal_threshold:.3f} (est. {optimal_success_rate:.1%} success)")
    logger.info(f"  Conservative (slow, fewer false moves): {conservative_threshold:.3f}")
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Confidence distributions
    ax = axes[0, 0]
    if min_confs_success:
        ax.hist(min_confs_success, bins=20, alpha=0.5, label='Successful', color='green', edgecolor='black')
    if min_confs_forced:
        ax.hist(min_confs_forced, bins=20, alpha=0.5, label='Forced', color='red', edgecolor='black')
    ax.axvline(parameters['confidence_threshold'], color='blue', linestyle='--', linewidth=2, label=f"Current ({parameters['confidence_threshold']:.3f})")
    ax.axvline(optimal_threshold, color='purple', linestyle='--', linewidth=2, label=f"Recommended ({optimal_threshold:.3f})")
    ax.set_xlabel('Min Confidence (min of row/col)')
    ax.set_ylabel('Frequency')
    ax.set_title('Confidence Distribution by Trial Type')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 2. Row vs Col confidence
    ax = axes[0, 1]
    colors = ['green' if t.get('success') else 'red' for t in trials]
    ax.scatter(row_confs, col_confs, c=colors, alpha=0.6, s=80, edgecolors='black')
    ax.plot([0, 1.5], [0, 1.5], 'k--', alpha=0.3, label='Equal confidence')
    ax.axhline(parameters['confidence_threshold'], color='blue', linestyle='--', alpha=0.5)
    ax.axvline(parameters['confidence_threshold'], color='blue', linestyle='--', alpha=0.5)
    ax.set_xlabel('Row Confidence')
    ax.set_ylabel('Col Confidence')
    ax.set_title('Row vs Col Confidence\n(Green=Success, Red=Forced)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 3. Success rate vs threshold
    ax = axes[1, 0]
    ax.plot(thresholds, success_rates, 'b-', linewidth=2)
    ax.axvline(parameters['confidence_threshold'], color='blue', linestyle='--', label='Current')
    ax.axvline(aggressive_threshold, color='orange', linestyle='--', label='Aggressive')
    ax.axvline(optimal_threshold, color='purple', linestyle='--', label='Balanced')
    ax.axvline(conservative_threshold, color='red', linestyle='--', label='Conservative')
    ax.axhline(target_success_rate, color='green', linestyle=':', alpha=0.5, label=f'{target_success_rate:.0%} target')
    ax.set_xlabel('Confidence Threshold')
    ax.set_ylabel('Success Rate')
    ax.set_title('Success Rate vs Threshold')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    # 4. Trial timeline
    ax = axes[1, 1]
    trial_nums = [t['trial'] for t in trials]
    min_confs_timeline = [t['min_confidence'] for t in trials]
    success_markers = ['o' if t.get('success') else 'x' for t in trials]
    
    for i, (tn, mc, marker) in enumerate(zip(trial_nums, min_confs_timeline, success_markers)):
        color = 'green' if marker == 'o' else 'red'
        ax.plot(tn, mc, marker, markersize=10, color=color, alpha=0.7)
    
    ax.axhline(parameters['confidence_threshold'], color='blue', linestyle='--', linewidth=2, label='Current threshold')
    ax.axhline(optimal_threshold, color='purple', linestyle='--', linewidth=2, label='Recommended')
    ax.set_xlabel('Trial Number')
    ax.set_ylabel('Min Confidence')
    ax.set_title('Confidence Timeline\n(○=Success, ✗=Forced)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = session_log_path.replace('.json', '_analysis.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    logger.info(f"\nAnalysis plot saved to: {plot_path}")
    
    # Generate calibration recommendations
    calibration = {
        'current_threshold': parameters['confidence_threshold'],
        'current_success_rate': summary['success_rate'],
        'current_forced_rate': summary['forced_rate'],
        'recommended_thresholds': {
            'aggressive': {
                'value': float(aggressive_threshold),
                'description': 'Fast responses, higher false-move risk',
                'estimated_success_rate': float(success_rates[np.argmin([abs(t - aggressive_threshold) for t in thresholds])])
            },
            'balanced': {
                'value': float(optimal_threshold),
                'description': 'Balanced speed/accuracy tradeoff',
                'estimated_success_rate': float(optimal_success_rate)
            },
            'conservative': {
                'value': float(conservative_threshold),
                'description': 'Slower but more reliable, lower false-move risk',
                'estimated_success_rate': float(success_rates[np.argmin([abs(t - conservative_threshold) for t in thresholds])])
            }
        },
        'confidence_statistics': {
            'successful_trials': {
                'mean': float(np.mean(min_confs_success)) if min_confs_success else 0.0,
                'std': float(np.std(min_confs_success)) if min_confs_success else 0.0,
                'min': float(np.min(min_confs_success)) if min_confs_success else 0.0,
                'percentile_25': float(np.percentile(min_confs_success, 25)) if min_confs_success else 0.0,
                'percentile_75': float(np.percentile(min_confs_success, 75)) if min_confs_success else 0.0
            },
            'forced_trials': {
                'mean': float(np.mean(min_confs_forced)) if min_confs_forced else 0.0,
                'std': float(np.std(min_confs_forced)) if min_confs_forced else 0.0,
                'max': float(np.max(min_confs_forced)) if min_confs_forced else 0.0,
                'percentile_75': float(np.percentile(min_confs_forced, 75)) if min_confs_forced else 0.0,
                'percentile_95': float(np.percentile(min_confs_forced, 95)) if min_confs_forced else 0.0
            }
        }
    }
    
    return calibration


def main():
    parser = argparse.ArgumentParser(description='Analyze session log and tune confidence threshold')
    parser.add_argument('--session', type=str, required=True, help='Path to session log JSON')
    parser.add_argument('--output', type=str, default=None, help='Output path for calibration JSON')
    
    args = parser.parse_args()
    
    if not Path(args.session).exists():
        logger.error(f"Session log not found: {args.session}")
        return
    
    # Analyze
    calibration = analyze_session_log(args.session)
    
    # Save calibration
    output_path = args.output or args.session.replace('.json', '_calibration.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(calibration, f, indent=2)
    
    logger.info(f"Calibration data saved to: {output_path}")
    
    # Print recommendation
    logger.info(f"\n{'='*60}")
    logger.info(f"CALIBRATION RECOMMENDATION")
    logger.info(f"{'='*60}")
    logger.info(f"Use threshold: {calibration['recommended_thresholds']['balanced']['value']:.3f}")
    logger.info(f"Expected success rate: {calibration['recommended_thresholds']['balanced']['estimated_success_rate']:.1%}")
    logger.info(f"\nCommand to run with new threshold:")
    logger.info(f"python scripts/closed_loop_session.py --subject <SUBJECT> --confidence-threshold {calibration['recommended_thresholds']['balanced']['value']:.3f}")
    logger.info(f"{'='*60}")


if __name__ == '__main__':
    main()
