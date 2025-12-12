#!/usr/bin/env python3
"""
Closed-loop P300 cursor control session simulator with detailed logging.

This script simulates a real closed-loop BCI session where:
1. User attempts to select specific targets
2. System provides feedback after each decision
3. All trial data is logged for threshold tuning
4. Session statistics are computed

Usage:
    python scripts/closed_loop_session.py --subject B --n-trials 20 --output logs/session_subjectB.json
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import json
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_subject, extract_stimulus_events, generate_epoch_iterator
from src.preprocess import preprocess_epoch
from src.classifier import P300Classifier
from src.utils import (
    aggregate_probabilities_improved,
    select_direction_with_confidence,
    apply_confirmation_logic,
    ensure_dir
)

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# 6x6 character grid for Wads2004
CHARACTER_GRID = [
    ['A', 'B', 'C', 'D', 'E', 'F'],
    ['G', 'H', 'I', 'J', 'K', 'L'],
    ['M', 'N', 'O', 'P', 'Q', 'R'],
    ['S', 'T', 'U', 'V', 'W', 'X'],
    ['Y', 'Z', '1', '2', '3', '4'],
    ['5', '6', '7', '8', '9', '_']
]


def char_idx_to_char(char_idx):
    """Convert character index (0-35) to character."""
    if 0 <= char_idx < 36:
        row = char_idx // 6
        col = char_idx % 6
        return CHARACTER_GRID[row][col]
    return '?'


def load_model_and_picks(model_path: str, cv_path: str):
    """Load classifier model and channel picks from CV JSON."""
    clf = P300Classifier.load(model_path)
    
    with open(cv_path, 'r') as f:
        cv_data = json.load(f)
    
    picks = cv_data.get('picks', None)
    if picks is None:
        picks = 'all'
    
    return clf, picks


def simulate_closed_loop_trial(
    trial_idx,
    clf,
    events,
    raw_dict,
    picks,
    aggregation_method='top_k_mean',
    top_k=10,
    normalize=True,
    confidence_method='max_difference',
    confidence_threshold=0.05,
    required_confirmations=2,
    max_cycles=3
):
    """
    Simulate one closed-loop trial with detailed logging.
    
    Returns
    -------
    dict
        Detailed trial log with all cycles, probabilities, and decision process
    """
    # Generate epochs for this trial
    epoch_gen = generate_epoch_iterator(raw_dict, events, tmin=-0.2, tmax=0.8, picks=picks)
    
    epochs = []
    for i, (epoch, metadata) in enumerate(epoch_gen):
        epochs.append(epoch)
    
    if len(epochs) == 0:
        return {
            'trial': trial_idx,
            'success': False,
            'reason': 'no_valid_epochs',
            'cycles': []
        }
    
    X = np.stack(epochs, axis=0)
    
    # Preprocess all epochs
    X_processed = []
    for epoch in X:
        epoch_prep, _ = preprocess_epoch(epoch, raw_dict['sfreq'], target_sfreq=128)
        X_processed.append(epoch_prep)
    X = np.stack(X_processed, axis=0)
    
    # Predict probabilities
    probs = clf.predict_proba(X)
    if probs.ndim == 2:
        probs = probs[:, 1]
    
    # Map probabilities to events
    event_probs = {}
    for epoch_idx in range(len(epochs)):
        if epoch_idx < len(events):
            event_probs[epoch_idx] = probs[epoch_idx]
    
    # Group by stimulus (events format: onset, stim_id, row_or_col, target)
    stim_probs = defaultdict(list)
    for event_idx, (onset, stim_id, row_or_col, target) in enumerate(events):
        if event_idx in event_probs:
            stim_probs[stim_id].append(event_probs[event_idx])
    
    # Simulate multi-cycle decision with detailed logging
    previous_predictions = []
    cycle_logs = []
    final_decision = None
    
    for cycle in range(1, max_cycles + 1):
        # Aggregate probabilities
        aggregated = aggregate_probabilities_improved(
            stim_probs,
            method=aggregation_method,
            top_k=top_k,
            normalize=normalize
        )
        
        # Separate row/col scores
        row_scores = {sid: aggregated[sid] for sid in aggregated if sid < 6}
        col_scores = {sid: aggregated[sid] for sid in aggregated if sid >= 6}
        
        # Select direction with confidence
        pred_row, pred_col, row_conf, col_conf, meets_threshold = select_direction_with_confidence(
            row_scores,
            col_scores,
            method=confidence_method,
            threshold=confidence_threshold
        )
        
        current_prediction = (pred_row, pred_col, row_conf, col_conf, meets_threshold)
        
        # Apply confirmation logic
        confirmed_row, confirmed_col, is_confirmed = apply_confirmation_logic(
            current_prediction,
            previous_predictions,
            required_confirmations=required_confirmations
        )
        
        # Log this cycle
        cycle_log = {
            'cycle': cycle,
            'row_scores': {int(k): float(v) for k, v in row_scores.items()},
            'col_scores': {int(k): float(v) for k, v in col_scores.items()},
            'pred_row': int(pred_row),
            'pred_col': int(pred_col),
            'row_confidence': float(row_conf),
            'col_confidence': float(col_conf),
            'meets_threshold': bool(meets_threshold),
            'is_confirmed': bool(is_confirmed),
            'confirmed_row': int(confirmed_row) if confirmed_row >= 0 else None,
            'confirmed_col': int(confirmed_col) if confirmed_col >= 0 else None
        }
        cycle_logs.append(cycle_log)
        
        if is_confirmed:
            # Compute character index
            col_offset = confirmed_col - 6
            char_idx = confirmed_row * 6 + col_offset
            char = char_idx_to_char(char_idx)
            
            final_decision = {
                'trial': trial_idx,
                'pred_row': int(confirmed_row),
                'pred_col': int(confirmed_col),
                'char_idx': int(char_idx),
                'character': char,
                'row_confidence': float(row_conf),
                'col_confidence': float(col_conf),
                'min_confidence': float(min(row_conf, col_conf)),
                'max_confidence': float(max(row_conf, col_conf)),
                'avg_confidence': float((row_conf + col_conf) / 2),
                'cycles_used': cycle,
                'success': True,
                'forced': False,
                'cycles': cycle_logs
            }
            break
        
        previous_predictions.append(current_prediction)
    
    # If no confirmation, force decision from last cycle
    if final_decision is None:
        pred_row, pred_col, row_conf, col_conf, meets_threshold = previous_predictions[-1]
        col_offset = pred_col - 6 if pred_col >= 6 else 0
        char_idx = pred_row * 6 + col_offset if pred_row >= 0 else -1
        char = char_idx_to_char(char_idx) if char_idx >= 0 else '?'
        
        final_decision = {
            'trial': trial_idx,
            'pred_row': int(pred_row),
            'pred_col': int(pred_col),
            'char_idx': int(char_idx),
            'character': char,
            'row_confidence': float(row_conf),
            'col_confidence': float(col_conf),
            'min_confidence': float(min(row_conf, col_conf)),
            'max_confidence': float(max(row_conf, col_conf)),
            'avg_confidence': float((row_conf + col_conf) / 2),
            'cycles_used': max_cycles,
            'success': meets_threshold,
            'forced': True,
            'cycles': cycle_logs
        }
    
    return final_decision


def run_closed_loop_session(
    subject: str,
    model_path: str,
    cv_path: str,
    n_trials: int = 20,
    aggregation_method='top_k_mean',
    top_k=10,
    normalize=True,
    confidence_method='max_difference',
    confidence_threshold=0.05,
    required_confirmations=2,
    max_cycles=3
):
    """
    Run a closed-loop BCI session.
    
    Returns
    -------
    dict
        Session results with all trials and summary statistics
    """
    logger.info(f"Starting closed-loop session for Subject {subject}")
    logger.info(f"  Model: {model_path}")
    logger.info(f"  Trials: {n_trials}")
    logger.info(f"  Aggregation: {aggregation_method} (top_k={top_k}, normalize={normalize})")
    logger.info(f"  Confidence: {confidence_method} (threshold={confidence_threshold})")
    logger.info(f"  Confirmations: {required_confirmations}, Max cycles: {max_cycles}")
    
    # Load model
    clf, picks = load_model_and_picks(model_path, cv_path)
    logger.info(f"Loaded model with {len(picks) if isinstance(picks, list) else 'all'} channels")
    
    # Load test data
    raw_dict = load_subject(subject, dataset='wads2004', train=False)
    events = extract_stimulus_events(raw_dict)
    
    # Group events by trial (180 events per trial for Wads2004)
    events_per_trial = 180
    total_trials = len(events) // events_per_trial
    
    if n_trials > total_trials:
        logger.warning(f"Requested {n_trials} trials but only {total_trials} available, using {total_trials}")
        n_trials = total_trials
    
    session_start = datetime.now().isoformat()
    trial_results = []
    
    logger.info(f"\nRunning {n_trials} trials...")
    
    for trial_idx in range(n_trials):
        start_idx = trial_idx * events_per_trial
        end_idx = start_idx + events_per_trial
        trial_events = events[start_idx:end_idx]
        
        logger.info(f"  Trial {trial_idx + 1}/{n_trials}...")
        
        result = simulate_closed_loop_trial(
            trial_idx=trial_idx,
            clf=clf,
            events=trial_events,
            raw_dict=raw_dict,
            picks=picks,
            aggregation_method=aggregation_method,
            top_k=top_k,
            normalize=normalize,
            confidence_method=confidence_method,
            confidence_threshold=confidence_threshold,
            required_confirmations=required_confirmations,
            max_cycles=max_cycles
        )
        
        trial_results.append(result)
        
        # Log trial result
        if result.get('success'):
            logger.info(f"    ✓ Confirmed: {result['character']} (row={result['pred_row']}, col={result['pred_col']-6})")
            logger.info(f"      Confidence: {result['row_confidence']:.3f}/{result['col_confidence']:.3f}, Cycles: {result['cycles_used']}")
        else:
            logger.info(f"    ✗ Forced: {result.get('character', '?')} (confidence too low)")
    
    session_end = datetime.now().isoformat()
    
    # Calculate session statistics
    successful_trials = [t for t in trial_results if t.get('success')]
    forced_trials = [t for t in trial_results if t.get('forced')]
    
    min_confidences = [t['min_confidence'] for t in trial_results if 'min_confidence' in t]
    max_confidences = [t['max_confidence'] for t in trial_results if 'max_confidence' in t]
    avg_confidences = [t['avg_confidence'] for t in trial_results if 'avg_confidence' in t]
    row_confidences = [t['row_confidence'] for t in trial_results if 'row_confidence' in t]
    col_confidences = [t['col_confidence'] for t in trial_results if 'col_confidence' in t]
    cycles_used = [t['cycles_used'] for t in trial_results if 'cycles_used' in t]
    
    summary = {
        'subject': subject,
        'session_start': session_start,
        'session_end': session_end,
        'n_trials': n_trials,
        'successful_trials': len(successful_trials),
        'success_rate': len(successful_trials) / n_trials if n_trials > 0 else 0.0,
        'forced_trials': len(forced_trials),
        'forced_rate': len(forced_trials) / n_trials if n_trials > 0 else 0.0,
        'avg_cycles_used': float(np.mean(cycles_used)) if cycles_used else 0.0,
        'std_cycles_used': float(np.std(cycles_used)) if cycles_used else 0.0,
        'min_cycles': int(np.min(cycles_used)) if cycles_used else 0,
        'max_cycles': int(np.max(cycles_used)) if cycles_used else 0,
        'confidence_stats': {
            'row': {
                'mean': float(np.mean(row_confidences)) if row_confidences else 0.0,
                'std': float(np.std(row_confidences)) if row_confidences else 0.0,
                'min': float(np.min(row_confidences)) if row_confidences else 0.0,
                'max': float(np.max(row_confidences)) if row_confidences else 0.0
            },
            'col': {
                'mean': float(np.mean(col_confidences)) if col_confidences else 0.0,
                'std': float(np.std(col_confidences)) if col_confidences else 0.0,
                'min': float(np.min(col_confidences)) if col_confidences else 0.0,
                'max': float(np.max(col_confidences)) if col_confidences else 0.0
            },
            'min': {
                'mean': float(np.mean(min_confidences)) if min_confidences else 0.0,
                'std': float(np.std(min_confidences)) if min_confidences else 0.0,
                'percentile_25': float(np.percentile(min_confidences, 25)) if min_confidences else 0.0,
                'percentile_50': float(np.percentile(min_confidences, 50)) if min_confidences else 0.0,
                'percentile_75': float(np.percentile(min_confidences, 75)) if min_confidences else 0.0,
            },
            'avg': {
                'mean': float(np.mean(avg_confidences)) if avg_confidences else 0.0,
                'std': float(np.std(avg_confidences)) if avg_confidences else 0.0
            }
        }
    }
    
    return {
        'parameters': {
            'aggregation_method': aggregation_method,
            'top_k': top_k,
            'normalize': normalize,
            'confidence_method': confidence_method,
            'confidence_threshold': confidence_threshold,
            'required_confirmations': required_confirmations,
            'max_cycles': max_cycles
        },
        'summary': summary,
        'trials': trial_results
    }


def main():
    parser = argparse.ArgumentParser(description='Run closed-loop P300 BCI session')
    
    parser.add_argument('--subject', type=str, required=True, help='Subject ID (A or B)')
    parser.add_argument('--n-trials', type=int, default=20, help='Number of trials (default: 20)')
    parser.add_argument('--model-pattern', type=str,
                        default='models/wads2004_subject{}_top12_lda_xdawn6.pkl',
                        help='Model path pattern')
    parser.add_argument('--cv-pattern', type=str,
                        default='models/wads2004_subject{}_top12_cv.json',
                        help='CV json path pattern')
    
    # Aggregation parameters
    parser.add_argument('--aggregation', type=str, default='top_k_mean',
                        choices=['mean', 'max', 'median', 'top_k_mean'],
                        help='Aggregation method')
    parser.add_argument('--top-k', type=int, default=10, help='Top-k for top_k_mean')
    parser.add_argument('--normalize', action='store_true', default=True,
                        help='Apply z-score normalization')
    
    # Confidence parameters
    parser.add_argument('--confidence-method', type=str, default='max_difference',
                        choices=['max_difference', 'max_ratio', 'max_score'],
                        help='Confidence calculation method')
    parser.add_argument('--confidence-threshold', type=float, default=0.05,
                        help='Minimum confidence threshold')
    
    # Confirmation parameters
    parser.add_argument('--confirmations', type=int, default=2,
                        help='Required confirmations')
    parser.add_argument('--max-cycles', type=int, default=3,
                        help='Maximum cycles before forced decision')
    
    # Output
    parser.add_argument('--output', type=str, default='logs/closed_loop_session.json',
                        help='Output path for session log')
    
    args = parser.parse_args()
    
    model_path = args.model_pattern.format(args.subject)
    cv_path = args.cv_pattern.format(args.subject)
    
    if not Path(model_path).exists():
        logger.error(f"Model not found: {model_path}")
        return
    if not Path(cv_path).exists():
        logger.error(f"CV json not found: {cv_path}")
        return
    
    # Run session
    session_results = run_closed_loop_session(
        subject=args.subject,
        model_path=model_path,
        cv_path=cv_path,
        n_trials=args.n_trials,
        aggregation_method=args.aggregation,
        top_k=args.top_k,
        normalize=args.normalize,
        confidence_method=args.confidence_method,
        confidence_threshold=args.confidence_threshold,
        required_confirmations=args.confirmations,
        max_cycles=args.max_cycles
    )
    
    # Save results
    ensure_dir(Path(args.output).parent)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(session_results, f, indent=2)
    
    # Print summary
    summary = session_results['summary']
    logger.info(f"\n{'='*60}")
    logger.info(f"SESSION SUMMARY - Subject {args.subject}")
    logger.info(f"{'='*60}")
    logger.info(f"Trials completed: {summary['n_trials']}")
    logger.info(f"Success rate: {summary['success_rate']:.1%} ({summary['successful_trials']} successful)")
    logger.info(f"Forced decisions: {summary['forced_rate']:.1%} ({summary['forced_trials']} forced)")
    logger.info(f"Cycles used: {summary['avg_cycles_used']:.2f} ± {summary['std_cycles_used']:.2f} (range: {summary['min_cycles']}-{summary['max_cycles']})")
    logger.info(f"\nConfidence statistics:")
    logger.info(f"  Row: {summary['confidence_stats']['row']['mean']:.3f} ± {summary['confidence_stats']['row']['std']:.3f}")
    logger.info(f"  Col: {summary['confidence_stats']['col']['mean']:.3f} ± {summary['confidence_stats']['col']['std']:.3f}")
    logger.info(f"  Min: {summary['confidence_stats']['min']['mean']:.3f} (25%={summary['confidence_stats']['min']['percentile_25']:.3f}, 50%={summary['confidence_stats']['min']['percentile_50']:.3f}, 75%={summary['confidence_stats']['min']['percentile_75']:.3f})")
    logger.info(f"\nSession log saved to: {args.output}")
    logger.info(f"{'='*60}")


if __name__ == '__main__':
    main()
