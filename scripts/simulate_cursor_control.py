#!/usr/bin/env python3
"""
Offline cursor control simulation for Wads2004 dataset.

This script simulates P300-based cursor control using test data:
1. Loads trained model and test data
2. Simulates sequential trials with configurable aggregation/confidence
3. Reports per-trial metrics: direction confidence, false-move rate, cycles-to-decision
4. Helps tune parameters (aggregation method, confidence threshold, confirmations)

Usage:
    python scripts/simulate_cursor_control.py --subject A --model models/wads2004_subjectA_top12_lda_xdawn6.pkl
    python scripts/simulate_cursor_control.py --subjects A,B --aggregation top_k_mean --top-k 10 --confidence-threshold 0.1
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import json
from collections import defaultdict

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


def load_model_and_picks(model_path: str, cv_path: str):
    """Load classifier model and channel picks from CV JSON."""
    clf = P300Classifier.load(model_path)
    
    with open(cv_path, 'r') as f:
        cv_data = json.load(f)
    
    picks = cv_data.get('picks', None)
    if picks is None:
        picks = 'all'
    
    return clf, picks


def simulate_trial(
    clf,
    events,
    raw_dict,
    picks,
    aggregation_method='mean',
    top_k=None,
    normalize=True,
    confidence_method='max_difference',
    confidence_threshold=0.0,
    required_confirmations=1,
    max_cycles=3
):
    """
    Simulate one trial (sequence) of cursor control.
    
    Parameters
    ----------
    clf : P300Classifier
        Trained classifier
    events : list
        List of event tuples for this trial
    raw_dict : dict
        Raw EEG data dictionary
    picks : list or str
        Channel selection
    aggregation_method : str
        Method for aggregating probabilities ('mean', 'top_k_mean', etc.)
    top_k : int, optional
        For top_k_mean aggregation
    normalize : bool
        Apply z-score normalization
    confidence_method : str
        Confidence calculation method
    confidence_threshold : float
        Minimum confidence to accept decision
    required_confirmations : int
        Number of cycles needed for confirmation
    max_cycles : int
        Maximum cycles before forced decision
        
    Returns
    -------
    dict
        Trial results with decision, confidence, cycles used, etc.
    """
    # Generate epochs for this trial
    epoch_gen = generate_epoch_iterator(
        raw_dict,
        events,
        tmin=-0.2,
        tmax=0.8,
        picks=picks
    )
    
    epochs = []
    valid_event_indices = []
    
    for i, (epoch, metadata) in enumerate(epoch_gen):
        epochs.append(epoch)
        valid_event_indices.append(i)  # Track which epochs are valid
    
    if len(epochs) == 0:
        return {
            'success': False,
            'reason': 'no_valid_epochs',
            'cycles_used': 0
        }
    
    X = np.stack(epochs, axis=0)
    # Preprocess all epochs (batch processing)
    X_processed = []
    for epoch in X:
        epoch_prep, _ = preprocess_epoch(epoch, raw_dict['sfreq'], target_sfreq=128)
        X_processed.append(epoch_prep)
    X = np.stack(X_processed, axis=0)
    
    # Predict probabilities
    probs = clf.predict_proba(X)
    if probs.ndim == 2:
        probs = probs[:, 1]
    
    # Map probabilities back to events
    event_probs = {}
    for epoch_idx, event_idx in enumerate(valid_event_indices):
        event_probs[event_idx] = probs[epoch_idx]
    
    # Group by stimulus (assuming 12 stimuli, each flashed multiple times)
    # events format: (onset, stim_id, row_or_col, target)
    stim_probs = defaultdict(list)
    for event_idx, (onset, stim_id, row_or_col, target) in enumerate(events):
        if event_idx in event_probs:
            stim_probs[stim_id].append(event_probs[event_idx])
    
    # Simulate multi-cycle decision process
    previous_predictions = []
    cycles_used = 1
    final_decision = None
    
    for cycle in range(1, max_cycles + 1):
        # Aggregate probabilities for this cycle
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
        
        if is_confirmed:
            final_decision = {
                'pred_row': int(confirmed_row),
                'pred_col': int(confirmed_col),
                'row_confidence': float(row_conf),
                'col_confidence': float(col_conf),
                'cycles_used': cycle,
                'success': True
            }
            break
        
        previous_predictions.append(current_prediction)
        cycles_used = cycle
    
    # If no confirmation after max_cycles, force decision from last prediction
    if final_decision is None:
        pred_row, pred_col, row_conf, col_conf, meets_threshold = previous_predictions[-1]
        final_decision = {
            'pred_row': int(pred_row),
            'pred_col': int(pred_col),
            'row_confidence': float(row_conf),
            'col_confidence': float(col_conf),
            'cycles_used': max_cycles,
            'success': meets_threshold,
            'forced': True
        }
    
    return final_decision


def evaluate_subject(
    subject: str,
    model_path: str,
    cv_path: str,
    aggregation_method='mean',
    top_k=None,
    normalize=True,
    confidence_method='max_difference',
    confidence_threshold=0.0,
    required_confirmations=1,
    max_cycles=3
):
    """
    Evaluate cursor control simulation for one subject.
    
    Returns
    -------
    dict
        Summary statistics and per-trial results
    """
    logger.info(f"Loading model: {model_path}")
    clf, picks = load_model_and_picks(model_path, cv_path)
    logger.info(f"Using picks: {picks if isinstance(picks, str) else len(picks)} channels")
    
    # Load test data
    logger.info(f"Loading Wads2004 Subject {subject} test data")
    raw_dict = load_subject(subject, dataset='wads2004', train=False)
    events = extract_stimulus_events(raw_dict)
    
    # Group events by trial (assuming 180 events per trial: 15 repetitions × 12 stimuli)
    # For Wads2004: 100 trials, 180 events each
    events_per_trial = 180
    n_trials = len(events) // events_per_trial
    
    logger.info(f"Simulating {n_trials} trials with:")
    logger.info(f"  Aggregation: {aggregation_method} (top_k={top_k}, normalize={normalize})")
    logger.info(f"  Confidence: {confidence_method} (threshold={confidence_threshold})")
    logger.info(f"  Confirmations: {required_confirmations}, Max cycles: {max_cycles}")
    
    trial_results = []
    
    for trial_idx in range(n_trials):
        start_idx = trial_idx * events_per_trial
        end_idx = start_idx + events_per_trial
        trial_events = events[start_idx:end_idx]
        
        result = simulate_trial(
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
        
        result['trial'] = trial_idx
        trial_results.append(result)
        
        if (trial_idx + 1) % 20 == 0:
            logger.info(f"  Processed {trial_idx + 1}/{n_trials} trials")
    
    # Calculate summary statistics
    successful_trials = [r for r in trial_results if r.get('success', False)]
    forced_decisions = [r for r in trial_results if r.get('forced', False)]
    
    cycles_used = [r['cycles_used'] for r in trial_results if 'cycles_used' in r]
    row_confidences = [r['row_confidence'] for r in trial_results if 'row_confidence' in r]
    col_confidences = [r['col_confidence'] for r in trial_results if 'col_confidence' in r]
    
    summary = {
        'subject': subject,
        'n_trials': n_trials,
        'successful_decisions': len(successful_trials),
        'success_rate': len(successful_trials) / n_trials if n_trials > 0 else 0.0,
        'forced_decisions': len(forced_decisions),
        'forced_rate': len(forced_decisions) / n_trials if n_trials > 0 else 0.0,
        'avg_cycles_used': float(np.mean(cycles_used)) if cycles_used else 0.0,
        'std_cycles_used': float(np.std(cycles_used)) if cycles_used else 0.0,
        'avg_row_confidence': float(np.mean(row_confidences)) if row_confidences else 0.0,
        'avg_col_confidence': float(np.mean(col_confidences)) if col_confidences else 0.0,
        'min_row_confidence': float(np.min(row_confidences)) if row_confidences else 0.0,
        'max_row_confidence': float(np.max(row_confidences)) if row_confidences else 0.0,
        'min_col_confidence': float(np.min(col_confidences)) if col_confidences else 0.0,
        'max_col_confidence': float(np.max(col_confidences)) if col_confidences else 0.0,
    }
    
    return {
        'summary': summary,
        'trials': trial_results
    }


def main():
    parser = argparse.ArgumentParser(description='Simulate P300 cursor control with test data')
    
    parser.add_argument('--subjects', type=str, default='A',
                        help='Comma-separated subject IDs (default: A)')
    parser.add_argument('--model-pattern', type=str,
                        default='models/wads2004_subject{}_top12_lda_xdawn6.pkl',
                        help='Model path pattern with {} for subject')
    parser.add_argument('--cv-pattern', type=str,
                        default='models/wads2004_subject{}_top12_cv.json',
                        help='CV json path pattern with {} for subject')
    
    # Aggregation parameters
    parser.add_argument('--aggregation', type=str, default='mean',
                        choices=['mean', 'max', 'median', 'top_k_mean'],
                        help='Aggregation method (default: mean)')
    parser.add_argument('--top-k', type=int, default=None,
                        help='Top-k for top_k_mean aggregation')
    parser.add_argument('--normalize', action='store_true', default=False,
                        help='Apply z-score normalization across stimuli')
    
    # Confidence parameters
    parser.add_argument('--confidence-method', type=str, default='max_difference',
                        choices=['max_difference', 'max_ratio', 'max_score'],
                        help='Confidence calculation method (default: max_difference)')
    parser.add_argument('--confidence-threshold', type=float, default=0.0,
                        help='Minimum confidence threshold (default: 0.0)')
    
    # Confirmation parameters
    parser.add_argument('--confirmations', type=int, default=1,
                        help='Required confirmations (default: 1 = no confirmation)')
    parser.add_argument('--max-cycles', type=int, default=3,
                        help='Maximum cycles before forced decision (default: 3)')
    
    # Output
    parser.add_argument('--output', type=str, default='models/cursor_simulation_results.json',
                        help='Output path for results JSON')
    
    args = parser.parse_args()
    
    subjects = [s.strip() for s in args.subjects.split(',')]
    
    all_results = []
    
    for subj in subjects:
        model_path = args.model_pattern.format(subj)
        cv_path = args.cv_pattern.format(subj)
        
        if not Path(model_path).exists():
            logger.warning(f"Model not found: {model_path}, skipping {subj}")
            continue
        if not Path(cv_path).exists():
            logger.warning(f"CV json not found: {cv_path}, skipping {subj}")
            continue
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Simulating Subject {subj}")
        logger.info(f"{'='*60}")
        
        result = evaluate_subject(
            subject=subj,
            model_path=model_path,
            cv_path=cv_path,
            aggregation_method=args.aggregation,
            top_k=args.top_k,
            normalize=args.normalize,
            confidence_method=args.confidence_method,
            confidence_threshold=args.confidence_threshold,
            required_confirmations=args.confirmations,
            max_cycles=args.max_cycles
        )
        
        all_results.append(result)
        
        # Print summary
        summary = result['summary']
        logger.info(f"\nSummary for Subject {subj}:")
        logger.info(f"  Success rate: {summary['success_rate']:.1%} ({summary['successful_decisions']}/{summary['n_trials']})")
        logger.info(f"  Forced decisions: {summary['forced_rate']:.1%} ({summary['forced_decisions']})")
        logger.info(f"  Avg cycles used: {summary['avg_cycles_used']:.2f} ± {summary['std_cycles_used']:.2f}")
        logger.info(f"  Avg confidence: row={summary['avg_row_confidence']:.3f}, col={summary['avg_col_confidence']:.3f}")
        logger.info(f"  Confidence range: row=[{summary['min_row_confidence']:.3f}, {summary['max_row_confidence']:.3f}]")
        logger.info(f"                     col=[{summary['min_col_confidence']:.3f}, {summary['max_col_confidence']:.3f}]")
    
    # Save results
    if all_results:
        ensure_dir(Path(args.output).parent)
        
        # Convert numpy types for JSON serialization
        def convert_to_native(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {convert_to_native(k): convert_to_native(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            else:
                return obj
        
        all_results = convert_to_native(all_results)
        
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump({
                'parameters': {
                    'aggregation_method': args.aggregation,
                    'top_k': args.top_k,
                    'normalize': args.normalize,
                    'confidence_method': args.confidence_method,
                    'confidence_threshold': args.confidence_threshold,
                    'required_confirmations': args.confirmations,
                    'max_cycles': args.max_cycles
                },
                'results': all_results
            }, f, indent=2)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Results saved to: {args.output}")
        logger.info(f"{'='*60}")


if __name__ == '__main__':
    main()
