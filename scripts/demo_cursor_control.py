#!/usr/bin/env python3
"""
P300BCI-Speller-Cursor Demo with calibrated parameters.

This script provides a full cursor control demonstration:
1. Visual grid interface (6x6 character matrix)
2. Real-time P300 classification with calibrated thresholds
3. Visual feedback for cursor movement and confidence
4. Session logging and performance metrics
5. Simulated closed-loop with test data

Usage:
    python scripts/demo_cursor_control.py --subject B --n-trials 30 --visual
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import json
from datetime import datetime
import time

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
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# 6x6 character grid
CHARACTER_GRID = [
    ['A', 'B', 'C', 'D', 'E', 'F'],
    ['G', 'H', 'I', 'J', 'K', 'L'],
    ['M', 'N', 'O', 'P', 'Q', 'R'],
    ['S', 'T', 'U', 'V', 'W', 'X'],
    ['Y', 'Z', '1', '2', '3', '4'],
    ['5', '6', '7', '8', '9', '_']
]

# Calibrated parameters from session analysis
CALIBRATED_PARAMS = {
    'A': {
        'threshold': 0.020,
        'aggregation': 'top_k_mean',
        'top_k': 10,
        'normalize': True,
        'confidence_method': 'max_difference',
        'confirmations': 2,
        'max_cycles': 3
    },
    'B': {
        'threshold': 0.020,
        'aggregation': 'top_k_mean',
        'top_k': 10,
        'normalize': True,
        'confidence_method': 'max_difference',
        'confirmations': 2,
        'max_cycles': 3
    }
}


def print_grid(cursor_pos=None, selected_chars=None, confidence=None):
    """Print the 6x6 character grid with cursor position."""
    print("\n" + "="*50)
    print("P300 BCI CURSOR CONTROL - CHARACTER GRID")
    print("="*50)
    
    for row_idx, row in enumerate(CHARACTER_GRID):
        row_str = "  "
        for col_idx, char in enumerate(row):
            if cursor_pos and cursor_pos == (row_idx, col_idx):
                row_str += f"[{char}] "  # Current cursor position
            else:
                row_str += f" {char}  "
        print(row_str)
    
    print("="*50)
    
    if selected_chars:
        print(f"Selected: {''.join(selected_chars)}")
    
    if confidence:
        print(f"Confidence: row={confidence[0]:.3f}, col={confidence[1]:.3f}")
    
    print()


def load_model_and_params(subject):
    """Load model and calibrated parameters for subject."""
    model_path = f"models/wads2004_subject{subject}_top12_lda_xdawn6.pkl"
    cv_path = f"models/wads2004_subject{subject}_top12_cv.json"
    
    clf = P300Classifier.load(model_path)
    
    with open(cv_path, 'r') as f:
        cv_data = json.load(f)
    picks = cv_data.get('picks', 'all')
    
    params = CALIBRATED_PARAMS[subject]
    
    return clf, picks, params


def process_trial(trial_idx, clf, events, raw_dict, picks, params, visual=True):
    """
    Process one trial with visual feedback.
    
    Returns decision dict with character, confidence, cycles, etc.
    """
    if visual:
        print(f"\n{'='*50}")
        print(f"Trial {trial_idx + 1}: Processing P300 signals...")
        print(f"{'='*50}")
    
    # Generate and preprocess epochs
    epoch_gen = generate_epoch_iterator(raw_dict, events, tmin=-0.2, tmax=0.8, picks=picks)
    
    epochs = []
    for epoch, metadata in epoch_gen:
        epochs.append(epoch)
    
    if len(epochs) == 0:
        return {'success': False, 'reason': 'no_epochs'}
    
    X = np.stack(epochs, axis=0)
    
    X_processed = []
    for epoch in X:
        epoch_prep, _ = preprocess_epoch(epoch, raw_dict['sfreq'], target_sfreq=128)
        X_processed.append(epoch_prep)
    X = np.stack(X_processed, axis=0)
    
    # Predict probabilities
    probs = clf.predict_proba(X)
    if probs.ndim == 2:
        probs = probs[:, 1]
    
    # Map to events
    event_probs = {i: probs[i] for i in range(min(len(epochs), len(events)))}
    
    # Group by stimulus
    from collections import defaultdict
    stim_probs = defaultdict(list)
    for event_idx, (onset, stim_id, row_or_col, target) in enumerate(events):
        if event_idx in event_probs:
            stim_probs[stim_id].append(event_probs[event_idx])
    
    # Multi-cycle decision with visual feedback
    previous_predictions = []
    cycle_logs = []
    
    for cycle in range(1, params['max_cycles'] + 1):
        if visual:
            print(f"\n  Cycle {cycle}/{params['max_cycles']}:")
        
        # Aggregate
        aggregated = aggregate_probabilities_improved(
            stim_probs,
            method=params['aggregation'],
            top_k=params['top_k'],
            normalize=params['normalize']
        )
        
        row_scores = {sid: aggregated[sid] for sid in aggregated if sid < 6}
        col_scores = {sid: aggregated[sid] for sid in aggregated if sid >= 6}
        
        # Select with confidence
        pred_row, pred_col, row_conf, col_conf, meets_threshold = select_direction_with_confidence(
            row_scores,
            col_scores,
            method=params['confidence_method'],
            threshold=params['threshold']
        )
        
        if visual:
            print(f"    Predicted: row={pred_row}, col={pred_col-6}")
            print(f"    Confidence: row={row_conf:.3f}, col={col_conf:.3f} (threshold={params['threshold']:.3f})")
            print(f"    Meets threshold: {meets_threshold}")
        
        current_prediction = (pred_row, pred_col, row_conf, col_conf, meets_threshold)
        
        # Apply confirmation
        confirmed_row, confirmed_col, is_confirmed = apply_confirmation_logic(
            current_prediction,
            previous_predictions,
            required_confirmations=params['confirmations']
        )
        
        cycle_logs.append({
            'cycle': cycle,
            'pred_row': int(pred_row),
            'pred_col': int(pred_col),
            'row_confidence': float(row_conf),
            'col_confidence': float(col_conf),
            'meets_threshold': bool(meets_threshold),
            'is_confirmed': bool(is_confirmed)
        })
        
        if is_confirmed:
            col_offset = confirmed_col - 6
            char_idx = confirmed_row * 6 + col_offset
            char = CHARACTER_GRID[confirmed_row][col_offset]
            
            if visual:
                print(f"\n  ✓ CONFIRMED after {cycle} cycle(s)!")
                print(f"    Character: '{char}' at position ({confirmed_row}, {col_offset})")
                print_grid(cursor_pos=(confirmed_row, col_offset), confidence=(row_conf, col_conf))
            
            return {
                'trial': trial_idx,
                'success': True,
                'forced': False,
                'pred_row': int(confirmed_row),
                'pred_col': int(confirmed_col),
                'char_idx': int(char_idx),
                'character': char,
                'row_confidence': float(row_conf),
                'col_confidence': float(col_conf),
                'min_confidence': float(min(row_conf, col_conf)),
                'cycles_used': cycle,
                'cycles': cycle_logs
            }
        
        previous_predictions.append(current_prediction)
    
    # Forced decision
    pred_row, pred_col, row_conf, col_conf, meets_threshold = previous_predictions[-1]
    col_offset = pred_col - 6 if pred_col >= 6 else 0
    char_idx = pred_row * 6 + col_offset if pred_row >= 0 else -1
    char = CHARACTER_GRID[pred_row][col_offset] if 0 <= pred_row < 6 and 0 <= col_offset < 6 else '?'
    
    if visual:
        print(f"\n  ⚠ FORCED DECISION (confidence too low)")
        print(f"    Character: '{char}' at position ({pred_row}, {col_offset})")
        print_grid(cursor_pos=(pred_row, col_offset), confidence=(row_conf, col_conf))
    
    return {
        'trial': trial_idx,
        'success': meets_threshold,
        'forced': True,
        'pred_row': int(pred_row),
        'pred_col': int(pred_col),
        'char_idx': int(char_idx),
        'character': char,
        'row_confidence': float(row_conf),
        'col_confidence': float(col_conf),
        'min_confidence': float(min(row_conf, col_conf)),
        'cycles_used': params['max_cycles'],
        'cycles': cycle_logs
    }


def run_demo(subject, n_trials=30, visual=True, output_path=None):
    """
    Run full cursor control demo.
    
    Parameters
    ----------
    subject : str
        Subject ID (A or B)
    n_trials : int
        Number of trials to run
    visual : bool
        Show visual feedback
    output_path : str
        Path to save session log
    """
    logger.info(f"Starting P300 BCI Cursor Control Demo")
    logger.info(f"Subject: {subject}, Trials: {n_trials}")
    
    # Load model and parameters
    clf, picks, params = load_model_and_params(subject)
    
    logger.info(f"Loaded calibrated parameters:")
    logger.info(f"  Threshold: {params['threshold']:.3f}")
    logger.info(f"  Aggregation: {params['aggregation']} (top_k={params['top_k']})")
    logger.info(f"  Confirmations: {params['confirmations']}")
    
    # Load test data
    raw_dict = load_subject(subject, dataset='wads2004', train=False)
    events = extract_stimulus_events(raw_dict)
    
    events_per_trial = 180
    total_trials = len(events) // events_per_trial
    n_trials = min(n_trials, total_trials)
    
    if visual:
        print_grid()
        print(f"Starting demo with {n_trials} trials...")
        print(f"Press Ctrl+C to stop\n")
        time.sleep(2)
    
    session_start = datetime.now().isoformat()
    trial_results = []
    selected_chars = []
    
    try:
        for trial_idx in range(n_trials):
            start_idx = trial_idx * events_per_trial
            end_idx = start_idx + events_per_trial
            trial_events = events[start_idx:end_idx]
            
            result = process_trial(
                trial_idx=trial_idx,
                clf=clf,
                events=trial_events,
                raw_dict=raw_dict,
                picks=picks,
                params=params,
                visual=visual
            )
            
            trial_results.append(result)
            
            if result.get('character'):
                selected_chars.append(result['character'])
            
            if visual and (trial_idx + 1) % 5 == 0:
                # Show progress every 5 trials
                successes = sum(1 for r in trial_results if r.get('success'))
                avg_conf = np.mean([r['min_confidence'] for r in trial_results if 'min_confidence' in r])
                print(f"\n{'='*50}")
                print(f"Progress: {trial_idx + 1}/{n_trials} trials")
                print(f"Success rate: {successes}/{trial_idx + 1} = {successes/(trial_idx + 1):.1%}")
                print(f"Average confidence: {avg_conf:.3f}")
                print(f"Selected string: {''.join(selected_chars)}")
                print(f"{'='*50}\n")
    
    except KeyboardInterrupt:
        logger.info("\nDemo interrupted by user")
    
    session_end = datetime.now().isoformat()
    
    # Calculate final statistics
    successful_trials = [t for t in trial_results if t.get('success')]
    forced_trials = [t for t in trial_results if t.get('forced')]
    
    min_confidences = [t['min_confidence'] for t in trial_results if 'min_confidence' in t]
    cycles_used = [t['cycles_used'] for t in trial_results if 'cycles_used' in t]
    
    summary = {
        'subject': subject,
        'session_start': session_start,
        'session_end': session_end,
        'n_trials': len(trial_results),
        'successful_trials': len(successful_trials),
        'success_rate': len(successful_trials) / len(trial_results) if trial_results else 0.0,
        'forced_trials': len(forced_trials),
        'forced_rate': len(forced_trials) / len(trial_results) if trial_results else 0.0,
        'avg_cycles_used': float(np.mean(cycles_used)) if cycles_used else 0.0,
        'avg_confidence': float(np.mean(min_confidences)) if min_confidences else 0.0,
        'std_confidence': float(np.std(min_confidences)) if min_confidences else 0.0,
        'selected_string': ''.join(selected_chars),
        'parameters_used': params
    }
    
    # Print final summary
    print(f"\n\n{'='*60}")
    print(f"DEMO COMPLETE - Subject {subject}")
    print(f"{'='*60}")
    print(f"Trials completed: {summary['n_trials']}")
    print(f"Success rate: {summary['success_rate']:.1%} ({summary['successful_trials']} confirmed)")
    print(f"Forced decisions: {summary['forced_rate']:.1%} ({summary['forced_trials']})")
    print(f"Average cycles: {summary['avg_cycles_used']:.2f}")
    print(f"Average confidence: {summary['avg_confidence']:.3f} ± {summary['std_confidence']:.3f}")
    print(f"\nSelected string: {summary['selected_string']}")
    print(f"{'='*60}\n")
    
    # Save session log
    if output_path:
        session_data = {
            'parameters': params,
            'summary': summary,
            'trials': trial_results
        }
        
        ensure_dir(Path(output_path).parent)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, indent=2)
        
        logger.info(f"Session log saved to: {output_path}")
    
    return summary


def main():
    parser = argparse.ArgumentParser(description='P300BCI-Speller-Cursor Demo')
    
    parser.add_argument('--subject', type=str, required=True, choices=['A', 'B'],
                        help='Subject ID (A or B)')
    parser.add_argument('--n-trials', type=int, default=30,
                        help='Number of trials to run (default: 30)')
    parser.add_argument('--visual', action='store_true', default=True,
                        help='Show visual feedback (default: True)')
    parser.add_argument('--quiet', action='store_true', default=False,
                        help='Minimal output (overrides --visual)')
    parser.add_argument('--output', type=str, default='logs/demo_session.json',
                        help='Output path for session log')
    
    args = parser.parse_args()
    
    visual = args.visual and not args.quiet
    
    try:
        summary = run_demo(
            subject=args.subject,
            n_trials=args.n_trials,
            visual=visual,
            output_path=args.output
        )
        
        return 0 if summary['success_rate'] > 0.7 else 1
    
    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
