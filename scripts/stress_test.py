#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Continuous stress test for P300 BCI cursor control system.

This script runs an extended stress test to validate:
1. System stability over long sessions (100+ trials)
2. Consistent performance metrics
3. Memory usage and processing time
4. Error handling and recovery
5. Performance degradation analysis

Usage:
    python scripts/stress_test.py --subject B --n-trials 100 --output logs/stress_test_subjectB.json
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import json
from datetime import datetime
import time
import tracemalloc
import psutil
import os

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


# Calibrated parameters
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


def get_memory_usage():
    """Get current memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def process_trial_timed(trial_idx, clf, events, raw_dict, picks, params):
    """Process one trial with timing and memory tracking."""
    start_time = time.time()
    start_memory = get_memory_usage()
    
    try:
        # Generate epochs
        epoch_gen = generate_epoch_iterator(raw_dict, events, tmin=-0.2, tmax=0.8, picks=picks)
        
        epochs = []
        for epoch, metadata in epoch_gen:
            epochs.append(epoch)
        
        if len(epochs) == 0:
            return {
                'trial': trial_idx,
                'success': False,
                'error': 'no_epochs',
                'processing_time': time.time() - start_time,
                'memory_delta': get_memory_usage() - start_memory
            }
        
        X = np.stack(epochs, axis=0)
        
        # Preprocess
        X_processed = []
        for epoch in X:
            epoch_prep, _ = preprocess_epoch(epoch, raw_dict['sfreq'], target_sfreq=128)
            X_processed.append(epoch_prep)
        X = np.stack(X_processed, axis=0)
        
        # Predict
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
        
        # Multi-cycle decision
        previous_predictions = []
        
        for cycle in range(1, params['max_cycles'] + 1):
            aggregated = aggregate_probabilities_improved(
                stim_probs,
                method=params['aggregation'],
                top_k=params['top_k'],
                normalize=params['normalize']
            )
            
            row_scores = {sid: aggregated[sid] for sid in aggregated if sid < 6}
            col_scores = {sid: aggregated[sid] for sid in aggregated if sid >= 6}
            
            pred_row, pred_col, row_conf, col_conf, meets_threshold = select_direction_with_confidence(
                row_scores,
                col_scores,
                method=params['confidence_method'],
                threshold=params['threshold']
            )
            
            current_prediction = (pred_row, pred_col, row_conf, col_conf, meets_threshold)
            
            confirmed_row, confirmed_col, is_confirmed = apply_confirmation_logic(
                current_prediction,
                previous_predictions,
                required_confirmations=params['confirmations']
            )
            
            if is_confirmed:
                processing_time = time.time() - start_time
                memory_delta = get_memory_usage() - start_memory
                
                return {
                    'trial': trial_idx,
                    'success': True,
                    'forced': False,
                    'pred_row': int(confirmed_row),
                    'pred_col': int(confirmed_col),
                    'row_confidence': float(row_conf),
                    'col_confidence': float(col_conf),
                    'min_confidence': float(min(row_conf, col_conf)),
                    'cycles_used': cycle,
                    'processing_time': processing_time,
                    'memory_delta': memory_delta
                }
            
            previous_predictions.append(current_prediction)
        
        # Forced decision
        pred_row, pred_col, row_conf, col_conf, meets_threshold = previous_predictions[-1]
        processing_time = time.time() - start_time
        memory_delta = get_memory_usage() - start_memory
        
        return {
            'trial': trial_idx,
            'success': meets_threshold,
            'forced': True,
            'pred_row': int(pred_row),
            'pred_col': int(pred_col),
            'row_confidence': float(row_conf),
            'col_confidence': float(col_conf),
            'min_confidence': float(min(row_conf, col_conf)),
            'cycles_used': params['max_cycles'],
            'processing_time': processing_time,
            'memory_delta': memory_delta
        }
    
    except Exception as e:
        processing_time = time.time() - start_time
        memory_delta = get_memory_usage() - start_memory
        
        return {
            'trial': trial_idx,
            'success': False,
            'error': str(e),
            'error_type': type(e).__name__,
            'processing_time': processing_time,
            'memory_delta': memory_delta
        }


def run_stress_test(subject, n_trials=100, checkpoint_interval=20):
    """
    Run extended stress test.
    
    Parameters
    ----------
    subject : str
        Subject ID (A or B)
    n_trials : int
        Number of trials to run
    checkpoint_interval : int
        Save checkpoint every N trials
    """
    logger.info(f"Starting Stress Test - Subject {subject}")
    logger.info(f"Trials: {n_trials}, Checkpoints every {checkpoint_interval} trials")
    
    # Start memory tracking
    tracemalloc.start()
    
    # Load model and parameters
    model_path = f"models/wads2004_subject{subject}_top12_lda_xdawn6.pkl"
    cv_path = f"models/wads2004_subject{subject}_top12_cv.json"
    
    clf = P300Classifier.load(model_path)
    
    with open(cv_path, 'r') as f:
        cv_data = json.load(f)
    picks = cv_data.get('picks', 'all')
    
    params = CALIBRATED_PARAMS[subject]
    
    logger.info(f"Using calibrated parameters: threshold={params['threshold']:.3f}")
    
    # Load test data
    raw_dict = load_subject(subject, dataset='wads2004', train=False)
    events = extract_stimulus_events(raw_dict)
    
    events_per_trial = 180
    total_trials = len(events) // events_per_trial
    n_trials = min(n_trials, total_trials)
    
    session_start = datetime.now()
    trial_results = []
    errors = []
    
    initial_memory = get_memory_usage()
    logger.info(f"Initial memory usage: {initial_memory:.2f} MB")
    
    try:
        for trial_idx in range(n_trials):
            start_idx = trial_idx * events_per_trial
            end_idx = start_idx + events_per_trial
            trial_events = events[start_idx:end_idx]
            
            result = process_trial_timed(
                trial_idx=trial_idx,
                clf=clf,
                events=trial_events,
                raw_dict=raw_dict,
                picks=picks,
                params=params
            )
            
            trial_results.append(result)
            
            if result.get('error'):
                errors.append({
                    'trial': trial_idx,
                    'error': result['error'],
                    'error_type': result.get('error_type')
                })
                logger.error(f"Trial {trial_idx} failed: {result.get('error')}")
            
            # Log progress
            if (trial_idx + 1) % checkpoint_interval == 0:
                successes = sum(1 for r in trial_results if r.get('success'))
                avg_time = np.mean([r['processing_time'] for r in trial_results if 'processing_time' in r])
                current_memory = get_memory_usage()
                memory_growth = current_memory - initial_memory
                
                logger.info(f"\n{'='*60}")
                logger.info(f"Checkpoint: {trial_idx + 1}/{n_trials} trials")
                logger.info(f"  Success rate: {successes/(trial_idx + 1):.1%}")
                logger.info(f"  Avg processing time: {avg_time:.3f}s")
                logger.info(f"  Memory usage: {current_memory:.2f} MB (Δ{memory_growth:+.2f} MB)")
                logger.info(f"  Errors: {len(errors)}")
                logger.info(f"{'='*60}\n")
    
    except KeyboardInterrupt:
        logger.info("\nStress test interrupted by user")
    
    session_end = datetime.now()
    session_duration = (session_end - session_start).total_seconds()
    
    # Calculate comprehensive statistics
    successful_trials = [t for t in trial_results if t.get('success')]
    forced_trials = [t for t in trial_results if t.get('forced')]
    error_trials = [t for t in trial_results if t.get('error')]
    
    processing_times = [t['processing_time'] for t in trial_results if 'processing_time' in t]
    memory_deltas = [t['memory_delta'] for t in trial_results if 'memory_delta' in t]
    confidences = [t['min_confidence'] for t in trial_results if 'min_confidence' in t]
    cycles = [t['cycles_used'] for t in trial_results if 'cycles_used' in t]
    
    # Check for performance degradation over time
    first_half = trial_results[:len(trial_results)//2]
    second_half = trial_results[len(trial_results)//2:]
    
    first_half_success = sum(1 for t in first_half if t.get('success')) / len(first_half) if first_half else 0
    second_half_success = sum(1 for t in second_half if t.get('success')) / len(second_half) if second_half else 0
    
    final_memory = get_memory_usage()
    memory_growth = final_memory - initial_memory
    
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    summary = {
        'subject': subject,
        'session_start': session_start.isoformat(),
        'session_end': session_end.isoformat(),
        'session_duration_seconds': session_duration,
        'trials_completed': len(trial_results),
        'trials_requested': n_trials,
        'successful_trials': len(successful_trials),
        'success_rate': len(successful_trials) / len(trial_results) if trial_results else 0.0,
        'forced_trials': len(forced_trials),
        'forced_rate': len(forced_trials) / len(trial_results) if trial_results else 0.0,
        'error_trials': len(error_trials),
        'error_rate': len(error_trials) / len(trial_results) if trial_results else 0.0,
        'performance': {
            'avg_processing_time': float(np.mean(processing_times)) if processing_times else 0.0,
            'std_processing_time': float(np.std(processing_times)) if processing_times else 0.0,
            'min_processing_time': float(np.min(processing_times)) if processing_times else 0.0,
            'max_processing_time': float(np.max(processing_times)) if processing_times else 0.0,
            'avg_cycles': float(np.mean(cycles)) if cycles else 0.0,
            'avg_confidence': float(np.mean(confidences)) if confidences else 0.0,
            'std_confidence': float(np.std(confidences)) if confidences else 0.0
        },
        'memory': {
            'initial_mb': initial_memory,
            'final_mb': final_memory,
            'growth_mb': memory_growth,
            'avg_delta_per_trial_mb': float(np.mean(memory_deltas)) if memory_deltas else 0.0,
            'peak_mb': peak / 1024 / 1024
        },
        'stability': {
            'first_half_success_rate': first_half_success,
            'second_half_success_rate': second_half_success,
            'performance_degradation': first_half_success - second_half_success,
            'error_count': len(errors),
            'unique_error_types': len(set(e['error_type'] for e in errors if 'error_type' in e))
        },
        'parameters_used': params
    }
    
    # Print final report
    print(f"\n\n{'='*70}")
    print(f"STRESS TEST COMPLETE - Subject {subject}")
    print(f"{'='*70}")
    print(f"\nSession Statistics:")
    print(f"  Duration: {session_duration/60:.1f} minutes")
    print(f"  Trials: {summary['trials_completed']}/{summary['trials_requested']}")
    print(f"  Success rate: {summary['success_rate']:.1%}")
    print(f"  Forced decisions: {summary['forced_rate']:.1%}")
    print(f"  Errors: {summary['error_rate']:.1%} ({summary['error_trials']} trials)")
    
    print(f"\nPerformance Metrics:")
    print(f"  Avg processing time: {summary['performance']['avg_processing_time']:.3f}s ± {summary['performance']['std_processing_time']:.3f}s")
    print(f"  Range: [{summary['performance']['min_processing_time']:.3f}s - {summary['performance']['max_processing_time']:.3f}s]")
    print(f"  Avg cycles: {summary['performance']['avg_cycles']:.2f}")
    print(f"  Avg confidence: {summary['performance']['avg_confidence']:.3f} ± {summary['performance']['std_confidence']:.3f}")
    
    print(f"\nMemory Usage:")
    print(f"  Initial: {summary['memory']['initial_mb']:.2f} MB")
    print(f"  Final: {summary['memory']['final_mb']:.2f} MB")
    print(f"  Growth: {summary['memory']['growth_mb']:+.2f} MB ({summary['memory']['growth_mb']/summary['trials_completed']:.3f} MB/trial)")
    print(f"  Peak: {summary['memory']['peak_mb']:.2f} MB")
    
    print(f"\nStability Analysis:")
    print(f"  First half success: {summary['stability']['first_half_success_rate']:.1%}")
    print(f"  Second half success: {summary['stability']['second_half_success_rate']:.1%}")
    print(f"  Performance change: {summary['stability']['performance_degradation']:+.1%}")
    print(f"  Error types: {summary['stability']['unique_error_types']}")
    
    if abs(summary['stability']['performance_degradation']) > 0.05:
        print(f"\n  ⚠ WARNING: Performance degradation detected (>{5}%)")
    else:
        print(f"\n  ✓ Performance stable across session")
    
    if summary['memory']['growth_mb'] > 100:
        print(f"  ⚠ WARNING: Significant memory growth ({summary['memory']['growth_mb']:.1f} MB)")
    else:
        print(f"  ✓ Memory usage acceptable")
    
    print(f"\n{'='*70}\n")
    
    return {
        'summary': summary,
        'trials': trial_results,
        'errors': errors
    }


def main():
    parser = argparse.ArgumentParser(description='P300 BCI Stress Test')
    
    parser.add_argument('--subject', type=str, required=True, choices=['A', 'B'],
                        help='Subject ID (A or B)')
    parser.add_argument('--n-trials', type=int, default=100,
                        help='Number of trials (default: 100)')
    parser.add_argument('--checkpoint-interval', type=int, default=20,
                        help='Progress report interval (default: 20)')
    parser.add_argument('--output', type=str, default='logs/stress_test.json',
                        help='Output path for results')
    
    args = parser.parse_args()
    
    try:
        results = run_stress_test(
            subject=args.subject,
            n_trials=args.n_trials,
            checkpoint_interval=args.checkpoint_interval
        )
        
        # Save results
        ensure_dir(Path(args.output).parent)
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to: {args.output}")
        
        # Return exit code based on success criteria
        summary = results['summary']
        if summary['success_rate'] > 0.8 and summary['error_rate'] < 0.05:
            logger.info("✓ Stress test PASSED")
            return 0
        else:
            logger.warning("✗ Stress test FAILED (low success rate or high error rate)")
            return 1
    
    except Exception as e:
        logger.error(f"Stress test failed: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
