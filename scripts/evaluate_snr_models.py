"""Offline evaluation of SNR-retrained models for subjects 6 & 7.

Measures:
- Per-stimulus classification accuracy (target vs non-target)
- Per-sequence accuracy (12-flash cycle detection)
- Per-direction accuracy (if direction mapping available)

Usage:
    python scripts/evaluate_snr_models.py --subjects 6,7
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_bnci_subject, extract_stimulus_events, generate_epoch_iterator
from src.preprocess import preprocess_epoch
from src.features import epochs_to_feature_vector


def parse_subjects(spec: str):
    spec = spec.strip()
    if '-' in spec and ',' not in spec:
        a, b = spec.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in spec.split(',') if s.strip()]


def evaluate_subject(subject_id: int, model_path: Path):
    """Evaluate a retrained model on its subject's data."""
    print(f"\n{'='*80}")
    print(f"Evaluating Subject {subject_id}")
    print('='*80)
    
    # Load model
    model_data = joblib.load(str(model_path))
    pipeline = model_data['pipeline']
    xdawn = model_data['xdawn']
    selected_channels = model_data['channels']
    
    print(f"Model: {model_path.name}")
    print(f"Selected channels: {selected_channels}")
    print(f"xDAWN components: {xdawn.n_components}")
    
    # Load subject data
    raw = load_bnci_subject(subject_id)
    events = extract_stimulus_events(raw)
    
    # Generate epochs with channel selection
    epoch_gen = generate_epoch_iterator(raw, events, tmin=-0.2, tmax=0.8)
    
    X_list = []
    y_true = []
    
    for epoch_data, meta in epoch_gen:
        # Select channels
        epoch_sel = epoch_data[selected_channels, :]
        
        # Preprocess
        preproc, new_sfreq = preprocess_epoch(
            epoch_sel,
            raw['sfreq'],
            target_sfreq=128.0,
            apply_baseline=True
        )
        
        X_list.append(preproc)
        y_true.append(1 if meta['is_target'] else 0)
    
    X = np.stack(X_list, axis=0)
    y_true = np.array(y_true)
    
    print(f"Total epochs: {len(y_true)} (targets: {y_true.sum()}, non-targets: {(y_true==0).sum()})")
    
    # Extract features using xDAWN
    X_features = epochs_to_feature_vector(X, method='xdawn+flatten', xdawn=xdawn)
    
    # Predict
    y_pred = pipeline.predict(X_features)
    y_proba = pipeline.predict_proba(X_features)[:, 1]
    
    # Per-stimulus metrics
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    try:
        auc = roc_auc_score(y_true, y_proba)
    except:
        auc = float('nan')
    
    print(f"\nPer-Stimulus Metrics:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-score: {f1:.4f}")
    print(f"  AUC: {auc:.4f}")
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0,0]}, FP={cm[0,1]}")
    print(f"    FN={cm[1,0]}, TP={cm[1,1]}")
    
    # Per-sequence analysis (group by trial - assume ~121 events per trial)
    n_events = len(events)
    n_trials = 35  # Known from IEI analysis
    events_per_trial = n_events // n_trials
    
    print(f"\nPer-Sequence Analysis:")
    print(f"  Trials: {n_trials}")
    print(f"  Events per trial: {events_per_trial}")
    
    # Group predictions by trial
    sequence_correct = 0
    sequence_total = 0
    
    for trial_idx in range(n_trials):
        start_idx = trial_idx * events_per_trial
        end_idx = min((trial_idx + 1) * events_per_trial, len(y_true))
        
        trial_true = y_true[start_idx:end_idx]
        trial_proba = y_proba[start_idx:end_idx]
        
        # Find highest probability event in this trial
        if len(trial_proba) > 0:
            max_idx = np.argmax(trial_proba)
            # Check if the max probability corresponds to a true target
            if trial_true[max_idx] == 1:
                sequence_correct += 1
            sequence_total += 1
    
    seq_acc = sequence_correct / sequence_total if sequence_total > 0 else 0.0
    print(f"  Sequence Accuracy (max-proba detection): {seq_acc:.4f} ({sequence_correct}/{sequence_total})")
    
    # Hypothetical direction analysis (would need row/col info for real implementation)
    print(f"\nDirection Mapping:")
    print(f"  Note: Direction accuracy requires row/col stimulus identification")
    print(f"  Current dataset only has target/non-target labels (no row/col info)")
    print(f"  Placeholder: Would aggregate 12-flash sequences into 4 directions")
    
    results = {
        'subject': int(subject_id),
        'model': str(model_path.name),
        'selected_channels': [int(c) for c in selected_channels],
        'n_components': int(xdawn.n_components),
        'total_epochs': int(len(y_true)),
        'n_targets': int(y_true.sum()),
        'per_stimulus': {
            'accuracy': float(acc),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'auc': float(auc),
            'confusion_matrix': {
                'TN': int(cm[0,0]),
                'FP': int(cm[0,1]),
                'FN': int(cm[1,0]),
                'TP': int(cm[1,1])
            }
        },
        'per_sequence': {
            'accuracy': float(seq_acc),
            'correct': int(sequence_correct),
            'total': int(sequence_total)
        }
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate SNR-retrained models')
    parser.add_argument('--subjects', type=str, default='6,7', help='Subjects to evaluate')
    parser.add_argument('--models-dir', type=str, default='models', help='Models directory')
    parser.add_argument('--output', type=str, default='models/snr_evaluation_results.json', help='Output file')
    args = parser.parse_args()
    
    subjects = parse_subjects(args.subjects)
    models_dir = Path(args.models_dir)
    
    all_results = []
    
    for sid in subjects:
        model_path = models_dir / f'subject{sid}_snr_retrain.pkl'
        
        if not model_path.exists():
            print(f"\nWarning: Model not found for subject {sid}: {model_path}")
            continue
        
        results = evaluate_subject(sid, model_path)
        all_results.append(results)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({'evaluation_results': all_results}, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"Evaluation complete. Results saved to: {output_path}")
    print('='*80)
    
    # Summary
    if all_results:
        print("\nSummary:")
        for res in all_results:
            print(f"  Subject {res['subject']}: "
                  f"Stimulus Acc={res['per_stimulus']['accuracy']:.4f}, "
                  f"Sequence Acc={res['per_sequence']['accuracy']:.4f}, "
                  f"AUC={res['per_stimulus']['auc']:.4f}")


if __name__ == '__main__':
    main()
