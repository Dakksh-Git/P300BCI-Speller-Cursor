#!/usr/bin/env python3
"""
Retrain Wads2004 models using top-k channels by ERP SNR.

Usage:
    python scripts/retrain_wads2004_by_snr.py --metrics erp_plots/erp_p300_metrics.json --subjects A,B --top-k 12 --output-dir models
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

# Add project src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_subject, extract_stimulus_events, generate_epoch_iterator
from src.preprocess import preprocess_epoch
from src.classifier import P300Classifier, cross_validate_subject
from src.utils import ensure_dir, save_json


def load_metrics(metrics_path):
    with open(metrics_path, 'r', encoding='utf-8') as f:
        j = json.load(f)
    # organize by subject
    subj_map = {}
    for m in j.get('metrics', []):
        sid = str(m['subject'])
        subj_map.setdefault(sid, []).append(m)
    return subj_map


def topk_channels_for_subject(metrics_list, k=12):
    # metrics_list: list of dicts with 'channel' and 'snr'
    arr = sorted(metrics_list, key=lambda x: float(x.get('snr', 0.0)), reverse=True)
    return [int(d['channel']) for d in arr[:k]]


def retrain_subject(subject, metrics_map, top_k, output_dir, classifier_type='lda', n_components=6, cv_folds=5, quick=False):
    subj_str = str(subject)
    if subj_str not in metrics_map:
        print(f"No metrics for subject {subject}, skipping")
        return None
    ch_list = topk_channels_for_subject(metrics_map[subj_str], k=top_k)
    print(f"Subject {subject}: top-{top_k} channels by SNR: {ch_list}")

    # Convert channel indices to names (Ch1..ChN)
    picks = [f"Ch{c+1}" for c in ch_list]

    # Load Wads2004 training data
    raw = load_subject(subject_id=subject, dataset='wads2004', train=True)
    events = extract_stimulus_events(raw)

    if quick:
        events = events[:1000]

    # Generate epochs using picks
    epoch_gen = generate_epoch_iterator(raw, events, tmin=-0.2, tmax=0.8, picks=picks)

    epochs_list = []
    labels_list = []
    for epoch_data, meta in tqdm(epoch_gen, total=len(events), desc=f"Epochs {subject}"):
        ep_prep, _ = preprocess_epoch(epoch_data, raw['sfreq'], l_freq=0.1, h_freq=10.0, target_sfreq=128.0, apply_notch=True, apply_baseline=False)
        epochs_list.append(ep_prep)
        labels_list.append(1 if meta['is_target'] else 0)

    if len(epochs_list) == 0:
        print(f"Subject {subject}: no epochs extracted (picks may be invalid)")
        return None

    X = np.stack(epochs_list, axis=0)
    y = np.array(labels_list)
    print(f"Subject {subject}: X={X.shape}, y={y.shape}, target_ratio={np.mean(y):.3f}")

    # Cross-validate
    if cv_folds > 1:
        cv = cross_validate_subject(X, y, classifier_type=classifier_type, n_components=n_components, cv_folds=cv_folds, random_state=42)
    else:
        cv = None

    # Train final model
    clf = P300Classifier(classifier_type=classifier_type, n_components=n_components, use_xdawn=True, random_state=42)
    clf.fit(X, y, cv_folds=0, verbose=True)

    ensure_dir(output_dir)
    model_path = Path(output_dir) / f"wads2004_subject{subject}_top{top_k}_{classifier_type}_xdawn{n_components}.pkl"
    clf.save(str(model_path))
    print(f"Saved model to {model_path}")

    # Save CV summary
    if cv is not None:
        # Make cv dict JSON-serializable (convert numpy arrays)
        cv_serial = {}
        for k, v in cv.items():
            if hasattr(v, 'tolist'):
                try:
                    cv_serial[k] = v.tolist()
                except Exception:
                    cv_serial[k] = str(v)
            else:
                cv_serial[k] = v

        out = {
            'subject': subject,
            'top_k': top_k,
            'picks': picks,
            'classifier_type': classifier_type,
            'n_components': n_components,
            'cv': cv_serial,
        }
        cv_path = Path(output_dir) / f"wads2004_subject{subject}_top{top_k}_cv.json"
        save_json(out, str(cv_path))
        print(f"Saved CV results to {cv_path}")

    return model_path


def main():
    parser = argparse.ArgumentParser(description='Retrain Wads2004 models using top-k SNR channels')
    parser.add_argument('--metrics', type=str, required=True, help='Path to erp_p300_metrics.json')
    parser.add_argument('--subjects', type=str, default='A,B', help='Comma-separated subject ids (A,B)')
    parser.add_argument('--top-k', type=int, default=12, help='Number of channels to select by SNR')
    parser.add_argument('--output-dir', type=str, default='models', help='Directory to save models and CV results')
    parser.add_argument('--classifier', type=str, default='lda', choices=['lda','logistic'], help='Classifier type')
    parser.add_argument('--n-components', type=int, default=6, help='Number of xDAWN components')
    parser.add_argument('--cv-folds', type=int, default=5, help='CV folds')
    parser.add_argument('--quick', action='store_true', help='Quick mode (subset)')
    args = parser.parse_args()

    metrics_map = load_metrics(args.metrics)
    subjects = [s.strip() for s in args.subjects.split(',') if s.strip()]

    for s in subjects:
        retrain_subject(s, metrics_map, args.top_k, args.output_dir, classifier_type=args.classifier, n_components=args.n_components, cv_folds=args.cv_folds, quick=args.quick)

if __name__ == '__main__':
    main()
