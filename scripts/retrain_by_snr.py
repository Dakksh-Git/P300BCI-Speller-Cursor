"""Retrain classifiers based on channel SNR rankings.

This script reads `erp_plots/erp_p300_metrics.json`, ranks channels by SNR
per subject, and if the top-6 channels for a subject all have `snr >= 2`,
retrain a classifier using those top channels. The retraining explores
xDAWN components in [4, 5, 6] and fits a `LogisticRegression(class_weight='balanced')`.

Outputs:
 - `models/subject{sid}_snr_retrain.pkl` : saved trained sklearn pipeline
 - `models/subject{sid}_snr_retrain_results.json` : CV results and channel ranking

Usage:
    python scripts/retrain_by_snr.py --metrics erp_plots/erp_p300_metrics.json

Notes:
 - This script assumes the dataset files are in `BNCI_dataset/Axx.mat` as before.
 - It currently uses the event labels provided by `src.data_loader.extract_stimulus_events()`.
   If labels are placeholders, consider fixing `extract_stimulus_events` first.
"""
from pathlib import Path
import sys
import json
import argparse
import numpy as np
from pprint import pprint

# Ensure project root on path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_bnci_subject, extract_stimulus_events, generate_epoch_iterator
from src.preprocess import preprocess_epoch
from src.features import fit_xdawn, epochs_to_feature_vector

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
import joblib


def load_metrics(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('metrics', [])


def rank_channels_by_snr(metrics_list, subject_id):
    rows = [m for m in metrics_list if int(m.get('subject', -1)) == int(subject_id)]
    if not rows:
        return []
    # Some metrics may lack 'snr' (older files). Skip those channels.
    rows_with_snr = [r for r in rows if 'snr' in r and r['snr'] is not None and not np.isnan(r['snr'])]
    # Sort descending
    rows_with_snr.sort(key=lambda x: float(x['snr']), reverse=True)
    ranking = [(int(r['channel']), float(r['snr'])) for r in rows_with_snr]
    return ranking


def gather_epochs_for_subject(subject_id, picks_channels, epoch_tmin=-0.2, epoch_tmax=0.8, sfreq=128.0):
    raw = load_bnci_subject(subject_id)
    events = extract_stimulus_events(raw)
    gen = generate_epoch_iterator(raw, events, tmin=epoch_tmin, tmax=epoch_tmax)

    X_list = []
    y_list = []
    for epoch, meta in gen:
        # Select channels by index
        if picks_channels != 'all':
            epoch_sel = epoch[picks_channels, :]
        else:
            epoch_sel = epoch

        preproc, new_sfreq = preprocess_epoch(epoch_sel, raw['sfreq'], target_sfreq=sfreq, apply_baseline=True)
        X_list.append(preproc)
        y_list.append(1 if meta.get('is_target', False) else 0)

    if len(X_list) == 0:
        return None, None, None

    X = np.stack(X_list, axis=0)  # (n_epochs, n_channels, n_times)
    y = np.array(y_list, dtype=int)
    return X, y, new_sfreq


def retrain_subject(subject_id, top_channels, out_dir: Path):
    print(f"Retraining subject {subject_id} on channels: {top_channels}")
    X, y, sfreq = gather_epochs_for_subject(subject_id, top_channels)
    if X is None:
        print(f"No epochs for subject {subject_id}; skipping")
        return None

    # Check that both classes present
    unique, counts = np.unique(y, return_counts=True)
    class_counts = dict(zip(unique.tolist(), counts.tolist()))
    print(f"Label distribution: {class_counts}")
    if len(unique) < 2:
        print("Only one label present; cannot train. Skipping.")
        return None

    best_config = None
    best_score = -np.inf
    results = []

    # Try xDAWN components 4..6
    for n_comp in [4, 5, 6]:
        # Fit xDAWN on epochs
        try:
            xdawn = fit_xdawn(X, y, n_components=n_comp)
        except Exception as e:
            print(f"xDAWN fit failed for n_comp={n_comp}: {e}")
            continue

        # Extract features
        feats = epochs_to_feature_vector(X, method='xdawn+flatten', xdawn=xdawn)

        # Pipeline: scaler + logistic regression
        clf = Pipeline([
            ('scaler', StandardScaler()),
            ('logreg', LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=2000))
        ])

        # Evaluate with stratified 5-fold CV
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        try:
            scores = cross_val_score(clf, feats, y, cv=skf, scoring='accuracy')
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))
        except Exception as e:
            print(f"Cross-val failed for subject {subject_id}, n_comp={n_comp}: {e}")
            continue

        results.append({'n_components': n_comp, 'cv_accuracy_mean': mean_score, 'cv_accuracy_std': std_score})

        if mean_score > best_score:
            best_score = mean_score
            best_config = {
                'n_components': n_comp,
                'xdawn': xdawn,
                'clf_pipeline': clf,
                'feats': feats
            }

    if best_config is None:
        print(f"No successful configs for subject {subject_id}")
        return None

    # Fit final pipeline on all data
    final_pipeline = best_config['clf_pipeline']
    final_feats = best_config['feats']
    final_pipeline.fit(final_feats, y)

    # Save model and metadata
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"subject{subject_id}_snr_retrain.pkl"
    joblib.dump({'pipeline': final_pipeline, 'xdawn': best_config['xdawn'], 'channels': top_channels}, str(model_path))

    # Save results JSON
    res = {
        'subject': int(subject_id),
        'channels': [int(c) for c in top_channels],
        'cv_results': results,
        'best_cv_accuracy_mean': float(best_score)
    }
    with open(out_dir / f"subject{subject_id}_snr_retrain_results.json", 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)

    print(f"Saved retrained model to {model_path}")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metrics', type=str, default='erp_plots/erp_p300_metrics.json')
    parser.add_argument('--out-dir', type=str, default='models')
    parser.add_argument('--top-k', type=int, default=6)
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    out_dir = Path(args.out_dir)

    if not metrics_path.exists():
        print(f"Metrics file not found: {metrics_path}")
        return

    metrics = load_metrics(metrics_path)

    subjects = sorted(list({int(m['subject']) for m in metrics}))
    summary = {}
    for sid in subjects:
        ranking = rank_channels_by_snr(metrics, sid)
        if not ranking:
            print(f"No SNR data for subject {sid}; skipping")
            continue

        print(f"Subject {sid} SNR ranking (ch, snr): {ranking}")
        topk = ranking[:args.top_k]
        topk_channels = [c for c, s in topk]
        topk_snrs = [s for c, s in topk]
        mean_snr = np.mean(topk_snrs)

        condition_met = mean_snr >= 0.7
        print(f"Top-{args.top_k} mean SNR: {mean_snr:.3f}; condition (mean >=0.7): {condition_met}")

        if condition_met:
            res = retrain_subject(sid, topk_channels, out_dir)
            summary[sid] = {'retrained': True, 'result': res, 'ranking': topk}
        else:
            summary[sid] = {'retrained': False, 'ranking': topk}

    # Save summary
    with open(out_dir / 'snr_retrain_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print("Done. Summary saved to models/snr_retrain_summary.json")


if __name__ == '__main__':
    main()
