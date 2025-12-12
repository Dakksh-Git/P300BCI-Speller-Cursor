"""Analyze inter-event intervals (IEI) for BNCI subjects to understand flash timing.

This script loads subjects, extracts events, computes IEIs, and reports statistics
to help understand the P300 speller repetition structure.

Usage:
    python scripts/analyze_iei.py --subjects 1,2,3
"""
from pathlib import Path
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_bnci_subject, extract_stimulus_events


def parse_subjects(spec: str):
    spec = spec.strip()
    if '-' in spec and ',' not in spec:
        a, b = spec.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in spec.split(',') if s.strip()]


def analyze_subject(sid: int):
    raw = load_bnci_subject(sid)
    events = extract_stimulus_events(raw)
    sfreq = raw['sfreq']
    
    onsets = np.array([e[0] for e in events])
    targets = np.array([e[3] for e in events])
    
    # Compute IEI in seconds
    iei = np.diff(onsets) / sfreq
    
    stats = {
        'subject': sid,
        'n_events': len(events),
        'n_targets': int(targets.sum()),
        'mean_iei': float(iei.mean()),
        'median_iei': float(np.median(iei)),
        'min_iei': float(iei.min()),
        'max_iei': float(iei.max()),
        'std_iei': float(iei.std()),
    }
    
    # Histogram
    hist, edges = np.histogram(iei, bins=[0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0])
    stats['iei_hist'] = hist.tolist()
    stats['iei_edges'] = edges.tolist()
    
    # Detect large gaps (potential trial boundaries)
    large_gaps = iei > 1.0
    n_sequences = large_gaps.sum() + 1
    stats['n_sequences_detected'] = int(n_sequences)
    stats['events_per_sequence'] = float(len(events) / n_sequences)
    
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=str, default='1,2,3')
    ap.add_argument('--output', type=str, default='models/iei_analysis.txt')
    args = ap.parse_args()
    
    subjects = parse_subjects(args.subjects)
    
    print('IEI Analysis for BNCI subjects:')
    print('=' * 80)
    
    all_stats = []
    for sid in subjects:
        print(f'\nSubject {sid}:')
        stats = analyze_subject(sid)
        all_stats.append(stats)
        
        print(f"  Events: {stats['n_events']} (targets: {stats['n_targets']})")
        print(f"  Mean IEI: {stats['mean_iei']:.4f}s")
        print(f"  Median IEI: {stats['median_iei']:.4f}s")
        print(f"  Range: [{stats['min_iei']:.4f}, {stats['max_iei']:.4f}]s")
        print(f"  Std: {stats['std_iei']:.4f}s")
        print(f"  Sequences detected (gaps >1s): {stats['n_sequences_detected']}")
        print(f"  Events per sequence: {stats['events_per_sequence']:.1f}")
        print(f"  IEI histogram:")
        for i, (count, edge_start) in enumerate(zip(stats['iei_hist'], stats['iei_edges'][:-1])):
            edge_end = stats['iei_edges'][i+1]
            print(f"    [{edge_start:.2f}-{edge_end:.2f}s): {count}")
    
    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('IEI Analysis Report\n')
        f.write('=' * 80 + '\n\n')
        for stats in all_stats:
            f.write(f"Subject {stats['subject']}:\n")
            f.write(f"  Events: {stats['n_events']} (targets: {stats['n_targets']})\n")
            f.write(f"  Mean IEI: {stats['mean_iei']:.4f}s\n")
            f.write(f"  Median IEI: {stats['median_iei']:.4f}s\n")
            f.write(f"  Sequences: {stats['n_sequences_detected']}\n")
            f.write(f"  Events/sequence: {stats['events_per_sequence']:.1f}\n\n")
    
    print(f'\nReport saved to {output_path}')
    
    # Interpretation
    print('\n' + '=' * 80)
    print('Interpretation:')
    avg_iei = np.mean([s['mean_iei'] for s in all_stats])
    avg_events_per_seq = np.mean([s['events_per_sequence'] for s in all_stats])
    print(f'  Average IEI across subjects: {avg_iei:.4f}s')
    print(f'  Average events per sequence: {avg_events_per_seq:.1f}')
    print(f'  Expected P300 speller: 12 stimuli (6 rows + 6 cols)')
    print(f'  If {avg_events_per_seq:.0f} events/seq, suggests ~{avg_events_per_seq/12:.1f} repetitions per trial')


if __name__ == '__main__':
    main()
