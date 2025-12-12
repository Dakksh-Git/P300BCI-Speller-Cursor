"""Generate ERP plots (target vs non-target) for BNCI 008-2014 OR Wads2004 subjects
with baseline correction, difference waves, and P300 quantification (amplitude & latency).

Usage examples:
        # BNCI subjects 1-8
        python scripts/generate_erps.py --dataset bnci --subjects 1-8 --output-dir erp_plots

        # Wads2004 subjects A and B (training data only, test lacks target labels)
        python scripts/generate_erps.py --dataset wads2004 --subjects A,B --output-dir erp_plots

This script:
    1. Loads each subject's data via unified loader
    2. Extracts stimulus events (BNCI: derived heuristically; Wads2004: explicit StimulusCode/Type)
    3. Generates epochs (default -0.2–0.8s), applies bandpass + notch filters, downsamples
            and performs baseline correction (e.g. -0.1–0.0s)
    4. Separates target and non-target epochs (Wads2004 test data will produce none → skipped)
    5. Saves per-channel ERP + diff plots
    6. Computes P300 peak amplitude & latency within user window, baseline std & SNR
    7. Exports metrics JSON

Notes:
    - Wads2004 test files have no target labels; ERP generation requires training data (train flag)
    - P300 window default 250–450 ms can be adjusted via --p300-window
"""
import argparse
import json
from pathlib import Path
import sys
from dataclasses import dataclass
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Ensure project root (script parent) is on path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_bnci_subject, load_subject, extract_stimulus_events, generate_epoch_iterator
from src.preprocess import preprocess_epoch
from src.utils import plot_erp_comparison, ensure_dir


@dataclass
class P300Metrics:
    subject: int
    channel: int
    p300_peak_amp: float
    p300_peak_latency_ms: float
    n_target_epochs: int
    n_nontarget_epochs: int
    baseline_std: float = 0.0
    snr: float = 0.0


def parse_subjects(spec: str):
    """Parse subject specification.
    Accepts numeric ranges (e.g. "1-8") and comma lists mixing ints / letters (e.g. "A,B" or "1,2,5").
    Returns list of subject identifiers preserving type: ints for BNCI, strings for Wads2004.
    """
    spec = spec.strip()
    # Simple range only applies to purely numeric subjects
    if '-' in spec and ',' not in spec:
        a, b = spec.split('-')
        if a.isdigit() and b.isdigit():
            return list(range(int(a), int(b) + 1))
    parts = [p.strip() for p in spec.split(',') if p.strip()]
    result = []
    for p in parts:
        if p.isdigit():
            result.append(int(p))
        else:
            result.append(p)
    return result


def process_subject(subject_id, args):
    """Load subject (BNCI or Wads2004) and compute ERP metrics.

    Parameters
    ----------
    subject_id : int or str
        BNCI uses integer IDs; Wads2004 uses 'A' or 'B'.
    args : argparse.Namespace
        Parsed CLI arguments.
    """
    # Load data depending on dataset
    if args.dataset == 'bnci':
        raw = load_bnci_subject(int(subject_id), args.data_path)
    elif args.dataset == 'wads2004':
        # Only training data has targets; test would yield 0 target epochs
        raw = load_subject(subject_id=subject_id, dataset='wads2004', train=args.train)
    else:  # auto
        if isinstance(subject_id, int):
            raw = load_bnci_subject(subject_id, args.data_path)
        else:
            raw = load_subject(subject_id=subject_id, dataset='wads2004', train=args.train)
    events = extract_stimulus_events(raw)

    epoch_gen = generate_epoch_iterator(
        raw,
        events,
        tmin=args.epoch_tmin,
        tmax=args.epoch_tmax
    )

    targets = []
    nontargets = []

    # We'll preprocess without baseline first to compute baseline std, then apply baseline correction
    pre_baseline_tmin = args.baseline_tmin
    pre_baseline_tmax = args.baseline_tmax

    downsampled_epochs = []
    metas = []
    for epoch_data, meta in epoch_gen:
        downsampled, new_sfreq = preprocess_epoch(
            epoch_data,
            raw['sfreq'],
            l_freq=args.l_freq,
            h_freq=args.h_freq,
            target_sfreq=args.sfreq,
            apply_notch=True,
            apply_baseline=False
        )
        downsampled_epochs.append(downsampled)
        metas.append((meta, new_sfreq))

    # Stack and then apply baseline correction to copies for plotting
    if len(downsampled_epochs) == 0:
        print(f"Subject {subject_id}: no epochs")
        return None
    all_down = np.stack(downsampled_epochs, axis=0)  # (n_epochs, n_channels, n_times)

    # Compute baseline std per channel across epochs using pre-stim window
    n_epochs, n_ch, n_times = all_down.shape
    times = np.arange(n_times) / new_sfreq + args.epoch_tmin
    baseline_mask = (times >= pre_baseline_tmin) & (times < pre_baseline_tmax)
    if not baseline_mask.any():
        print(f"Subject {subject_id}: invalid baseline window, skipping")
        return None
    baseline_std_per_epoch = np.std(all_down[:, :, baseline_mask], axis=2)  # (n_epochs, n_ch)
    baseline_std_mean = np.mean(baseline_std_per_epoch, axis=0)  # (n_ch,)

    # Now create baseline-corrected epochs for ERP averaging
    from src.preprocess import baseline_correction
    corrected_epochs = np.zeros_like(all_down)
    for i in range(n_epochs):
        corrected_epochs[i] = baseline_correction(all_down[i], pre_tmin=pre_baseline_tmin, pre_tmax=pre_baseline_tmax, sfreq=new_sfreq)

    # Split into target / non-target lists
    for i, (meta, _) in enumerate(metas):
        if meta['is_target']:
            targets.append(corrected_epochs[i])
        else:
            nontargets.append(corrected_epochs[i])

    if not targets or not nontargets:
        print(f"Subject {subject_id}: insufficient epochs for ERP plotting (targets={len(targets)}, non-targets={len(nontargets)})")
        return None

    targets_arr = np.stack(targets, axis=0)
    nontargets_arr = np.stack(nontargets, axis=0)

    times = np.arange(targets_arr.shape[2]) / args.sfreq + args.epoch_tmin  # include pre-stim offset

    # Save per-channel plots
    out_dir = Path(args.output_dir)
    ensure_dir(str(out_dir))
    metrics_list: list[P300Metrics] = []
    # Define P300 window indices
    p300_start, p300_end = args.p300_window
    p300_mask = (times >= p300_start) & (times <= p300_end)

    for ch in range(targets_arr.shape[1]):
        # Compute ERPs
        erp_target = targets_arr[:, ch, :].mean(axis=0)
        erp_nontarget = nontargets_arr[:, ch, :].mean(axis=0)
        diff_wave = erp_target - erp_nontarget

        # Peak detection within window
        if np.any(p300_mask):
            window_diff = diff_wave[p300_mask]
            peak_idx_rel = np.argmax(window_diff)
            # absolute index in full diff_wave
            peak_idx = np.where(p300_mask)[0][0] + peak_idx_rel
            peak_amp = diff_wave[peak_idx]
            peak_latency_sec = times[peak_idx]
        else:
            peak_amp = float('nan')
            peak_latency_sec = float('nan')

        # compute snr using baseline std
        baseline_std_ch = float(baseline_std_mean[ch])
        snr_val = float(peak_amp / baseline_std_ch) if baseline_std_ch > 0 else float('nan')

        metrics_list.append(P300Metrics(
            subject=subject_id,
            channel=ch,
            p300_peak_amp=float(peak_amp),
            p300_peak_latency_ms=float(peak_latency_sec * 1000.0),
            n_target_epochs=targets_arr.shape[0],
            n_nontarget_epochs=nontargets_arr.shape[0]
            ,baseline_std=baseline_std_ch
            ,snr=snr_val
        ))

        # Save ERP + diff plot per channel
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        plt.plot(times, erp_target, label='Target', linewidth=2)
        plt.plot(times, erp_nontarget, label='Non-target', linewidth=2)
        plt.plot(times, diff_wave, label='Diff (T-N)', linewidth=2, alpha=0.8)
        # Highlight P300 window
        plt.axvspan(p300_start, p300_end, color='orange', alpha=0.15, label='P300 window')
        plt.axvline(peak_latency_sec, color='r', linestyle='--', alpha=0.6, label='Peak')
        plt.axhline(0, color='k', linestyle='--', alpha=0.3)
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude (μV)')
        plt.title(f'Subject {subject_id} Channel {ch} ERP & Diff ({args.dataset})')
        plt.legend()
        plt.grid(alpha=0.3)
        fname = out_dir / f"subject{subject_id}_ch{ch}_diff.png"
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()

    # Grand averages (across channels) plot
    grand_target = targets_arr.mean(axis=0).mean(axis=0)  # avg epochs then channels
    grand_nontarget = nontargets_arr.mean(axis=0).mean(axis=0)
    grand_diff = grand_target - grand_nontarget
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.plot(times, grand_target, label='Target (grand)', linewidth=2)
    plt.plot(times, grand_nontarget, label='Non-target (grand)', linewidth=2)
    plt.plot(times, grand_diff, label='Diff (grand)', linewidth=2, alpha=0.8)
    plt.axvspan(p300_start, p300_end, color='orange', alpha=0.15, label='P300 window')
    plt.axhline(0, color='k', linestyle='--', alpha=0.3)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (μV)')
    plt.title(f'Subject {subject_id} Grand ERP & Diff ({args.dataset})')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(out_dir / f"subject{subject_id}_grand_diff.png", dpi=150, bbox_inches='tight')
    plt.close()

    return metrics_list


def main():
    parser = argparse.ArgumentParser(description='Generate ERP comparison plots for BNCI or Wads2004 subjects.')
    parser.add_argument('--subjects', type=str, default='1-8', help='Subject specification (e.g., "1-8" or "1,2,3")')
    parser.add_argument('--data-path', type=str, default='BNCI_dataset', help='Dataset directory')
    parser.add_argument('--output-dir', type=str, default='erp_plots', help='Output directory for plots')
    parser.add_argument('--dataset', type=str, default='bnci', choices=['bnci','wads2004','auto'], help='Dataset type')
    parser.add_argument('--train', action='store_true', help='(Wads2004) use training data (contains targets)')
    parser.add_argument('--l-freq', type=float, default=0.1, help='Lower bandpass cutoff')
    parser.add_argument('--h-freq', type=float, default=10.0, help='Upper bandpass cutoff')
    parser.add_argument('--sfreq', type=float, default=128.0, help='Target sampling frequency')
    parser.add_argument('--epoch-tmin', type=float, default=-0.2, help='Epoch start time (s) relative to stimulus')
    parser.add_argument('--epoch-tmax', type=float, default=0.8, help='Epoch end time (s) relative to stimulus')
    parser.add_argument('--p300-window', type=float, nargs=2, default=[0.25, 0.45], help='Time window (s) for P300 peak search (start end)')
    parser.add_argument('--baseline-tmin', type=float, default=-0.1, help='Baseline window start (s) relative to stimulus')
    parser.add_argument('--baseline-tmax', type=float, default=0.0, help='Baseline window end (s) relative to stimulus')
    args = parser.parse_args()

    subjects = parse_subjects(args.subjects)
    all_metrics: list[dict] = []
    for sid in subjects:
        print(f"Processing subject {sid}...")
        metrics_list = process_subject(sid, args)
        if metrics_list:
            for m in metrics_list:
                all_metrics.append({
                    'subject': m.subject,
                    'channel': m.channel,
                    'p300_peak_amp': m.p300_peak_amp,
                    'p300_peak_latency_ms': m.p300_peak_latency_ms,
                    'n_target_epochs': m.n_target_epochs,
                    'n_nontarget_epochs': m.n_nontarget_epochs,
                    'baseline_std': m.baseline_std,
                    'snr': m.snr
                })
    # Save metrics JSON
    if all_metrics:
        out_path = Path(args.output_dir) / 'erp_p300_metrics.json'
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump({'metrics': all_metrics}, f, indent=2)
        print(f"Saved P300 metrics to {out_path}")
    else:
        print("No ERP data generated.")

if __name__ == '__main__':
    main()
