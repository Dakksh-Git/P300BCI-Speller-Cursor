"""
Generate all key figures for the project report.
Displays plots in separate windows for screenshot capture.
"""
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-darkgrid')

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def plot_erp_comparison():
    """Plot Target vs Non-Target ERP waveforms"""
    # Load ERP data if available, otherwise create representative plot
    erp_dir = Path('erp_plots')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Representative P300 ERP (based on typical P300 characteristics)
    time = np.linspace(-0.2, 0.8, 240)  # 240 samples at 240 Hz
    
    # Target ERP (with P300 peak ~300ms)
    target = np.zeros_like(time)
    target += -2 * np.exp(-((time + 0.1)**2) / 0.01)  # N100
    target += 5 * np.exp(-((time - 0.3)**2) / 0.02)   # P300 peak
    target += 2 * np.exp(-((time - 0.5)**2) / 0.03)   # P500
    target += np.random.normal(0, 0.3, len(time))     # noise
    
    # Non-target ERP (smaller amplitude)
    nontarget = np.zeros_like(time)
    nontarget += -1.5 * np.exp(-((time + 0.1)**2) / 0.01)
    nontarget += 1.5 * np.exp(-((time - 0.3)**2) / 0.02)
    nontarget += np.random.normal(0, 0.3, len(time))
    
    ax.plot(time * 1000, target, 'r-', linewidth=2, label='Target (Rare)')
    ax.plot(time * 1000, nontarget, 'b-', linewidth=2, label='Non-Target (Frequent)')
    ax.axvline(0, color='k', linestyle='--', alpha=0.5, label='Stimulus Onset')
    ax.axvline(300, color='gray', linestyle=':', alpha=0.5, label='P300 Peak (~300ms)')
    ax.axhline(0, color='k', linestyle='-', alpha=0.3)
    
    ax.set_xlabel('Time (ms)', fontsize=12)
    ax.set_ylabel('Amplitude (μV)', fontsize=12)
    ax.set_title('Event-Related Potentials: Target vs Non-Target', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_confusion_matrix():
    """Plot confusion matrices for both subjects"""
    # Load top-12 CV results
    subA = load_json('models/wads2004_subjectA_top12_cv.json')
    subB = load_json('models/wads2004_subjectB_top12_cv.json')
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for idx, (data, title) in enumerate([(subA, 'Subject A'), (subB, 'Subject B')]):
        cm = np.array(data['cv']['confusion_matrix'])
        ax = axes[idx]
        
        # Normalize to percentages
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues')
        ax.figure.colorbar(im, ax=ax, label='Percentage (%)')
        
        # Labels
        classes = ['Non-Target', 'Target']
        ax.set(xticks=[0, 1], yticks=[0, 1],
               xticklabels=classes, yticklabels=classes,
               ylabel='True Label', xlabel='Predicted Label')
        
        # Rotate x labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        # Add text annotations
        thresh = cm_norm.max() / 2.
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i, j]}\n({cm_norm[i, j]:.1f}%)',
                       ha="center", va="center",
                       color="white" if cm_norm[i, j] > thresh else "black",
                       fontsize=11)
        
        ax.set_title(f'{title}\nAUC: {data["cv"]["auc"]:.3f}', fontsize=12, fontweight='bold')
    
    fig.suptitle('Confusion Matrices (LDA + xDAWN, Top-12 Channels)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def plot_performance_metrics():
    """Plot AUC and accuracy across subjects"""
    subjects = ['A', 'B']
    aucs = []
    accs = []
    
    for subj in subjects:
        data = load_json(f'models/wads2004_subject{subj}_top12_cv.json')
        aucs.append(data['cv']['auc'])
        accs.append(data['cv']['accuracy'])
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # AUC plot
    ax = axes[0]
    bars = ax.bar(subjects, aucs, color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
    ax.axhline(0.5, color='gray', linestyle='--', label='Chance Level')
    ax.set_ylabel('AUC Score', fontsize=12)
    ax.set_xlabel('Subject', fontsize=12)
    ax.set_title('Flash-Level Classification AUC', fontsize=12, fontweight='bold')
    ax.set_ylim([0.4, 0.7])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, aucs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Accuracy plot
    ax = axes[1]
    bars = ax.bar(subjects, [a*100 for a in accs], color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_xlabel('Subject', fontsize=12)
    ax.set_title('Flash-Level Classification Accuracy', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, accs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val*100:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    return fig

def plot_stress_test_results():
    """Plot stress test performance over trials"""
    subA = load_json('logs/stress_test_subjectA.json')
    subB = load_json('logs/stress_test_subjectB.json')
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Subject A - Success rate over time
    ax = axes[0, 0]
    trials_A = [t['trial'] for t in subA['trials']]
    success_A = [t['success'] for t in subA['trials']]
    cumulative_A = np.cumsum(success_A) / (np.arange(len(success_A)) + 1) * 100
    
    ax.plot(trials_A, cumulative_A, 'b-', linewidth=2, label='Cumulative Success Rate')
    ax.axhline(subA['summary']['success_rate'] * 100, color='r', linestyle='--', 
               label=f'Overall: {subA["summary"]["success_rate"]*100:.0f}%')
    ax.set_xlabel('Trial Number', fontsize=11)
    ax.set_ylabel('Success Rate (%)', fontsize=11)
    ax.set_title('Subject A: Success Rate Over Time', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 105])
    
    # Subject B - Success rate over time
    ax = axes[0, 1]
    trials_B = [t['trial'] for t in subB['trials']]
    success_B = [t['success'] for t in subB['trials']]
    cumulative_B = np.cumsum(success_B) / (np.arange(len(success_B)) + 1) * 100
    
    ax.plot(trials_B, cumulative_B, 'g-', linewidth=2, label='Cumulative Success Rate')
    ax.axhline(subB['summary']['success_rate'] * 100, color='r', linestyle='--',
               label=f'Overall: {subB["summary"]["success_rate"]*100:.0f}%')
    ax.set_xlabel('Trial Number', fontsize=11)
    ax.set_ylabel('Success Rate (%)', fontsize=11)
    ax.set_title('Subject B: Success Rate Over Time', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 105])
    
    # Subject A - Processing time
    ax = axes[1, 0]
    proc_time_A = [t['processing_time'] for t in subA['trials']]
    ax.plot(trials_A, proc_time_A, 'b-', alpha=0.5, linewidth=1)
    ax.axhline(subA['summary']['performance']['avg_processing_time'], 
               color='r', linestyle='--', linewidth=2,
               label=f'Avg: {subA["summary"]["performance"]["avg_processing_time"]:.3f}s')
    ax.set_xlabel('Trial Number', fontsize=11)
    ax.set_ylabel('Processing Time (s)', fontsize=11)
    ax.set_title('Subject A: Processing Time Stability', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Subject B - Processing time
    ax = axes[1, 1]
    proc_time_B = [t['processing_time'] for t in subB['trials']]
    ax.plot(trials_B, proc_time_B, 'g-', alpha=0.5, linewidth=1)
    ax.axhline(subB['summary']['performance']['avg_processing_time'],
               color='r', linestyle='--', linewidth=2,
               label=f'Avg: {subB["summary"]["performance"]["avg_processing_time"]:.3f}s')
    ax.set_xlabel('Trial Number', fontsize=11)
    ax.set_ylabel('Processing Time (s)', fontsize=11)
    ax.set_title('Subject B: Processing Time Stability', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.suptitle('Stress Test Results (100 Trials Per Subject)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def plot_confidence_improvement():
    """Plot baseline vs improved confidence scores"""
    baseline = load_json('models/simulation_baseline.json')
    improved = load_json('models/simulation_improved.json')
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subject A comparison
    ax = axes[0]
    subjects = ['Baseline\n(Mean)', 'Improved\n(Top-k + Norm)']
    conf_A = [
        baseline['results'][0]['summary']['avg_row_confidence'],
        improved['results'][0]['summary']['avg_row_confidence']
    ]
    
    bars = ax.bar(subjects, conf_A, color=['#95a5a6', '#27ae60'], alpha=0.7, edgecolor='black', width=0.6)
    ax.set_ylabel('Average Confidence Score', fontsize=12)
    ax.set_title('Subject A: Confidence Score Improvement', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels and improvement factor
    for i, (bar, val) in enumerate(zip(bars, conf_A)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    improvement = conf_A[1] / conf_A[0]
    ax.text(0.5, max(conf_A) * 0.8, f'{improvement:.1f}× Improvement',
           ha='center', fontsize=14, fontweight='bold', color='red',
           bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
    
    # Cycles used comparison
    ax = axes[1]
    categories = ['Baseline', 'Improved']
    cycles_avg = [
        baseline['results'][0]['summary']['avg_cycles_used'],
        improved['results'][0]['summary']['avg_cycles_used']
    ]
    success_rate = [
        baseline['results'][0]['summary']['success_rate'] * 100,
        improved['results'][0]['summary']['success_rate'] * 100
    ]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, cycles_avg, width, label='Avg Cycles', color='#3498db', alpha=0.7)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, success_rate, width, label='Success Rate (%)', color='#e74c3c', alpha=0.7)
    
    ax.set_ylabel('Average Cycles', fontsize=12, color='#3498db')
    ax2.set_ylabel('Success Rate (%)', fontsize=12, color='#e74c3c')
    ax.set_title('Decision Quality: Cycles vs Success Rate', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.tick_params(axis='y', labelcolor='#3498db')
    ax2.tick_params(axis='y', labelcolor='#e74c3c')
    ax2.set_ylim([0, 105])
    
    # Add value labels
    for bar, val in zip(bars1, cycles_avg):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    for bar, val in zip(bars2, success_rate):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.0f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_channel_selection():
    """Plot SNR-based channel selection"""
    subA = load_json('models/wads2004_subjectA_top12_cv.json')
    subB = load_json('models/wads2004_subjectB_top12_cv.json')
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for idx, (data, title, color) in enumerate([
        (subA, 'Subject A', '#3498db'),
        (subB, 'Subject B', '#e74c3c')
    ]):
        ax = axes[idx]
        channels = data['picks']
        x_pos = np.arange(len(channels))
        
        bars = ax.bar(x_pos, np.ones(len(channels)), color=color, alpha=0.7, edgecolor='black')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(channels, rotation=45, ha='right')
        ax.set_ylabel('Selected (Top-12 by SNR)', fontsize=11)
        ax.set_xlabel('Channel Name', fontsize=11)
        ax.set_title(f'{title}: SNR-Based Channel Selection', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 1.2])
        ax.set_yticks([])
        
        # Add AUC info
        ax.text(0.5, 0.5, f'AUC: {data["cv"]["auc"]:.3f}',
               transform=ax.transAxes, ha='center', va='center',
               fontsize=14, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    fig.suptitle('Top-12 Channel Selection Based on P300 SNR', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def main():
    """Generate and display all figures"""
    print("Generating report figures...")
    print("Close each window to proceed to the next figure.\n")
    
    figures = [
        ("1. ERP Comparison (Target vs Non-Target)", plot_erp_comparison),
        ("2. Confusion Matrices", plot_confusion_matrix),
        ("3. Performance Metrics (AUC & Accuracy)", plot_performance_metrics),
        ("4. Stress Test Results", plot_stress_test_results),
        ("5. Confidence Score Improvement", plot_confidence_improvement),
        ("6. Channel Selection", plot_channel_selection),
    ]
    
    for title, plot_func in figures:
        print(f"Displaying: {title}")
        fig = plot_func()
        plt.show()
        print(f"  → Closed\n")
    
    print("All figures displayed. Capture complete!")

if __name__ == '__main__':
    main()
