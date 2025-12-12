"""
Generate a comprehensive single-page dashboard of key system metrics
"""
import matplotlib.pyplot as plt
import json
import numpy as np

# Load data
subA = json.load(open('logs/stress_test_subjectA.json'))
subB = json.load(open('logs/stress_test_subjectB.json'))
subA_cv = json.load(open('models/wads2004_subjectA_top12_cv.json'))
subB_cv = json.load(open('models/wads2004_subjectB_top12_cv.json'))

# Create figure with 6 subplots
fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.35)

# 1. Success Rate Comparison (Top Left)
ax1 = fig.add_subplot(gs[0, 0])
subjects = ['Subject A', 'Subject B']
success_rates = [subA['summary']['success_rate'] * 100, subB['summary']['success_rate'] * 100]
bars = ax1.bar(subjects, success_rates, color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
ax1.axhline(90, color='green', linestyle='--', alpha=0.5, label='90% Target')
ax1.set_ylabel('Success Rate (%)', fontsize=10)
ax1.set_title('Stress Test Success Rate\n(100 Trials Each)', fontsize=10, fontweight='bold')
ax1.set_ylim([0, 105])
ax1.legend(loc='lower right')
ax1.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, success_rates):
    ax1.text(bar.get_x() + bar.get_width()/2., val + 1, f'{val:.0f}%',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

# 2. Flash-Level AUC (Top Middle)
ax2 = fig.add_subplot(gs[0, 1])
aucs = [subA_cv['cv']['auc'], subB_cv['cv']['auc']]
bars = ax2.bar(subjects, aucs, color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
ax2.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Chance Level')
ax2.set_ylabel('AUC Score', fontsize=10)
ax2.set_title('Flash-Level Classification AUC\n(LDA + xDAWN)', fontsize=10, fontweight='bold')
ax2.set_ylim([0.4, 0.72])
ax2.legend(loc='lower right')
ax2.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, aucs):
    ax2.text(bar.get_x() + bar.get_width()/2., val, f'{val:.3f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

# 3. Processing Time (Top Right)
ax3 = fig.add_subplot(gs[0, 2])
proc_times = [subA['summary']['performance']['avg_processing_time'], 
              subB['summary']['performance']['avg_processing_time']]
bars = ax3.bar(subjects, proc_times, color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
ax3.set_ylabel('Processing Time (seconds)', fontsize=10)
ax3.set_title('Average Processing Time\nper Trial', fontsize=10, fontweight='bold')
ax3.set_ylim([0, 2.1])
ax3.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, proc_times):
    ax3.text(bar.get_x() + bar.get_width()/2., val + 0.05, f'{val:.3f}s',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# 4. Confidence Score Comparison (Middle Left)
ax4 = fig.add_subplot(gs[1, 0])
confidences = [subA['summary']['performance']['avg_confidence'], 
               subB['summary']['performance']['avg_confidence']]
bars = ax4.bar(subjects, confidences, color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
ax4.axhline(0.02, color='orange', linestyle='--', alpha=0.5, label='Threshold (0.020)')
ax4.set_ylabel('Confidence Score', fontsize=10)
ax4.set_title('Average Confidence Score\n(Max-Difference)', fontsize=10, fontweight='bold')
ax4.legend(loc='upper right')
ax4.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, confidences):
    ax4.text(bar.get_x() + bar.get_width()/2., val + 0.01, f'{val:.3f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# 5. Cycles Used Distribution (Middle Middle)
ax5 = fig.add_subplot(gs[1, 1])
avg_cycles = [subA['summary']['performance']['avg_cycles'], 
              subB['summary']['performance']['avg_cycles']]
bars = ax5.bar(subjects, avg_cycles, color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
ax5.axhline(2, color='green', linestyle='--', alpha=0.5, label='Target (2 cycles)')
ax5.set_ylabel('Average Cycles', fontsize=10)
ax5.set_title('Decision Cycles Used\nper Trial', fontsize=10, fontweight='bold')
ax5.set_ylim([0, 3.2])
ax5.legend(loc='upper right')
ax5.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, avg_cycles):
    ax5.text(bar.get_x() + bar.get_width()/2., val + 0.1, f'{val:.2f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# 6. Memory Growth (Middle Right)
ax6 = fig.add_subplot(gs[1, 2])
memory_growth = [subA['summary']['memory']['growth_mb'], 
                 subB['summary']['memory']['growth_mb']]
bars = ax6.bar(subjects, memory_growth, color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
ax6.set_ylabel('Memory Growth (MB)', fontsize=10)
ax6.set_title('Memory Growth Over\n100 Trials', fontsize=10, fontweight='bold')
ax6.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, memory_growth):
    ax6.text(bar.get_x() + bar.get_width()/2., val + 0.5, f'{val:.1f} MB',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# 7. Cumulative Success Rate Over Time (Bottom Left & Middle - spans 2 columns)
ax7 = fig.add_subplot(gs[2, :2])
trials_A = [t['trial'] for t in subA['trials']]
success_A = [t['success'] for t in subA['trials']]
cumulative_A = np.cumsum(success_A) / (np.arange(len(success_A)) + 1) * 100
trials_B = [t['trial'] for t in subB['trials']]
success_B = [t['success'] for t in subB['trials']]
cumulative_B = np.cumsum(success_B) / (np.arange(len(success_B)) + 1) * 100

ax7.plot(trials_A, cumulative_A, 'b-', linewidth=2, label='Subject A', alpha=0.8)
ax7.plot(trials_B, cumulative_B, 'r-', linewidth=2, label='Subject B', alpha=0.8)
ax7.axhline(93, color='green', linestyle='--', alpha=0.5, label='Final Rate: 93%')
ax7.set_xlabel('Trial Number', fontsize=10)
ax7.set_ylabel('Cumulative Success Rate (%)', fontsize=10)
ax7.set_title('Success Rate Stability Over 100 Trials', fontsize=11, fontweight='bold')
ax7.legend(loc='lower right')
ax7.grid(True, alpha=0.3)
ax7.set_ylim([0, 105])
ax7.set_xlim([0, 100])

# 8. Key Metrics Summary Table (Bottom Right)
ax8 = fig.add_subplot(gs[2, 2])
ax8.axis('off')

metrics_text = f"""
KEY SYSTEM METRICS

Flash-Level Performance:
• AUC: 0.635-0.640
• Accuracy: ~83%

Sequence-Level Performance:
• Success Rate: 93%
• Forced Decisions: 7%
• Avg Confidence: 0.191-0.220

Real-Time Performance:
• Processing: ~1.34s/trial
• Cycles: 2.07 avg
• Inference: ~0.27s/cycle

System Stability:
• Memory Growth: <3 MB
• Performance Drift: None
• Error Rate: 0%

Configuration:
• Threshold: 0.020
• Aggregation: top_k_mean
• Confirmations: 2 cycles
• Max Cycles: 3
"""

ax8.text(0.05, 0.95, metrics_text, transform=ax8.transAxes,
        fontsize=9, verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

# Main title
fig.suptitle('P300 BCI System Performance Dashboard', fontsize=16, fontweight='bold', y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()

print("System metrics dashboard displayed successfully!")
