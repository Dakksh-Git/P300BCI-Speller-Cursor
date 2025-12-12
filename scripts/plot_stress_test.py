"""
Generate stress test performance graphs
"""
import matplotlib.pyplot as plt
import json
import numpy as np

# Load stress test data
subA = json.load(open('logs/stress_test_subjectA.json'))
subB = json.load(open('logs/stress_test_subjectB.json'))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Subject A - Success rate over time
ax = axes[0, 0]
trials_A = [t['trial'] for t in subA['trials']]
success_A = [t['success'] for t in subA['trials']]
cumulative_A = np.cumsum(success_A) / (np.arange(len(success_A)) + 1) * 100

ax.plot(trials_A, cumulative_A, 'b-', linewidth=2, label='Cumulative Success Rate')
ax.axhline(subA['summary']['success_rate'] * 100, color='r', linestyle='--', 
           label=f"Overall: {subA['summary']['success_rate']*100:.0f}%")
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
           label=f"Overall: {subB['summary']['success_rate']*100:.0f}%")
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
           label=f"Avg: {subA['summary']['performance']['avg_processing_time']:.3f}s")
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
           label=f"Avg: {subB['summary']['performance']['avg_processing_time']:.3f}s")
ax.set_xlabel('Trial Number', fontsize=11)
ax.set_ylabel('Processing Time (s)', fontsize=11)
ax.set_title('Subject B: Processing Time Stability', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

fig.suptitle('Stress Test Results (100 Trials Per Subject)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("Stress test graph displayed successfully!")
