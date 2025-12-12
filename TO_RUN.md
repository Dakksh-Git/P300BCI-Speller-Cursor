# How to Run P300BCI-Speller-Cursor

This guide provides all terminal commands for running, demonstrating, and testing the P300BCI-Speller-Cursor system.

---

## Prerequisites

Ensure your virtual environment is activated:

```powershell
& C:\P300BCI-Speller-Cursor\.venv\Scripts\Activate.ps1
```

Or use the full Python path:

```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe
```

---

## 1. Quick Demonstration (Pygame Graphical Interface)

### Subject A - Normal Speed (Recommended for First Run)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/pygame_demo.py --subject A --n-trials 10 --speed normal
```

### Subject B - Normal Speed
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/pygame_demo.py --subject B --n-trials 10 --speed normal
```

### Subject A - Slow Speed (Highest Accuracy)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/pygame_demo.py --subject A --n-trials 10 --speed slow
```

### Subject B - Fast Speed (Quick Showcase)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/pygame_demo.py --subject B --n-trials 10 --speed fast
```

### Extended Demo (20 Trials)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/pygame_demo.py --subject A --n-trials 20 --speed normal
```

**What you'll see:**
- 6×6 character grid with flash animations
- Cursor control area (right panel) with directional movement
- Real-time confidence scores and success rate
- Selected character string at the bottom

---

## 2. Text-Based Demo (Terminal Only)

### Subject A - 10 Trials
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/demo_cursor_control.py --subject A --n-trials 10
```

### Subject B (30 trials)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/demo_cursor_control.py --subject B --n-trials 30
```

**What you'll see:**
- ASCII visualization of the character grid
- Trial-by-trial cursor position and direction
- Selected characters printed to console
- Final success rate and confidence metrics

---

## 3. Stress Testing (Performance Validation)

### Subject A - 100 Trials (Full Stress Test)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/stress_test.py --subject A --n-trials 100
```

### Subject B - 100 Trials (Full Stress Test)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/stress_test.py --subject B --n-trials 100
```

### Subject A - 50 Trials (Quick Validation)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/stress_test.py --subject A --n-trials 50
```

**What you'll see:**
- Progress bar with real-time trial processing
- Memory usage tracking (initial, current, peak)
- Processing time per trial
- Final summary: success rate, forced decisions, stability metrics
- Results saved to `logs/stress_test_subject*.json`

**Expected Results:**
- Success rate: ~93%
- Processing time: ~1.34s/trial
- Memory growth: <3 MB over 100 trials
- No performance degradation

---

## 4. Cursor Control Simulation

### Subject A Simulation
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/simulate_cursor_control.py --subject A
```

### Subject B Simulation
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/simulate_cursor_control.py --subject B
```

**What you'll see:**
- Baseline vs Improved decision logic comparison
- Confidence score improvements (19× gain)
- Cycle usage statistics
- Results saved to `models/simulation_*.json`

---

## 5. Model Training (Re-train from Scratch)

### Train Subject A Model
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/train_wads2004.py --subject A --top-k 12
```

### Train Subject B Model (Top-12 Channels)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/train_wads2004.py --subject B --top-k 12
```

### Train Both Subjects
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/train_wads2004.py --subject A --top-k 12
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/train_wads2004.py --subject B --top-k 12
```

**What you'll see:**
- Data loading and preprocessing progress
- SNR-based channel selection (top-12)
- xDAWN spatial filter training
- LDA classifier training with 5-fold CV
- Model saved to `models/wads2004_subject*_top12_lda_xdawn6.pkl`
- Cross-validation results saved to JSON

---

## 6. Real-Time Server & Client (Manual Mode)

### Terminal 1: Start Server (Subject A)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe src/realtime_server.py --subject A --port 5555
```

### Terminal 1: Start Server (Subject B)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe src/realtime_server.py --subject B --port 5555
```

### Terminal 2: Run Client (in a separate terminal window)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe src/pygame_client.py --host localhost --port 5555
```

**What you'll see:**
- Server: TCP socket listening on port 5555, processing incoming requests
- Client: Pygame interface sending epoch data, receiving predictions
- Real-time cursor control based on server responses

---

## 7. Performance Evaluation & Plotting

### Generate All Report Figures
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/generate_report_figures.py
```

**What you'll see:**
- Figure 1: ERP Comparison (Target vs Non-Target)
- Figure 2: Confusion Matrices (Subject A & B)
- Figure 3: Performance Metrics (AUC & Accuracy)
- Figure 4: Stress Test Results (100 trials)
- Figure 5: Confidence Score Improvement (19× gain)
- Figure 6: Channel Selection (Top-12 SNR-based)

Close each window to proceed to the next figure.

### Generate ERP Plots
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/generate_erps.py
```

### Evaluate Test Set Performance
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/evaluate_wads2004_test.py
```

---

## 8. Data Inspection & Analysis

### Inspect Dataset Structure
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/inspect_mat.py
```

### Validate Labels
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/validate_wads2004.py
```

### Generate Dataset Summary
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/mat_summary.py
```

### Analyze Inter-Event Intervals (IEI)
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/analyze_iei.py
```

---

## 9. Advanced Analysis

### SNR-Based Model Retraining
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/retrain_wads2004_by_snr.py --subject A
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/retrain_wads2004_by_snr.py --subject B
```

### Evaluate SNR-Based Models
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/evaluate_snr_models.py
```

### Threshold Analysis
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/analyze_threshold.py --subject A
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/analyze_threshold.py --subject B
```

---

## 10. Interactive Exploration with Scripts

### Using Analysis Scripts
The project includes various analysis scripts in the `scripts/` directory:

```powershell
# Generate ERP plots
python scripts/generate_erps.py

# Analyze inter-event intervals
python scripts/analyze_iei.py

# Generate performance metrics dashboard
python scripts/generate_metrics_dashboard.py

# Plot performance improvements
python scripts/plot_performance_improvement.py
```

**What you'll see:**
- Detailed performance metrics and visualizations
- ERP analysis and signal quality metrics
- Model evaluation results
- Stress test reports

---

## Common Use Cases

### Quick 5-Minute Demo
```powershell
# Fast graphical demo
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/pygame_demo.py --subject B --n-trials 5 --speed fast
```

### Full System Validation
```powershell
# Stress test both subjects
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/stress_test.py --subject A --n-trials 100
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/stress_test.py --subject B --n-trials 100

# Generate performance plots
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/generate_report_figures.py
```

### Report Figure Generation
```powershell
# Generate all figures for screenshots
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/generate_report_figures.py
```

### Production Deployment Test
```powershell
# Terminal 1: Start server
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe src/realtime_server.py --subject A --port 5555

# Terminal 2: Run client (new window)
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe src/pygame_client.py --host localhost --port 5555
```

---

## Troubleshooting

### Virtual Environment Not Activated
```powershell
& C:\P300BCI-Speller-Cursor\.venv\Scripts\Activate.ps1
```

### Missing Dependencies
```powershell
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe -m pip install -r requirements.txt
```

### Model Not Found
```powershell
# Re-train the model
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe scripts/train_wads2004.py --subject A --top-k 12
```

### Port Already in Use (Server)
```powershell
# Use a different port
C:/P300BCI-Speller-Cursor/.venv/Scripts/python.exe src/realtime_server.py --subject A --port 5556
```

### Pygame Window Not Responding
- Close the window manually (X button)
- Check terminal for error messages
- Ensure no other Pygame instances are running

---

## Output Files & Logs

After running demos and tests, check these directories:

- **Models**: `models/*.pkl` (trained classifiers)
- **Results**: `models/*_results.json` (CV metrics, simulation results)
- **Logs**: `logs/*.json` (stress test logs, demo session logs)
- **Plots**: `erp_plots/*.json` (ERP analysis, metrics summaries)

---

## Performance Benchmarks

| Test Type | Subject | Trials | Success Rate | Avg Time/Trial | Memory Growth |
|-----------|---------|--------|--------------|----------------|---------------|
| Stress Test | A | 100 | 93% | 1.34s | +2.34 MB |
| Stress Test | B | 100 | 93% | 1.35s | +0.55 MB |
| Pygame Demo | A | 10 | 100% | ~1.34s | Minimal |
| Pygame Demo | B | 30 | 90% | ~1.35s | Minimal |
| Fast Mode | A | 10 | 80% | ~0.67s | Minimal |
| Fast Mode | B | 10 | 80% | ~0.67s | Minimal |

---

## License

This project is licensed under the Apache License 2.0. See `LICENSE` file for details.

---

## Contact & Support

For questions or issues, refer to:
- Project documentation: `DEPLOYMENT.md`, `DEMO_SUMMARY.md`
- Architecture overview: `docs/architecture.txt`
- System requirements: `QUICKSTART.md`

---

**Happy Testing! 🧠🖱️**
