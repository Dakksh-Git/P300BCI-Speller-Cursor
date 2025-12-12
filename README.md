# P300BCI-Speller-Cursor

End-to-end Python project for P300-based Brain-Computer Interface (BCI) using the BNCI 008-2014 dataset. This system processes EEG signals from P300 speller paradigm data, trains classifiers to detect P300 responses, maps detected stimuli to cursor directions (UP/DOWN/LEFT/RIGHT), and provides both offline simulation and real-time cursor control via Pygame.

## Features

- **Data Loading**: Load BNCI 008-2014 P300 speller dataset (.mat files)
- **Preprocessing**: Bandpass filtering (0.1-10 Hz), downsampling (128 Hz), baseline correction
- **Feature Extraction**: xDAWN spatial filtering for P300 enhancement
- **Classification**: Binary P300 detector using LDA or Logistic Regression
- **Direction Mapping**: Aggregates row/column stimuli into 4-direction bins (Approach 2)
- **Offline Simulation**: Test classifier performance with cursor movement simulation
- **Real-time Server**: TCP server accepting epoch windows and returning direction decisions
- **Pygame Client**: Visual cursor control interface with live feedback

## Project Structure

```
P300BCI-Speller-Cursor/
├── README.md
├── LICENSE
├── CONTRIBUTING.md           # Contribution guidelines
├── CHANGELOG.md              # Version history
├── CITATION.cff              # Citation metadata
├── DEPLOYMENT.md             # Deployment instructions
├── TO_RUN.md                 # Usage examples
├── requirements.txt
├── setup.cfg
├── .gitignore
├── .gitattributes
├── .github/
│   └── ISSUE_TEMPLATE/       # Bug report and feature request templates
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # BNCI dataset loading and epoch extraction
│   ├── preprocess.py         # Signal filtering and preprocessing
│   ├── features.py           # xDAWN spatial filtering
│   ├── classifier.py         # P300 classifier training and inference
│   ├── mapping.py            # Stimulus-to-direction mapping
│   ├── simulate.py           # Offline cursor simulation
│   ├── realtime_server.py    # TCP server for real-time classification
│   ├── pygame_client.py      # Pygame cursor control client
│   ├── train.py              # Training script
│   └── utils.py              # Helper functions
├── scripts/
│   ├── train_wads2004.py     # Model training scripts
│   ├── simulate_cursor_control.py
│   ├── stress_test.py
│   └── ...                   # Analysis and visualization scripts
├── tests/
│   ├── test_mapping.py
│   ├── test_preprocess.py
│   └── test_classifier.py
├── docs/
│   └── architecture.txt      # System architecture
├── models/                   # Trained models (gitignored)
├── logs/                     # Experiment logs (gitignored)
└── BNCI_dataset/             # Place dataset files here (gitignored)
    ├── A01.mat
    ├── A02.mat
    └── ...
```

## License

- Apache License 2.0: See [LICENSE](LICENSE) for the full text.
- Copyright © 2025 Dakksh Gupta.

## Installation

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download the BNCI 008-2014 dataset from:
   http://bnci-horizon-2020.eu/database/data-sets

   Place the `.mat` files (A01.mat through A09.mat) in the `BNCI_dataset/` directory.

   **Note**: Check the dataset license for usage restrictions (typically non-commercial research only).

## Quick Start

### 1. Train a Classifier

Train on subject 1 (full dataset):
```bash
python -m src.train --subject 1 --output models/subject1.pkl
```

Quick training mode (subset of data for testing):
```bash
python -m src.train --subject 1 --output models/subject1.pkl --quick
```

### 2. Run Offline Simulation

Simulate cursor control using trained model:
```bash
python -m src.simulate --subject 1 --model models/subject1.pkl --output results/
```

This generates:
- Performance metrics (JSON)
- Trial-by-trial results (CSV)
- Visualization plots

### 3. Real-time Mode

**Start the classification server:**
```bash
python -m src.realtime_server --model models/subject1.pkl --port 5000
```

**Launch the Pygame client (in another terminal):**
```bash
python -m src.pygame_client --host localhost --port 5000
```

The Pygame window will show a cursor that moves based on P300 classifications from the server.

## Usage Examples

### Training with Custom Parameters

```bash
python -m src.train \
    --subject 1 \
    --output models/subject1_custom.pkl \
    --l-freq 0.5 \
    --h-freq 15 \
    --n-components 3 \
    --cv-folds 10
```

### Batch Processing Multiple Subjects

```bash
for i in {1..9}; do
    python -m src.train --subject $i --output models/subject${i}.pkl
    python -m src.simulate --subject $i --model models/subject${i}.pkl --output results/subject${i}/
done
```

### Custom Direction Mapping

Edit `src/mapping.py` to customize the row/column to direction bin mapping.

## Configuration

Default hyperparameters (can be overridden via command-line arguments):
- **Bandpass filter**: 0.1 - 10 Hz
- **Sampling rate**: 128 Hz (downsampled)
- **Epoch window**: 0 - 0.8 seconds post-stimulus
- **xDAWN components**: 2
- **Classifier**: LinearDiscriminantAnalysis with shrinkage='auto'
- **Cross-validation**: 5-fold

## Testing

Run unit tests:
```bash
pytest tests/ -v
```

Run specific test module:
```bash
pytest tests/test_mapping.py -v
```

## Additional Documentation

- **CONTRIBUTING.md**: Guidelines for contributing to the project
- **DEPLOYMENT.md**: System deployment and setup instructions
- **TO_RUN.md**: Detailed usage examples and command sequences
- **CHANGELOG.md**: Version history and updates

## Architecture

The system follows a modular pipeline architecture:

1. **Data Loading** → Raw EEG + event markers
2. **Preprocessing** → Filtered, downsampled epochs
3. **Feature Extraction** → xDAWN-projected features
4. **Classification** → P300 probability scores per stimulus
5. **Direction Aggregation** → Bin scores → best direction
6. **Cursor Control** → Offline simulation or real-time Pygame

See `docs/architecture.txt` for detailed information.

## Real-time Protocol

The server/client communicate via TCP using JSON messages:

**Client → Server (single epoch):**
```json
{
  "cmd": "epoch",
  "epoch": [[ch1_samples], [ch2_samples], ...],
  "sfreq": 128,
  "stimulus_id": 5
}
```

**Server → Client (response):**
```json
{
  "direction": "UP",
  "scores": {"UP": 1.23, "DOWN": 0.45, "LEFT": 0.67, "RIGHT": 0.89},
  "confidence": 0.68
}
```

## Troubleshooting

- **Import errors**: Ensure all dependencies are installed (`pip install -r requirements.txt`)
- **Dataset not found**: Update `DATA_PATH` in scripts or pass `--data-path` argument
- **Poor classification**: Try adjusting filter frequencies, epoch window, or xDAWN components
- **Server connection issues**: Check firewall settings, ensure port 5000 is available

## Contributing

This is a research/educational project. Contributions, improvements, and bug fixes are welcome!

Please see [CONTRIBUTING.md](CONTRIBUTING.md) for:
- Development setup instructions
- Code style guidelines
- Testing requirements
- Pull request process

## License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.

This code is provided for research and educational purposes. Please also respect the BNCI dataset license terms (non-commercial use).

## Citation

If you use this code in your research, please cite the BNCI 008-2014 dataset:

```
Riccio, A., Simione, L., Schettini, F., Pizzimenti, A., Inghilleri, M., Olivetti Belardinelli, M., ... & Mattia, D. (2013).
Attention and P300-based BCI performance in people with amyotrophic lateral sclerosis.
Frontiers in human neuroscience, 7, 732.
```

## Contact

For questions or issues, please open a GitHub issue or contact the maintainers.

---

**Note**: This project uses deterministic random seeds where possible for reproducibility. Set `PYTHONHASHSEED=0` for full reproducibility across runs.
