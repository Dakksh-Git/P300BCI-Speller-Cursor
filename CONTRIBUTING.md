# Contributing to P300BCI-Speller-Cursor

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing to this project.

## Getting Started

### Development Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Dakksh-Git/P300BCI-Speller-Cursor.git
   cd P300BCI-Speller-Cursor
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\Activate.ps1
   ```

3. **Install dependencies in development mode**
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

4. **Run tests to verify installation**
   ```bash
   pytest tests/
   ```

5. **Download the dataset** (if needed)
   - Download BNCI 008-2014 dataset from [BNCI Horizon](https://bnci-horizon-2020.eu/database/data-sets)
   - Place `.mat` files in `BNCI_dataset/` directory

## Development Guidelines

### Code Style

- **Python**: Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- **Line length**: Maximum 100 characters (soft limit 80)
- **Imports**: Use absolute imports, organize with `isort`
- **Docstrings**: Use NumPy-style docstrings for functions and classes

Example:
```python
def apply_bandpass_filter(signal, low_freq=0.1, high_freq=10.0, fs=250):
    """
    Apply bandpass filter to EEG signal.
    
    Parameters
    ----------
    signal : ndarray, shape (n_channels, n_samples)
        Input EEG signal.
    low_freq : float, default=0.1
        Low frequency cutoff (Hz).
    high_freq : float, default=10.0
        High frequency cutoff (Hz).
    fs : float, default=250
        Sampling frequency (Hz).
        
    Returns
    -------
    filtered_signal : ndarray, shape (n_channels, n_samples)
        Bandpass filtered signal.
    """
```

### Testing Requirements

- **Coverage**: Aim for >80% test coverage in modified files
- **Unit tests**: Write tests for new functions and classes
- **Test location**: Place tests in `tests/` directory with `test_` prefix
- **Run tests locally**:
  ```bash
  pytest tests/ -v --cov=src
  ```

### Commit Messages

Follow conventional commit format:
```
type(scope): subject

body

footer
```

**Types**: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

**Example**:
```
feat(classifier): add model serialization with pickle

Add save_model() and load_model() functions to classifier.py
for easy model persistence and deployment.

Closes #42
```

## Submitting Changes

### 1. Create a Feature Branch
```bash
git checkout -b feat/feature-name
# or for bug fixes: git checkout -b fix/bug-name
```

### 2. Make Your Changes
- Keep commits atomic and focused
- Include test coverage for new functionality
- Update documentation if needed

### 3. Run Quality Checks
```bash
pytest tests/ -v
# Optional: check with linters
# flake8 src/ scripts/
```

### 4. Push and Create a Pull Request
```bash
git push origin feat/feature-name
```

On GitHub, create a Pull Request with:
- Clear title describing the change
- Reference to related issues (#issue-number)
- Description of what and why you changed it
- Test results showing coverage

### Pull Request Requirements
- [ ] Tests pass (`pytest tests/`)
- [ ] Code follows style guidelines
- [ ] Docstrings added/updated
- [ ] CHANGELOG.md updated
- [ ] No breaking changes to public API (or documented)

## Reporting Issues

### Bug Reports
Include:
- **System info**: OS, Python version, relevant library versions
- **Reproduction steps**: Minimal code to reproduce
- **Expected vs actual behavior**
- **Error traceback** if applicable

### Feature Requests
Include:
- **Use case**: What problem does it solve?
- **Proposed solution**: How should it work?
- **Alternatives**: Other approaches considered

## Project Structure Reference

```
src/
├── data_loader.py      # BNCI dataset loading
├── preprocess.py       # EEG signal preprocessing
├── features.py         # xDAWN spatial filtering
├── classifier.py       # P300 classification
├── mapping.py          # Stimulus-to-direction mapping
├── simulate.py         # Offline simulation
├── realtime_server.py  # Real-time TCP server
└── pygame_client.py    # Pygame visualization

tests/
├── test_preprocess.py
├── test_classifier.py
└── test_mapping.py

scripts/
├── train_wads2004.py         # Model training
├── simulate_cursor_control.py # Simulation
└── ... (analysis and visualization scripts)
```

## Documentation

- **Code comments**: Explain "why", not "what"
- **Module docstrings**: Brief description at top of .py files
- **README updates**: Update for new features or API changes
- **Examples**: Add scripts in `scripts/` for new capabilities

## Questions or Need Help?

- Check existing [Issues](https://github.com/Dakksh-Git/P300BCI-Speller-Cursor/issues)
- Review [DEPLOYMENT.md](DEPLOYMENT.md) for system setup
- See [TO_RUN.md](TO_RUN.md) for running examples
- Open a Discussion or Issue on GitHub

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (see [LICENSE](LICENSE)).

Thank you for contributing! 🎉
