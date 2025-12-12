# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- CONTRIBUTING.md with development guidelines and setup instructions
- CITATION.cff for academic citation support
- .gitattributes for cross-platform line ending normalization
- GitHub issue templates (bug report and feature request)
- CHANGELOG.md for tracking project versions

### Changed
- Updated .gitignore to exclude Jupyter notebooks and BCI_Comp_III dataset

## [1.0.0] - 2025-12-12

### Added
- Initial release of P300BCI-Speller-Cursor
- BNCI 008-2014 dataset support with data loading and epoch extraction
- EEG preprocessing pipeline with bandpass filtering and baseline correction
- xDAWN spatial filtering for P300 enhancement
- Binary P300 classifier using LDA and Logistic Regression
- Direction mapping (Approach 2) for 4-direction cursor control
- Offline cursor simulation with performance metrics
- Real-time TCP server for live classification
- Pygame client for visual cursor control
- Comprehensive test suite with >80% coverage
- Documentation including architecture, deployment, and usage guides

### Features Included
- **Data Loading**: BNCI 008-2014 P300 speller dataset (.mat files)
- **Preprocessing**: Bandpass filtering (0.1-10 Hz), downsampling (128 Hz), baseline correction
- **Feature Extraction**: xDAWN spatial filtering for dimensionality reduction
- **Classification**: Binary P300 detector with LDA and Logistic Regression
- **Direction Mapping**: Row/column stimuli aggregation into 4-direction bins
- **Offline Simulation**: Test classifier with cursor movement simulation
- **Real-time Server**: TCP server accepting epoch windows, returning direction decisions
- **Pygame Client**: Interactive visual cursor control with live feedback

### Documentation
- README.md with project overview and structure
- TO_RUN.md with execution instructions
- DEPLOYMENT.md with system setup guidelines
- Architecture documentation in docs/

---

## Version Information

### Versioning Policy
This project follows [Semantic Versioning](https://semver.org/):
- **MAJOR**: Breaking API changes, incompatible updates
- **MINOR**: New features, backward-compatible additions
- **PATCH**: Bug fixes, minor improvements

### Release Schedule
Stable releases are made as needed for significant feature additions or bug fixes.
Development happens on feature branches, merged via pull requests.

---

## How to Report Issues

Found a bug or have a feature request? Please [open an issue](https://github.com/Dakksh-Git/P300BCI-Speller-Cursor/issues) with:
- Clear description of the problem or feature
- Steps to reproduce (for bugs)
- Expected vs actual behavior
- Python version and environment details

---

## How to Contribute

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, code style, testing requirements, and pull request guidelines.

---

## Deprecation Notice

Currently, no deprecated features. When features are deprecated:
1. They will be marked as deprecated in the code with warnings
2. Deprecation will be documented in release notes
3. At least one major version will pass before removal

Example deprecation timeline:
```
v1.1.0 - Feature deprecated (still functional with warnings)
v2.0.0 - Feature removed
```

---

## Links

- **Repository**: https://github.com/Dakksh-Git/P300BCI-Speller-Cursor
- **Issues**: https://github.com/Dakksh-Git/P300BCI-Speller-Cursor/issues
- **Contributing**: [CONTRIBUTING.md](CONTRIBUTING.md)
