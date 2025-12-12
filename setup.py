"""
P300BCI-Speller-Cursor
Production-ready Brain-Computer Interface using BNCI 008-2014 dataset
"""

from setuptools import setup, find_packages
import os

# Read the README for the long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements from requirements.txt
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="p300bci-speller-cursor",
    version="1.0.0",
    author="Dakksh Gupta",
    author_email="dakkshgupta@gmail.com",
    description="P300BCI-Speller-Cursor: P300 BCI system for cursor control using BNCI 008-2014 dataset",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Dakksh-Git/P300BCI-Speller-Cursor",
    project_urls={
        "Bug Reports": "https://github.com/Dakksh-Git/P300BCI-Speller-Cursor/issues",
        "Source": "https://github.com/Dakksh-Git/P300BCI-Speller-Cursor",
        "Documentation": "https://github.com/Dakksh-Git/P300BCI-Speller-Cursor/blob/main/README.md",
    },
    packages=find_packages(where=".", include=["src", "src.*"]),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Human Machine Interfaces",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "jupyter>=1.0.0",
            "ipykernel>=6.0.0",
            "flake8>=4.0.0",
            "black>=22.0.0",
            "isort>=5.10.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "p300-train=src.train:main",
            "p300-simulate=src.simulate:main",
            "p300-server=src.realtime_server:main",
            "p300-client=src.pygame_client:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.txt", "*.md"],
    },
    keywords=[
        "brain-computer-interface",
        "BCI",
        "EEG",
        "P300",
        "signal-processing",
        "machine-learning",
        "neuroscience",
        "xDAWN",
        "LDA",
        "cursor-control",
    ],
    license="Apache-2.0",
)
