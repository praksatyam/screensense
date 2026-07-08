# ScreenSense

ScreenSense is a research repository for evaluating and comparing signal processing and deep learning approaches for near-field sensing and localization tasks. The project combines simulation code, baseline implementations, training pipelines, and experiment scripts in a single reproducible framework.

![RP Poster](results/poster.png "wassup dog :D")


This project is part of the [Research Project](https://github.com/TU-Delft-CSE/Research-Project) in collaboration with the Embedded AI Lab at [TU Delft](https://github.com/TU-Delft-CSE).

## Overview

The repository includes:
- baseline methods such as matched filtering, MUSIC, and neural variants;
- implementations inspired by the [AI-Subspace-Methods](https://github.com/ShlezingerLab/AI-Subspace-Methods) framework;
- training and evaluation pipelines for different array sizes, noise levels, and trajectories;
- experiment scripts for robustness, comparison, and complexity analysis.

## Setup

### 1. Environment setup
Create and activate a Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
Install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Run experiments or training
Example experiment entry points are available under the [experiments](experiments) directory. For example:

```bash
python experiments/30_realistic_robustness.py
```

### 4. Run Demo
The demo uses the trained models and core algorithms for simulation. Launch it using:
```bash
python experiments/demo_live.py
```

Training scripts are available under [training](training). You can also inspect the [AI-Subspace-Methods](AI-Subspace-Methods) folder for the underlying subspace-method implementation.

## Project structure

The repository is organized into the following main components:

- [AI-Subspace-Methods](AI-Subspace-Methods): reference implementation of the AI-aided subspace methods, including training, simulation, evaluation, and plotting code.
  - [AI-Subspace-Methods/src](AI-Subspace-Methods/src): core source modules for data handling, model definitions, training loops, evaluation, plotting, signal creation, and system modeling.
  - [AI-Subspace-Methods/data](AI-Subspace-Methods/data): datasets, simulations, and pretrained weights used by the reference pipeline.
  - [AI-Subspace-Methods/results](AI-Subspace-Methods/results): generated experiment outputs and trajectory evaluation artifacts.
- [baselines](baselines): classical and neural baseline methods such as matched filtering, MUSIC, and CNN-based variants.
- [core](core): shared simulation and physics-related building blocks for arrays, fingers, OFDM signals, and trajectories.
- [experiments](experiments): reproducible experiment scripts for robustness analysis, model comparison, array sweeps, trajectory studies, and complexity evaluation.
- [training](training): training scripts for the different models and configurations.
- [results](results): high-level result figures and tables produced from the experiments.
- [checkpoints](checkpoints): pre-trained model checkpoint files for quick reuse.
- [notebook](notebook): exploratory notebooks for signal analysis and modulation experiments.
- [config.py](config.py): global hyperparameters and configuration values used across the project.
- [requirements.txt](requirements.txt): Python dependencies for the repository.

## Paper

The associated paper is available here:

https://resolver.tudelft.nl/uuid:0674d18a-6396-4edb-bd0e-4f3f65ecefe9

If you use this repository in your work, please cite the relevant paper.


