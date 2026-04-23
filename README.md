# Julia Parallel Machine Learning Pipeline

A modular Machine Learning pipeline for experiment parallelization and model evaluation in Julia (Tested on v1.12.2). This framework utilizes Julia's native distributed computing and multithreading capabilities to accelerate cross-validation and hyperparameter tuning.

## Overview

This repository provides an architecture for classification tasks. It handles the ML lifecycle: from feature extraction and preprocessing to model training, evaluation, and ensemble aggregation. 

Core algorithms and training logic are divided into individual modules within the `pipeline/` directory, while the `template_extended_parallel.ipynb` notebook serves as the execution interface to orchestrate parallel tasks and visualize results.

## Capabilities

* **Parallel Execution:** Implements multi-threading (`Threads.@threads`) and distributed processing for concurrent model training and evaluation loops.
* **Architecture:** Logic is divided into specific scripts for Artificial Neural Networks (`anns.jl`), ensemble methods (`ensemble.jl`), dimensionality reduction (`dimension_reduction.jl`), and cross-validation (`crossv_other.jl`).
* **Algorithm Support:** Evaluation blocks for ML models using `MLJ.jl`, `ScikitLearn.jl`, and `Flux.jl` (ANNs, SVMs, Decision Trees, k-NN, Naive Bayes, XGBoost).
* **Ensemble Methods:** Support for aggregation techniques, including Bagging and Voting ensembles.
* **Feature Engineering:** Modules for dimensionality reduction (PCA, t-SNE) and data preprocessing.

## Technology Stack

* **Language:** Julia v1.12.2 (Backwards compatible with v1.11.x)
* **Machine Learning Frameworks:** `MLJ.jl`, `Flux.jl`, `ScikitLearn.jl`, `XGBoost.jl`
* **Data Manipulation:** `DataFrames.jl`, `CSV.jl`
* **Data Visualization:** `Plots.jl`, `StatsPlots.jl`

## Project Structure

```text
Julia-ML-Parallel-Template/
├── environment/                # Julia environment (Project.toml & Manifest.toml)
├── pipeline/                   # ML modules
│   ├── anns.jl                 # Artificial Neural Network architectures (Flux.jl)
│   ├── crossv_other.jl         # Cross-validation strategies and metrics
│   ├── dimension_reduction.jl  # PCA, t-SNE, and feature extraction
│   ├── ensemble.jl             # Voting, Bagging, and aggregation logic
│   ├── utils.jl                # Helper functions for data loading and plotting
│   └── main.jl                 # Central orchestrator script
├── requirements.jl             # Environment activation and dependency installation script
└── template_extended_parallel.ipynb  # Interactive Jupyter Notebook for experiment execution
```

## Setup & Execution

**1. Instantiate the Julia Environment:**
The project includes a precise `Manifest.toml` ensuring exact dependency resolution for Julia 1.12.2. Run the provided requirements script to activate the local environment and instantiate all packages.

```bash
julia requirements.jl
```
*(Note: This script activates the environment in the `./environment/` directory and installs required packages like `MLJ`, `Flux`, and `CUDA` if hardware is available).*

**2. Launch Jupyter Notebook / IJulia:**
```bash
julia -e 'using IJulia; notebook(dir=".")'
```

## Usage

1. Open `template_extended_parallel.ipynb` in your Jupyter environment.
2. The notebook automatically imports the modules from the `pipeline/` directory.
3. Configure your dataset paths and hyperparameters.
4. Execute the cells to trigger parallel cross-validation. The system will output aggregated metrics (Accuracy, F1-Score) and execution times across all evaluated architectures.

## ⚖️ License

MIT License

Copyright (c) 2026 Pablo Soage Rodas

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.