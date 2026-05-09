# ST-DR: Uncovering Global Policy Contagion

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Causal Inference](https://img.shields.io/badge/Causal-Inference-blue.svg)]()

This repository contains the official implementation of the paper:
**"Uncovering the latent architecture of global policy contagion in interconnected markets"**

## Key Features
- **MTGCN + HMM Integration:** Captures network interference and hidden regime shifts simultaneously.
- **EGS Regularization:** Ensures B-robustness against heavy-tailed economic shocks.
- **ST-DR Solver:** Provides semiparametrically efficient causal estimates with Neyman orthogonality.

## Installation
```bash
git clone [https://github.com/moonsukang0223/ST-DR-Policy-Contagion.git](https://github.com/moonsukang0223/ST-DR-Policy-Contagion.git)
cd ST-DR-Policy-Contagion
conda env create -f environment.yml
conda activate stdr-env