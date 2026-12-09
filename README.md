# CM-CEFM
Source code for the following paper:  P. Dong, R. Li, S. Gao, and Q. Wu, “Explainable Cross-Modal Foundation Model for ISAC Channel Estimation,” *IEEE Journal of Selected Topics in Signal Processing*, to be published, 2026.

Please cite this paper when using the codes.

# Instructions

Reading the following sections in order will help better understand all the codes.

## MATLAB

**ISAC_generate_near_L3.m**  
Generates near-field ISAC datasets with `L=K=3` and `X=1, 2, 3`.

**ISAC_generate_near_L6.m**  
Generates near-field ISAC datasets with `L=K=6` and `X=1, 2, 3, 4, 5, 6`.

**ISAC_generate_far_L3.m**  
Generates far-field ISAC datasets with `L=K=3` and `X=1, 2, 3`.

**ISAC_generate_far_L6.m**  
Generates far-field ISAC datasets with `L=K=6` and `X=1, 2, 3, 4, 5, 6`.

**hybrid_field.m**  
Generates hybrid-field ISAC test datasets for `L=3, X=2` and `L=6, X=4`.

## Python

**CM-CEFM.py**  
Trains and tests CM-CEFM using mixed-SNR near-field datasets with different numbers of paths and overlapping scatterers.

**CM-CEFM_matched_training.py**  
Trains and tests CM-CEFM for a matched near-field scenario with `L=K=3` and `X=1`.

**CM-CEFM_L=K=1-6,X=1.py**  
Evaluates CM-CEFM under different numbers of paths (`L=K=1–6`) with `X=1`.

**CM-CEFM_L=K=6,X=1-6.py**  
Evaluates CM-CEFM with `L=K=6` and different numbers of overlapping scatterers (`X=1–6`).

**CM-CEFM_far_hybrid_field.py**  
Trains CM-CEFM on near-field data and tests its generalization to far-field and hybrid-field scenarios.

**SHAP.py**  
Performs SHAP-based interpretability analysis of the communication and radar sensing modalities.

# Environment

These models are implemented in TensorFlow/Keras. A suggested environment is:

- Python 3.10
- TensorFlow 2.15.0
- Transformers 4.37.2
- SHAP 0.44.1
