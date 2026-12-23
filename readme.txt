PhenoDyNet
==========

PhenoDyNet is a dual-branch graph neural network for classifying venous
thromboembolism (VTE) phenotypes from whole-blood gene expression profiles.
It distinguishes healthy controls from individuals with a history of VTE
and differentiates groups at low, moderate and high risk of recurrence.

Model overview
--------------

1. The graph encoder (PCDGE) learns how gene relationships vary across
   phenotypes.
2. CMCM uses one branch for individual gene expression and another for
   joint expression with neighbouring genes.
3. The memory decoder (DMD) retrieves similar labelled profiles to refine
   phenotype predictions.

Requirements
------------

Python 3.11, PyTorch, NumPy and scikit-learn

    python -m pip install -r requirements.txt

Datasets
--------

GEO ID      Study focus                          Samples
GSE48000    VTE recurrence risk                      132
GSE19151    Single and recurrent VTE                 133
GSE300129   Thrombosis in critical COVID-19          112
GSE126848   Non-alcoholic fatty liver disease         57
GSE154918   Sepsis and septic shock                   79

See datasets/datasets.txt for download links and publications.

Training and evaluation
-----------------------

Run the model with preprocessed expression profiles and gene priors in NPZ format.

    python main.py --data datasets/cohort.npz --priors datasets/priors.npz

The program reports Recall, F1 and AUROC over five repeats of stratified
fivefold cross-validation.
