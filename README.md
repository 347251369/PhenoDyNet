# PhenoDyNet

**PhenoDyNet** is a dual-branch graph neural network for classifying venous thromboembolism (VTE) phenotypes from whole-blood gene expression profiles. It distinguishes healthy controls from individuals with a history of VTE and differentiates groups at low, moderate and high risk of recurrence.

## Model overview

1. The graph encoder (**[PCDGE](models/pcdge.py)**) learns how gene relationships vary across phenotypes.
2. **[CMCM](models/cmcm.py)** uses one branch for individual gene expression and another for joint expression with neighbouring genes.
3. The memory decoder (**[DMD](models/dmd.py)**) retrieves similar labelled profiles to refine phenotype predictions.

## Requirements

Python 3.11, PyTorch, NumPy and scikit-learn. Package versions are listed in [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

## Datasets

| GEO ID | Study focus |
| :--- | :--- |
| [GSE48000](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48000) | VTE recurrence risk |
| [GSE19151](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE19151) | Single and recurrent VTE |
| [GSE300129](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE300129) | Thrombosis in critical COVID-19 |
| [GSE126848](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE126848) | Non-alcoholic fatty liver disease |
| [GSE154918](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE154918) | Sepsis and septic shock |

See [datasets/datasets.txt](datasets/datasets.txt) for download links and original publications.

## Training and evaluation

Run [main.py](main.py) with preprocessed expression profiles and gene priors in NPZ format.

```bash
python main.py --data datasets/cohort.npz --priors datasets/priors.npz
```

The program reports **Recall**, **F1** and **AUROC** over five repeats of stratified fivefold cross-validation.
