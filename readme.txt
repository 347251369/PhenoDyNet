PhenoDyNet

Project background

PhenoDyNet is a dual-branch graph neural network for classifying venous thromboembolism (VTE) phenotypes from whole-blood gene expression profiles. A gene can have similar mean expression across groups even when its co-expression with neighbouring genes differs. PhenoDyNet uses both expression levels and gene relationships to distinguish healthy controls from individuals with a history of VTE and to differentiate recurrence risk groups.

Model overview

The prior-guided cross-phenotype dynamic graph encoder (PCDGE) combines STRING confidence scores with group-specific co-expression to learn how much each neighbouring gene contributes to a target gene. Cross-group attention then integrates the resulting gene representations.

The cross-level multitask contrastive module (CMCM) learns gene weights for each phenotype comparison. The expression branch compares individuals using gene expression levels, while the network branch uses each gene's expression together with that of its functional neighbours.

The differential memory decoder (DMD) retrieves evidence from labelled training samples. It uses validation performance to choose between direct retrieval and residual decoding, which reduces overlap between retrieved evidence and the combined branch predictions.
