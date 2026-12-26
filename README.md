# FedRankCredit

FedRankCredit is a federated learning method for glaucoma detection. It selects an aggregation strategy by measuring how each candidate model improves the ranking of positive and negative cases across clients.

## Datasets

The paper evaluates FedRankCredit on both datasets listed below. This repository provides training, validation, and inference code for **FedGlaucoBench**.

| Dataset | Download | Access code |
| --- | --- | --- |
| FedGlaucoBench | [Baidu Netdisk](https://pan.baidu.com/s/1LSSJjM9X1CB4GHd34Tsuvg?pwd=9eci) | `9eci` |
| FairFedMed-Oph | [Hugging Face](https://huggingface.co/datasets/harvardairobotics/FairFedMed) | — |

For training and validation, specify the FedGlaucoBench root directory containing `client_01` through `client_08`. Each client directory must contain `manifest.csv` and an `images/` subdirectory.

## Method Overview

![FedRankCredit workflow showing local training, candidate generation, case-pair stratification, ranking credit assignment, and candidate selection under a two-fold risk constraint](assets/fedrankcredit.png)
