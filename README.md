# FB2NRP - Data handling

This repository hosts the **data handling** teaching materials for FB2NRP

It includes:

-   📓 **Notebook** — Colab-ready, teaching data handling methods
-   📓 **How-to Sandbox** — Colab-ready, how-to tools

A rendered Quarto site with Colab launchers is available here:\
👉 [FB2NRP website](https://ggkuhnle.github.io/fb2nrp-datahandling)

------------------------------------------------------------------------

## Structure

-   `notebooks/` — interactive teaching notebooks
-   `howto_sandbox/` — introduction notebook, playground and Python cheat-sheet
-   `scripts/` — `bootstrap.py` (environment set-up) and `helpers.py` (synthetic data)
-   `data/` — pre-computed data used in the notebook

------------------------------------------------------------------------

## Quick start

-   Open notebooks in Google Colab via the website, in Binder, or clone locally:

[![Open in Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ggkuhnle/fb2nrp-datahandling/main?labpath=notebooks%2Fdata_handling.ipynb)

```bash 
git clone https://github.com/ggkuhnle/fb2nrp-datahandling.git 
cd fb2nrp-datahandling 
pip install -r requirements.txt 
jupyter notebook notebooks/data_handling.ipynb
```
