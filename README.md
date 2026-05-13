# Integrated Crisis Early Warning System and UPFD (User Preference-aware Fake News Detection)

Graph Machine Learning for Integrated Crisis Early Warning System and User Preference-aware Fake News Detection

# Integrated Crisis Early Warning System

Event data consists of coded interactions between socio-political actors (i.e., cooperative or hostile actions between individuals, groups, sectors and nation states). This Dataset consists of events from 1/1/2018 to 10/31/2018 (24 hours time granularity).  

Here is the [link](https://www.dgl.ai/dgl_docs/generated/dgl.data.ICEWS18Dataset.html) for the dataset

## 2022 ICEWS Dataset

Below is the example of 2022 ICEWS Dataset (snapshot of one graph in time t) created by my own from raw table data

![2022 ICEWS Russia vs Ukraine](reports/figures/imgages/ICEWS2022.png)

## 2018 ICEWS Dataset

Below is the example of 2018 ICEWS Dataset (snapshot of "calm" graph in some time window t_1 - t_2 ) downloaded from pytroch Geometric library

![2018 ICEWS Calm environment](reports/figures/imgages/ICEWS2018_baseline.png)


Below is the example of 2018 ICEWS Dataset (snapshot of "syria crisis" graph in some time window t_1 - t_2)

![2018 ICEWS Syria crisis](reports/figures/imgages/ICEWS2018_syria_crisis.png)

## Training

Tried to train Recurrent Event Network from this [paper](https://arxiv.org/pdf/1904.05530) but it costs too much time for train on the full dataset
So, I made a decision to switch for a smaller dataset

# User Preference-aware Fake News Detection

The tree-structured fake news propagation graph classification dataset from the “User Preference-aware Fake News Detection” paper. It includes two sets of tree-structured fake & real news propagation graphs extracted from Twitter. For a single graph, the root node represents the source news, and leaf nodes represent Twitter users who retweeted the same root news. A user node has an edge to the news node if and only if the user retweeted the root news directly. Two user nodes have an edge if and only if one user retweeted the root news from the other user. Four different node features are encoded using different encoders. Please refer to GNN-FakeNews repo for more details.  

Here is the [link](https://pytorch-geometric.readthedocs.io/en/2.5.0/generated/torch_geometric.datasets.UPFD.html) for the dataset

## Real News

![Real News](reports/figures/imgages/UPFD_gossipcop_1_real.png)

## Fake News

![Fake News](reports/figures/imgages/UPFD_gossipcop_11_fake.png)

## Training

Trained succesfully model from this [paper](https://arxiv.org/pdf/2104.12259) and also classic GraphSAGE. Results shared in [reports](reports)

## Predictions

### Real News

![Prediction for 3411 real news](reports/figures/imgages/UPFD_gossipcop_test_3411_real.png)

### Fake News

![Prediction for 187 fake news](reports/figures/imgages/UPFD_gossipcop_test_187_fake.png)

## Useful links

https://texty.org.ua/projects/113693/carousel-of-emotions-manipulation-level-of-ukrainian-telegram-channels/

https://www.openminds.ltd/reports/the-kremlin-connection-mapping-telegram-networks-in-russia-ukraine-and-belarus

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         src and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── src   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes src a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------

