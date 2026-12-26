# The sub-models

The surrogate model consists of 180 sub-models: for each of the 90 subsets of the design space (`dataset.md`) one
sub-model predicts the energy use intensity (EUI) of a zone and one its thermal autonomy (TA). The files are in
`models/`, and `models/models.csv` lists them with their network, test accuracy and SHA-256 checksum.

## Network

Each sub-model is a feed-forward neural network with one output. The inputs are the four zone parameters and, for every
exterior side, the window-to-wall ratio, the shade size, the context-to-sky ratio, the sky view and the adiabatic share:
4 + 5n inputs for n exterior sides. The inputs and the target are normalized with the mean and the standard deviation
of the training file; these values are stored with the sub-model.

The architecture and the training settings were found by a search with a genetic algorithm (NSGA-II), run once per
indicator and number of exterior sides. The configuration found was then used to train the sub-models of all subsets
with that number of exterior sides, each on the training file of its own subset.

| Indicator | Exterior sides | Hidden layers | Activation | Learning rate | Epochs | Step | Gamma | Length | Batch size | Optimizer | Sub-models |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EUI | 1 | 176-109-187-106 | ReLU | 0.0222 | 1,319 | 47 | 0.696 | 1,718 | 1,873 | AdamW | 24 |
| EUI | 2 | 152-143-67-142-90 | ELU | 0.0325 | 1,259 | 18 | 0.822 | 1,820 | 1,632 | AdamW | 36 |
| EUI | 3 | 93-193-67-110-110 | ELU | 0.0291 | 1,304 | 45 | 0.845 | 881 | 1,000 | AdamW | 24 |
| EUI | 4 | 185-112-30 | ELU | 0.0160 | 2,000 | 41 | 0.880 | 864 | 1,494 | AdamW | 6 |
| TA | 1 | 165-204-250-98-106 | Tanh | 0.0073 | 1,976 | 45 | 0.846 | 1,348 | 4,794 | AdamW | 24 |
| TA | 2 | 95-177-96-114-113-122 | Tanh | 0.0826 | 2,000 | 48 | 0.970 | 249 | 1,000 | SGD | 36 |
| TA | 3 | 127-140-47 | Tanh | 0.0195 | 1,887 | 21 | 0.869 | 1,253 | 4,435 | AdamW | 24 |
| TA | 4 | 207-206-52-66-54 | ELU | 0.0033 | 1,103 | 33 | 0.894 | 1,817 | 2,566 | AdamW | 6 |

The learning-rate scheduler multiplies the learning rate by gamma every "step" epochs during the first "length" epochs.
The scripts are in `training/`: `trainMain_<n>s*.py` holds the configuration of one row of the table, and
`hyperparameterOptimization.py` is the search. The folder has no separate script for the EUI sub-models with three
exterior sides; their configuration is the row of the table.

## Files

A file name carries the subset, the network and the indicator:

`ANN_<n>_<sides>_<insulation>_<glazing>_<max>max_<mae>mae_<mape>mape_<r2>r2_<layers>x<sizes>_<EUI|TA>_sscsrsv.pth`

- `<n>_<sides>`: number and letters of the exterior sides; `<insulation>`: `0`, `0025` or `005`; `<glazing>`: `0` or `1`;
- `<max>`, `<mae>`, `<mape>`, `<r2>`: maximum absolute error, mean absolute error, mean absolute percentage error and
  coefficient of determination on the test file, as computed when the sub-model was trained;
- `<layers>x<sizes>`: number and widths of the hidden layers.

The plugin finds the sub-model of a zone by the first four fields and the indicator, so the names must not be changed.

A file is a PyTorch checkpoint, a dictionary with these entries:

| Entry | Content |
|---|---|
| `input_size`, `output_size`, `hidden_layer_sizes`, `activation_function` | the network |
| `model_state` | the weights, as 32-bit floating-point numbers |
| `normalization_params` | `x_mean`, `x_std`, `y_mean`, `y_std` |
| `epoch` | number of training epochs |

## Loading a sub-model

```python
import torch
from MultiLayerNN import MultiLayerNN          # python_backend/MultiLayerNN.py

ck = torch.load(path, map_location="cpu", weights_only=True)
net = MultiLayerNN(ck["input_size"], ck["hidden_layer_sizes"], ck["output_size"], ck["activation_function"])
net.load_state_dict(ck["model_state"])
net.eval()

norm = ck["normalization_params"]
x = (inputs - norm["x_mean"]) / norm["x_std"]   # inputs: a tensor with one row per zone, in the order given below
y = net(x) * norm["y_std"] + norm["y_mean"]     # EUI in kWh/m2.year, or TA in %
```

Order of the inputs: width, length, height, rotation; then the window-to-wall ratio of every exterior side, the shade
size of every exterior side, the context-to-sky ratio, the sky view and the adiabatic share, the sides within each group
in the order north, west, south, east.

## Selection of the sub-model of a zone

A side of a zone is exterior unless its adiabatic share equals 1. The key of a zone has four parts: the number of
exterior sides, their letters, the insulation thickness and the glazing type. For example, `2_nw_0025_1` names the
sub-models of a zone with exterior walls to the north and west, 0.025 m of insulation and double glazing. The EUI and
the TA sub-model of the zone are the two files that carry this key (`python_backend/model_selector.py`).

## Training and test data

The TA sub-models were trained on the training files of the dataset. The EUI sub-models were trained on a second sample
of the same zone model with the same parameter ranges; this sample is not part of the deposit. The accuracy of all 180
sub-models in `models.csv` was measured on the test files of the dataset. The values printed in the file names of the
EUI sub-models refer to the test files of their own sample.

## Test accuracy

Measured on the test files of the dataset, 899,332 zones (`examples/evaluate_submodels.py`):

| Indicator | Exterior sides | Sub-models | MAE, range | MAE, median | Maximum error, range |
|---|---|---|---|---|---|
| EUI (kWh/m²·year) | 1 | 24 | 0.0534–0.1096 | 0.0719 | 3.27–6.84 |
| | 2 | 36 | 0.0536–0.0889 | 0.0693 | 1.56–11.93 |
| | 3 | 24 | 0.1010–0.1563 | 0.1226 | 2.32–8.13 |
| | 4 | 6 | 0.1184–0.1326 | 0.1287 | 2.87–7.93 |
| TA (percentage points) | 1 | 24 | 0.2182–0.2904 | 0.2390 | 18.03–71.46 |
| | 2 | 36 | 0.2239–0.3093 | 0.2659 | 7.60–33.40 |
| | 3 | 24 | 0.2797–0.3892 | 0.3380 | 7.44–18.64 |
| | 4 | 6 | 0.2983–0.3668 | 0.3294 | 6.26–12.02 |

MAE: mean absolute error. The coefficient of determination is between 0.9922 and 0.9997 for the EUI sub-models and
between 0.9839 and 0.9985 for the TA sub-models. The mean errors are small, but single zones are mispredicted by up to
about 12 kWh/m²·year and about 70 percentage points; the largest errors occur in small zones.
