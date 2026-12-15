# Supplementary Experiments

Additional experiments for [APESM](https://github.com/yanmeng-cmd/APESM): multiplier comparisons, ablation, quantized model evaluation and MX arrays. Pretrained quantized models and evaluation scripts are provided.

## Environment

- Python 3.11 or later and Git LFS.
- Vivado 2022.2 with VX330T/U280 device support for hardware experiments.
- NVIDIA GPU and CUDA toolkit for model evaluation.

## Layout

```text
rtl/           APESM, ablation variants and hardware wrappers
tb/            SV error evaluation
third_party/   LHAM reconstruction, FABM/MX sources and papers
experiments/   Simulation and implementation flows
models/        Quantized model evaluation (imported weights in models/weights/)
weights/       Included model archive parts
configs/       Experiment settings and checksums
scripts/       Weight import, CUDA build and CSV export
data/          mul8, mul16, ablation, models and MX reference CSVs
plots/         Figure generation
```

## Setup

From the APESM repository root:

```sh
git lfs pull
cd addition2
export PYTHON=python3.11 BASE_PYTHON=python3.11
```

For hardware experiments:

```sh
source /path/to/Vivado/2022.2/settings64.sh
```

For model evaluation:

```sh
make model-setup
make weights
```

## Datasets

MNIST and GLUE assets are included. Download COCO validation data with:

```sh
python3.11 scripts/datasets.py coco --path /datasets/coco2017
```

For ImageNet, obtain the archive (`val_blurred.tar.gz`) through the [official download page](https://image-net.org/download-images). Prepare the images in synset directories, such as `imagenet/n01440764/*.JPEG`.

Link downloaded or existing datasets:

```sh
python3.11 scripts/assets.py link --dataset coco --path /datasets/coco2017
python3.11 scripts/assets.py link --dataset imagenet --path /datasets/imagenet
```

MobileNetV1-SSD LP uses per-channel UINT8 weights and the original LP multiplier in all 47 convolutions. The included model achieves 14.155 COCO AP. Its parameters are loaded by the supplied integer inference adapter.

## Experiments

Each command runs the experiment and exports its CSV results.

| Command | Experiment | CSV output |
|---|---|---|
| `make int` | APESM, LHAM and FABM comparisons | `build/integer/report/mul8.csv`, `mul16.csv` |
| `make ablation` | APESM ablation | `build/ablation/report/ablation.csv` |
| `make models` | Quantized model evaluation | `build/report/models.csv` |
| `make lenet` | LeNet-5 | `build/report/models.csv` |
| `make resnet` | ResNet-50 | `build/report/models.csv` |
| `make mobile` | MobileNetV1-SSD | `build/report/models.csv` |
| `make bert-base` | BERT-base, SST-2 and STS-B | `build/report/models.csv` |
| `make bert-large` | BERT-large, SST-2 and STS-B | `build/report/models.csv` |
| `make mx` | MX multipliers, arrays and LUT breakdown | `build/mx-comparison/report/mx_mul.csv`, `mx_array.csv`, `mx_lut.csv` |

Run an individual experiment using the commands above, or run the complete experiment suite with `make all`.

For Gaussian-input accuracy:

```sh
make setup
make accuracy
```

Results are written to `build/report/accuracy.csv`. Input and quantization settings are recorded in `build/matrix_accuracy/protocol.json`.


Run the plotting script directly:

```sh
python3.11 plots/plot.py
```

Results: `build/plots/`.

FABM precision is cited from its paper because its signed operands differ from the unsigned test protocol. MX precision is also cited from its paper. APESM precision is evaluated by the supplied code. Legacy integer comparisons are retained only as reference CSVs. Model CSVs store raw metric values. Apply the paper's display scale when formatting them.
