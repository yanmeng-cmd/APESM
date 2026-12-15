# Supplementary Experiments

Additional experiments for [APESM](https://github.com/yanmeng-cmd/APESM): multiplier comparisons, ablation, quantized model evaluation and MX arrays. Evaluation scripts are provided. Model assets are available through Git LFS in the linked repository.

## Environment

- Python 3.11 or later and Git LFS.
- Vivado 2022.2 with VX330T/U280 device support for hardware experiments.
- NVIDIA GPU and CUDA toolkit for model evaluation.

## Layout

```text
rtl/           APESM, ablation variants and hardware wrappers
tb/            SV error evaluation
third_party/   LHAM, FABM and MX sources
experiments/   Simulation and implementation flows
models/        Quantized model evaluation (imported weights in models/weights/)
weights/       Included model archive parts
configs/       Experiment settings and checksums
scripts/       Weight import, CUDA build and CSV export
data/          mul8, mul16, ablation, models and MX reference CSVs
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

MNIST and GLUE are provided with the model assets. Download COCO validation data with:

```sh
python3.11 scripts/datasets.py coco --path /datasets/coco2017
```

For ImageNet, download `val_blurred.tar.gz` from the [official download page](https://image-net.org/download-images). Organize the images into synset directories, such as `imagenet/n01440764/*.JPEG`.

Link downloaded or existing datasets:

```sh
python3.11 scripts/assets.py link --dataset coco --path /datasets/coco2017
python3.11 scripts/assets.py link --dataset imagenet --path /datasets/imagenet
```

## Experiments

Each command runs the experiment and exports its CSV results.

| Command | Experiment | CSV output |
|---|---|---|
| `make int` | APESM, LHAM and FABM comparisons | `build/integer/report/mul8.csv`<br>`build/integer/report/mul16.csv` |
| `make ablation` | APESM ablation | `build/ablation/report/ablation.csv` |
| `make models` | Quantized model evaluation | `build/report/models.csv` |
| `make lenet` | LeNet-5 | `build/report/models.csv` |
| `make resnet` | ResNet-50 | `build/report/models.csv` |
| `make mobile` | MobileNetV1-SSD | `build/report/models.csv` |
| `make bert-base` | BERT-base, SST-2 and STS-B | `build/report/models.csv` |
| `make bert-large` | BERT-large, SST-2 and STS-B | `build/report/models.csv` |
| `make mx` | MX multipliers, arrays and LUT breakdown | `build/mx-comparison/report/mx_mul.csv`<br>`build/mx-comparison/report/mx_array.csv`<br>`build/mx-comparison/report/mx_lut.csv` |

Run an individual experiment using the commands above, or run the complete experiment suite with `make all`.

For Gaussian-input accuracy:

```sh
make setup
make accuracy
```

Results are written to `build/report/accuracy.csv`. Input and quantization settings are recorded in `build/matrix_accuracy/protocol.json`.
