# DSC — Dangerous Spider Classifier

A small Flask app that classifies a spider photo into one of six groups using a
PyTorch model, and flags whether that group is dangerous. Intended for local,
academic use only.

Classes and danger labels come from [`class_labels.csv`](class_labels.csv).

<img src="data/screenshots/dsc-screenshot.png" alt="Screenshot of the Dangerous Spider Classifier web app" width="400">

## Setup

```sh
uv sync
```
`uv` is the perferred package manager for this project. To install `uv` follow the instructions found at [https://docs.astral.sh/uv/#installation](https://docs.astral.sh/uv/#installation) 

The model is the MobileNetV2 trained in
[`Spider_MobileNetV2_Training.ipynb`](Spider_MobileNetV2_Training.ipynb). Its weights are in
`models/SpiderModel_mobilenetv2_stage4.pth` (or set `DSC_MODEL_PATH`). The file can be a checkpoint dict
(`model_state_dict`, `class_names`, `image_size`) or a plain `state_dict`.

**Class order:** the notebook trains with `ImageFolder`, so output index *i* is the *i*-th class
folder in alphabetical order, not `class_id` from `class_labels.csv`. The app takes the order from
the checkpoint's `class_names` (alphabetical if missing) and maps each output to its CSV class by name.

**Preprocessing** matches the notebook's evaluation transform: Resize((288, 288)) -> ImageNet
normalisation. On the 540 test images this gives around 89% species accuracy and 96%
dangerous/not-dangerous accuracy.

**10-crop test-time augmentation** (`DSC_TEN_CROP=1`, or `--ten-crop` for
`scripts/evaluate_model.py`) matches the last cell of the notebook: resize the short side to
336/288 × the input size, take the 4 corner and center crops plus their horizontal flips, and
average the 10 softmax outputs. This the default app behavior now.

## Demo images

Run `uv run python scripts/download_demo_images.py` to download the test split
from `dataset_metadata.csv` into `data/demo/`. The **Classify a random demo image** button picks
one at random. If you put the images in subfolders named after a class
(`data/demo/widow/img1.jpg`, `data/demo/orb_weaver/img2.jpg`, …), the app also
shows the true label and whether the prediction was correct.

## Run

```sh
uv run dsc            # http://127.0.0.1:5000
uv run dsc --debug    # auto-reload while developing
```

## Configuration

These are optional. 

| Env var          | Default                                     | Purpose                                      |
|------------------|---------------------------------------------|----------------------------------------------|
| `DSC_MODEL_PATH` | `models/SpiderModel_mobilenetv2_stage4.pth` | Model weights                                |
| `DSC_DEMO_DIR`   | `data/demo`                                 | Folder of demo images                        |
| `DSC_LABELS`     | `class_labels.csv`                          | Class label CSV                              |
| `DSC_DEVICE`     | `cpu`                                       | `cpu`, `cuda` or `mps`                       |
| `DSC_TEN_CROP`   | `true`                                      | `true` to use 10-crop test-time augmentation |
| `DSC_IMAGE_SIZE` | `288`                                       | Model input size                             |

Relative paths are resolved from the project root.
