"""Spider species classifier: label loading, model loading and inference.

The model is the MobileNetV2 fine-tuned in Spider_MobileNetV2_Training.ipynb:
torchvision ``mobilenet_v2`` with ``classifier[1]`` replaced by a 1280 -> 6 linear layer.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

# Same normalisation as the notebook (ImageNet statistics).
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE = 288 
# 10-crop TTA in the notebook resizes the short side to 336 and takes 288px crops.
# Keep that ratio for other crop sizes.
TEN_CROP_RESIZE_RATIO = 336 / 288


@dataclass(frozen=True)
class SpiderClass:
    class_id: int
    key: str  # raw spider_group value from the CSV
    dangerous: bool

    @property
    def name(self) -> str:
        """Human-readable species group name, e.g. 'Common House Spider'."""
        return self.key.replace("_", " ").title()


def load_labels(csv_path: Path) -> list[SpiderClass]:
    """Read class_labels.csv and return classes ordered by class_id."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    classes = [
        SpiderClass(
            class_id=int(row["class_id"]),
            key=row["spider_group"].strip(),
            dangerous=row["dangerous_label"].strip().lower() == "dangerous",
        )
        for row in rows
    ]
    classes.sort(key=lambda c: c.class_id)
    return classes


def build_model(num_classes: int) -> nn.Module:
    """MobileNetV2 with the final linear layer resized to ``num_classes``."""
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


class SpiderClassifier:
    def __init__(
        self,
        model_path: Path,
        classes: list[SpiderClass],
        device: str = "cpu",
        *,
        ten_crop: bool = False,
        image_size: int | None = DEFAULT_IMAGE_SIZE,
    ) -> None:
        """Load a model for inference.

        ten_crop: use 10-crop test-time augmentation (4 corners + center, each also
            flipped horizontally) and average the 10 softmax outputs, as in the last
            cell of the training notebook. About 10x slower than a single view.
        image_size: input size the model was trained at. Defaults to the checkpoint's
            ``image_size``, or 288 for a bare state_dict
        """
        self.device = torch.device(device)
        self.ten_crop = ten_crop

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            class_names = checkpoint.get("class_names")
            checkpoint_size = checkpoint.get("image_size", DEFAULT_IMAGE_SIZE)
        else:  # a bare state_dict, as saved by torch.save(model.state_dict(), ...)
            state_dict, class_names, checkpoint_size = (
                checkpoint,
                None,
                DEFAULT_IMAGE_SIZE,
            )
        self.image_size = image_size = image_size or checkpoint_size
        # The model was trained with torchvision ImageFolder, so output index i is the
        # i-th class folder name in alphabetical order, NOT class_id from the CSV.
        by_key = {c.key: c for c in classes}
        class_names = class_names or sorted(by_key)
        unknown = [n for n in class_names if n not in by_key]
        if unknown:
            raise ValueError(f"Model classes {unknown} are not in class_labels.csv")
        self.output_classes = [by_key[n] for n in class_names]
        print(
            "Model Configuration\n"
            f"  Model path:   {model_path}\n"
            f"  Device:       {self.device}\n"
            f"  Image size:   {image_size}\n"
            f"  Ten-crop TTA: {ten_crop}\n"
            f"  Classes ({len(self.output_classes)}):\n"
            + "\n".join(
                f"    {i:>2}: {c.name}" for i, c in enumerate(self.output_classes)
            )
        )

        self.model = build_model(len(self.output_classes))
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()

        to_tensor = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
        )
        if ten_crop:
            # Matches ten_crop_transform in the notebook: resize the short side, then
            # take 10 square crops. Produces a [10, 3, H, W] batch per image.
            ten_crops = transforms.Compose(
                [
                    transforms.Resize(round(image_size * TEN_CROP_RESIZE_RATIO)),
                    transforms.TenCrop(image_size),
                ]
            )
            self.transform = lambda img: torch.stack(
                [to_tensor(crop) for crop in ten_crops(img)]
            )
        else:
            # Matches eval_transforms in the notebook: squash to a square, no crop.
            # Produces a [1, 3, H, W] batch per image.
            resize = transforms.Resize((image_size, image_size))
            self.transform = lambda img: to_tensor(resize(img)).unsqueeze(0)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> list[tuple[SpiderClass, float]]:
        """Return (class, probability) pairs sorted from most to least likely.

        With ten_crop, each probability is the mean over the 10 views.
        """
        # Phone photos often store rotation in EXIF instead of in the pixels.
        image = ImageOps.exif_transpose(image)
        batch = self.transform(image.convert("RGB")).to(self.device)
        probs = torch.softmax(self.model(batch), dim=1).mean(dim=0).tolist()
        return sorted(zip(self.output_classes, probs), key=lambda p: p[1], reverse=True)
