"""Shared MREye checkpoint loading and prediction for training and evaluation."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from mdn_utils import LabelScaler, decode_mdn, validate_prediction
from mreye_dataload import DATA_ROOT, TEST_DATASETS, make_loader
from mreye_models import (
    MREyeClassifyModel,
    MREyeRegressModelMoeSep,
    TorchModelConfig,
)


def _read_checkpoint(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Set CHECKPOINT_PATH to an existing MREye .pth file. Missing {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "dataset_meta", "model_config", "label_scaler",
        "model_reg_state_dict", "model_gating_state_dict",
    }
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Missing checkpoint fields {sorted(missing)}")
    meta = checkpoint["dataset_meta"]
    if (meta.get("source_dataset") != "search" or meta.get("target_axis") not in ("x", "y")
            or meta.get("label_policy") != "zscore" or not isinstance(meta.get("cls_num"), int)
            or meta["cls_num"] < 1):
        raise ValueError("Expected a search checkpoint with x/y axis, zscore labels and positive cls_num.")
    return checkpoint


class GazePredictor:
    """The regression and gating networks with their shared training label scaler."""

    def __init__(self, config, meta, device):
        self.device = torch.device(device)
        self.config = config
        self.meta = meta
        self.scaler = LabelScaler()
        self.reg = MREyeRegressModelMoeSep(meta["cls_num"], config).to(self.device)
        self.gating = MREyeClassifyModel(meta["cls_num"], config).to(self.device)

    def _restore(self, checkpoint):
        if checkpoint["dataset_meta"] != self.meta:
            raise ValueError("Checkpoint metadata do not match the current model.")
        self.scaler.load_state_dict(checkpoint["label_scaler"])
        self.reg.load_state_dict(checkpoint["model_reg_state_dict"])
        self.gating.load_state_dict(checkpoint["model_gating_state_dict"])
        self.reg.eval()
        self.gating.eval()

    def load(self, path):
        self._restore(_read_checkpoint(path))

    @torch.no_grad()
    def predict(self, loader, components=False):
        self.reg.eval()
        self.gating.eval()
        outputs = defaultdict(list)
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            means, raw_scales = self.reg(images)
            batch = decode_mdn(self.gating(images), means, raw_scales, self.scaler, components=components)
            outputs["labels"].append(labels.cpu())
            for key, values in batch.items():
                outputs[key].append(values.cpu())

        if not outputs:
            raise ValueError("Cannot evaluate an empty split.")
        prediction = {key: torch.cat(batches).numpy() for key, batches in outputs.items()}
        if components:
            validate_prediction(prediction)
        errors = prediction["pred_hard"].astype(float) - prediction["labels"].astype(float)
        if not np.isfinite(errors).all():
            raise ValueError("Non-finite gaze predictions or labels")
        metrics = {
            "mse": float(np.mean(errors ** 2)),
            "mae": float(np.mean(abs(errors))),
            "samples": len(errors),
        }
        return metrics, prediction


def load_checkpoint(path, *, device="auto"):
    """Construct both networks from an open-format checkpoint without training data."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = _read_checkpoint(path)
    config = TorchModelConfig(**checkpoint["model_config"])
    model = GazePredictor(config, checkpoint["dataset_meta"], device)
    model._restore(checkpoint)
    return model


def predict_split(model, dataset, split, *, data_root=DATA_ROOT, batch_size=32, num_workers=0):
    """Read one evaluation split on demand and return the five MDN prediction arrays."""
    if not ((dataset == "search" and split == "val") or (dataset in TEST_DATASETS and split == "test")):
        raise ValueError(f"Unexpected evaluation split {dataset}/{split}")
    args = SimpleNamespace(
        data_root=data_root,
        target_axis=model.meta["target_axis"],
        eval_batchsize=batch_size,
        num_workers=num_workers,
        seed=42,
    )
    loader = make_loader(args, model.device, split, dataset)
    try:
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled, benchmark=False, deterministic=True,
        ):
            _, prediction = model.predict(loader, components=True)
        return prediction
    finally:
        loader.dataset.close()
