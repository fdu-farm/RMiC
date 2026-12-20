import csv
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler


HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE / "data" / "mreye"
SPLIT_DIR = HERE / "preprocessing" / "mreye" / "splits"
TEST_DATASETS = ("pursuit1", "pursuit2", "pursuit3")
DATASET_LABELS = {
    "search": "Julian2018",
    "pursuit1": "Nau2018-Motion",
    "pursuit2": "Polti2022-TTC",
    "pursuit3": "Nau2018-Grid",
}


class MREyeDataset(Dataset):
    def __init__(self, data_root, dataset_name, split, target_axis):
        folder = Path(data_root).expanduser() / dataset_name
        manifest = SPLIT_DIR / f"{dataset_name}_seed42_split.csv"
        with manifest.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len({row["file"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate files in {manifest}")

        axis = {"x": 0, "y": 1}[target_axis]
        self.samples = []
        labels = []
        for row in rows:
            if row["split"] != split:
                continue
            path = folder / row["file"]
            n = int(row["n_samples"])
            with h5py.File(path, "r") as f:
                if len(f["images"]) != n or len(f["labels"]) != n:
                    raise ValueError(f"{path.name} should contain {n} timepoints")
                labels.append(np.median(f["labels"][:, :, axis], axis=1))
            self.samples.extend((path, i) for i in range(n))

        if not labels:
            raise ValueError(f"No files in the {dataset_name}/{split} split")
        self.labels = np.concatenate(labels).astype(np.float32, copy=False)
        self._files = {}
        self._pid = os.getpid()

    def __len__(self):
        return len(self.labels)

    def __getstate__(self):
        # Each worker opens its own HDF5 files.
        return {**self.__dict__, "_files": {}}

    def __getitem__(self, index):
        path, timepoint = self.samples[index]
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        if path not in self._files:
            self._files[path] = h5py.File(path, "r")
        image = self._files[path]["images"][timepoint]

        image = torch.from_numpy(image).float().unsqueeze(0)
        label = torch.tensor(self.labels[index], dtype=torch.float32)
        return image, label

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()


def make_loader(args, device, split, name="search"):
    dataset = MREyeDataset(args.data_root, name, split, args.target_axis)
    training = split == "train"
    sampler = None
    if training:
        fixed_steps = args.steps_per_epoch > 0
        sampler = RandomSampler(
            dataset,
            replacement=fixed_steps,
            num_samples=args.batchsize * args.steps_per_epoch if fixed_steps else None,
            generator=torch.Generator().manual_seed(args.seed),
        )
    return DataLoader(
        dataset,
        batch_size=args.batchsize if training else args.eval_batchsize,
        sampler=sampler,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0 and split != "test",
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed + (1 if training else 2)),
    )
