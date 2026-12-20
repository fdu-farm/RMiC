import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data" / HERE.name
DATASETS = ("search", "pursuit1", "pursuit2", "pursuit3")
IMAGE_SHAPE = (47, 29, 18)


def convert_npz_to_h5(source, destination, expected):
    with np.load(source) as data:
        n = sum(key.startswith("label_") for key in data.files)
        labels = np.stack([data[f"label_{i}"] for i in range(n)])

        # A single missing coordinate invalidates the whole timepoint.
        median_xy = np.median(labels, axis=1)
        valid = np.flatnonzero(~np.isnan(median_xy).any(axis=1))
        if len(valid) != expected:
            raise ValueError(f"{source.name}: found {len(valid)} valid timepoints, expected {expected}")

        tmp = destination.with_suffix(".h5.tmp")
        try:
            with h5py.File(tmp, "w") as f:
                f.create_dataset("labels", data=labels[valid], dtype="f4")
                images = f.create_dataset("images", (expected, *IMAGE_SHAPE), dtype="f4")
                for row, i in enumerate(valid):
                    images[row] = data[f"data_{i}"]
            tmp.replace(destination)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Convert DeepMReye NPZ files to HDF5.")
    parser.add_argument("--input_dir", type=Path, required=True, help="Directory of extracted NPZ files")
    parser.add_argument("--datasets", nargs="+", choices=("all", *DATASETS), default=["all"])
    parser.add_argument("--overwrite", action="store_true", help="Rebuild existing HDF5 files")
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser()
    if "all" in args.datasets and len(args.datasets) > 1:
        parser.error("Use all alone or list individual datasets")
    datasets = DATASETS if args.datasets == ["all"] else args.datasets
    total_files = total_samples = 0

    for dataset in datasets:
        with (HERE / "splits" / f"{dataset}_seed42_split.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))

        folder = DATA_DIR / dataset
        folder.mkdir(parents=True, exist_ok=True)
        samples = 0
        for row in rows:
            dst = folder / row["file"]
            expected = int(row["n_samples"])
            samples += expected

            if dst.exists() and not args.overwrite:
                with h5py.File(dst, "r") as f:
                    images, labels = f["images"], f["labels"]
                    if images.shape != (expected, *IMAGE_SHAPE) or labels.shape != (expected, 10, 2):
                        raise ValueError(f"Unexpected shape in {dst}. Use --overwrite to rebuild it.")
                continue

            src = input_dir / dst.with_suffix(".npz").name
            if not src.is_file():
                matches = list(input_dir.rglob(src.name))
                if len(matches) != 1:
                    raise ValueError(f"Found {len(matches)} copies of {src.name} in {input_dir}")
                src = matches[0]
            convert_npz_to_h5(src, dst, expected)

        print(f"{dataset}: {len(rows)} files, {samples:,} valid timepoints", flush=True)
        total_files += len(rows)
        total_samples += samples

    print(f"Total: {total_files} files, {total_samples:,} valid timepoints")


if __name__ == "__main__":
    main()
