import argparse
import logging
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mdn_utils import mdn_nll
from mreye_dataload import DATA_ROOT, make_loader
from mreye_inference import GazePredictor
from mreye_models import TorchModelConfig


HERE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output_root", type=Path, default=HERE / "output")
    parser.add_argument("--exp", default="01")
    parser.add_argument("--target_axis", choices=["x", "y"], default="y")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--epochnum", type=int, default=25)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--batchsize", type=int, default=32)
    parser.add_argument("--eval_batchsize", type=int, default=32)
    parser.add_argument("--steps_per_epoch", type=int, default=500, help="Use 0 for a full shuffled pass")
    parser.add_argument("--gating_lr", type=float, default=2e-5)
    parser.add_argument("--min_lr", type=float, default=1e-6)

    parser.add_argument("--cls_num", type=int, default=10)
    parser.add_argument("--input_shape", type=int, nargs=3, default=(47, 29, 18))
    parser.add_argument("--kernel", type=int, default=3)
    parser.add_argument("--filters", type=int, default=32)
    parser.add_argument("--multiplier", type=int, default=2)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--num_dense", type=int, default=2)
    parser.add_argument("--num_fc", type=int, default=1024)
    parser.add_argument("--dropout_rate", type=float, default=0.0)
    parser.add_argument("--use_dropout", action="store_true")

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True


class GazeModel(GazePredictor):
    def __init__(self, args, device, labels):
        config = TorchModelConfig(
            input_shape=tuple(args.input_shape),
            kernel=args.kernel,
            filters=args.filters,
            multiplier=args.multiplier,
            depth=args.depth,
            groups=args.groups,
            num_dense=args.num_dense,
            num_fc=args.num_fc,
            dropout_rate=args.dropout_rate,
            use_dropout=args.use_dropout,
        )
        meta = {
            "source_dataset": "search",
            "target_axis": args.target_axis,
            "label_policy": "zscore",
            "cls_num": args.cls_num,
        }
        super().__init__(config, meta, device)
        self.scaler.fit(labels)

    def save(self, path):
        torch.save({
            "model_reg_state_dict": self.reg.state_dict(),
            "model_gating_state_dict": self.gating.state_dict(),
            "label_scaler": self.scaler.state_dict(),
            "model_config": asdict(self.config),
            "dataset_meta": self.meta,
        }, path)

    def train_epoch(self, loader, optimizers, epoch, args):
        self.reg.train()
        self.gating.train()
        total_loss = 0.0
        samples = 0
        total_steps = args.epochnum * len(loader)
        for batch, (images, labels) in enumerate(loader):
            step = (epoch - 1) * len(loader) + batch
            progress = step / max(total_steps - 1, 1)
            lr = args.min_lr + 0.5 * (args.gating_lr - args.min_lr) * (1 + math.cos(math.pi * progress))
            for optimizer in optimizers:
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)

            images = images.to(self.device, non_blocking=True)
            targets = self.scaler.transform(labels.to(self.device, non_blocking=True))
            means, raw_scales = self.reg(images)
            logits = self.gating(images)
            loss = mdn_nll(logits, means, raw_scales, targets)
            loss.backward()
            for net in (self.reg, self.gating):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
            for optimizer in optimizers:
                optimizer.step()

            total_loss += loss.item() * len(labels)
            samples += len(labels)
        return total_loss / samples, lr


def prepare_run(args):
    exp = args.exp.replace("/", "_")
    run_dir = args.output_root.expanduser() / f"search_{args.target_axis}_{exp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    outputs = ["best_ckpt.pth", "last_ckpt.pth", "training_history.csv", "mreye_eval_summary.csv", "log.txt"]
    for name in outputs:
        (run_dir / name).unlink(missing_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "log.txt", mode="w")],
        force=True,
    )
    return run_dir


def train(args, device, val_loader):
    loader = make_loader(args, device, "train")
    model = GazeModel(args, device, loader.dataset.labels)
    optimizers = [
        torch.optim.AdamW(net.parameters(), lr=args.gating_lr, weight_decay=1e-7)
        for net in (model.reg, model.gating)
    ]
    run_dir = prepare_run(args)
    logging.info("Run %s   device %s   seed %d", run_dir, device, args.seed)
    logging.info("Training samples %d   validation samples %d", len(loader.dataset), len(val_loader.dataset))

    history = []
    best_mse = math.inf
    best_epoch = None
    for epoch in range(1, args.epochnum + 1):
        nll, lr = model.train_epoch(loader, optimizers, epoch, args)
        logging.info("Epoch %d/%d   NLL %.6f   LR %.4g", epoch, args.epochnum, nll, lr)
        row = {
            "epoch": epoch,
            "train_nll": nll,
            "lr": lr,
            "val_mse": "",
            "val_mae": "",
        }

        if epoch % args.val_interval == 0:
            metrics, _ = model.predict(val_loader)
            row["val_mse"] = metrics["mse"]
            row["val_mae"] = metrics["mae"]
            if metrics["mse"] < best_mse:
                best_mse = metrics["mse"]
                best_epoch = epoch
                model.save(run_dir / "best_ckpt.pth")

            logging.info("Validation MSE %.6f   MAE %.6f   best epoch %d",
                         metrics["mse"], metrics["mae"], best_epoch)

        row["best_epoch"] = best_epoch or ""
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)

    loader.dataset.close()
    if best_epoch is None:
        raise RuntimeError("No validation ran. Check --val_interval and --epochnum.")
    model.save(run_dir / "last_ckpt.pth")
    return model, run_dir


def evaluate(args, model, val_loader, run_dir):
    model.load(run_dir / "best_ckpt.pth")
    val_metrics, _ = model.predict(val_loader)

    test_loader = make_loader(args, model.device, "test")
    test_metrics, _ = model.predict(test_loader)
    test_loader.dataset.close()
    logging.info("training_best   search test   MSE %.6f   MAE %.6f", test_metrics["mse"], test_metrics["mae"])

    summary = [
        {"eval_dataset": "search", "split": "id_val", **val_metrics},
        {"eval_dataset": "search", "split": "test", **test_metrics},
    ]
    pd.DataFrame(summary).to_csv(run_dir / "mreye_eval_summary.csv", index=False)


def main():
    args = parse_args()
    set_seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    val_loader = make_loader(args, device, "val")
    model, run_dir = train(args, device, val_loader)
    evaluate(args, model, val_loader, run_dir)
    val_loader.dataset.close()


if __name__ == "__main__":
    main()
