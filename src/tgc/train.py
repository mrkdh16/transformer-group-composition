"""Training loop for the group composition task."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn.functional as F

from .data import CompositionData
from .model import Config, OneLayerTransformer


@dataclass
class TrainConfig:
    steps: int = 20_000
    lr: float = 1e-3
    weight_decay: float = 1.0
    betas: tuple[float, float] = (0.9, 0.98)
    batch_size: int | None = None      # None = full batch
    loss: str = "ce"                   # "ce" or "mse" (regression onto one-hot target)
    lr_schedule: str = "constant"      # "constant" or "cosine"
    warmup_steps: int = 0
    min_lr_frac: float = 0.01          # cosine floor, as a fraction of lr
    eval_every: int = 200
    seed: int = 0
    stop_at_test_acc: float | None = None   # early stop once held-out acc reaches this
    stop_patience_evals: int = 3            # ...for this many consecutive evals
    optimizer: str = "adamw"                # "adamw" or "sgd" (plain gradient descent, no momentum)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class History:
    step: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    test_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    test_acc: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _lr_at(step: int, cfg: TrainConfig) -> float:
    if cfg.warmup_steps and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if cfg.lr_schedule == "constant":
        return cfg.lr
    if cfg.lr_schedule == "cosine":
        t = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        t = min(max(t, 0.0), 1.0)
        return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + np.cos(np.pi * t)))
    raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")


def _loss_fn(logits: torch.Tensor, y: torch.Tensor, kind: str, n: int) -> torch.Tensor:
    if kind == "ce":
        return F.cross_entropy(logits, y)
    if kind == "mse":
        return F.mse_loss(logits, F.one_hot(y, n).float())
    raise ValueError(f"unknown loss {kind!r}")


@torch.no_grad()
def evaluate(model, idx, y, n, loss_kind, chunk: int = 65_536) -> tuple[float, float]:
    if len(y) == 0:                      # train_frac=1.0: population run, no held-out set
        return float("nan"), float("nan")
    model.eval()
    tot_loss, tot_correct = 0.0, 0
    for i in range(0, len(y), chunk):
        bi, by = idx[i : i + chunk], y[i : i + chunk]
        logits = model.forward_from_idx(bi, n)
        tot_loss += _loss_fn(logits, by, loss_kind, n).item() * len(by)
        tot_correct += (logits.argmax(-1) == by).sum().item()
    model.train()
    return tot_loss / len(y), tot_correct / len(y)


def train(
    data: CompositionData,
    model_cfg: Config,
    train_cfg: TrainConfig,
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> tuple[OneLayerTransformer, History, dict]:
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    n = data.n
    model = OneLayerTransformer(model_cfg).to(device)
    if train_cfg.optimizer == "adamw":
        opt = torch.optim.AdamW(
            model.parameters(), lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay, betas=train_cfg.betas,
        )
    elif train_cfg.optimizer == "sgd":
        opt = torch.optim.SGD(
            model.parameters(), lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay, momentum=0.0,
        )
    else:
        raise ValueError(f"unknown optimizer {train_cfg.optimizer!r}")

    tr_idx, tr_y = data.train_idx.to(device), data.train_y.to(device)
    te_idx, te_y = data.test_idx.to(device), data.test_y.to(device)

    hist = History()
    gen = torch.Generator(device="cpu").manual_seed(train_cfg.seed)
    t0 = time.time()
    hits = 0
    stopped_at = train_cfg.steps

    for step in range(train_cfg.steps + 1):
        if train_cfg.lr_schedule != "constant" or train_cfg.warmup_steps:
            lr_now = _lr_at(step, train_cfg)
            for g in opt.param_groups:
                g["lr"] = lr_now

        if train_cfg.batch_size is None or train_cfg.batch_size >= len(tr_y):
            bi, by = tr_idx, tr_y
        else:
            sel = torch.randint(0, len(tr_y), (train_cfg.batch_size,), generator=gen).to(device)
            bi, by = tr_idx[sel], tr_y[sel]

        logits = model.forward_from_idx(bi, n)
        loss = _loss_fn(logits, by, train_cfg.loss, n)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % train_cfg.eval_every == 0 or step == train_cfg.steps:
            trl, tra = evaluate(model, tr_idx, tr_y, n, train_cfg.loss)
            tel, tea = evaluate(model, te_idx, te_y, n, train_cfg.loss)
            hist.step.append(step)
            hist.train_loss.append(trl); hist.test_loss.append(tel)
            hist.train_acc.append(tra);  hist.test_acc.append(tea)
            if verbose and (step % (train_cfg.eval_every * 10) == 0 or step == train_cfg.steps):
                print(f"  step {step:6d}  train {trl:.4f}/{tra:6.2%}   test {tel:.4f}/{tea:6.2%}"
                      f"   ({time.time()-t0:5.1f}s)", flush=True)
            if train_cfg.stop_at_test_acc is not None:
                hits = hits + 1 if tea >= train_cfg.stop_at_test_acc else 0
                if hits >= train_cfg.stop_patience_evals:
                    stopped_at = step
                    if verbose:
                        print(f"  early stop at step {step} (test acc {tea:.2%})", flush=True)
                    break

    final = {
        "final_train_loss": hist.train_loss[-1],
        "final_test_loss": hist.test_loss[-1],
        "final_train_acc": hist.train_acc[-1],
        "final_test_acc": hist.test_acc[-1],
        "best_test_acc": float(np.nanmax(hist.test_acc)) if len(te_y) else float("nan"),
        "steps_run": stopped_at,
        "wall_time_s": time.time() - t0,
        "n_params": model.n_params(),
    }
    return model, hist, final
