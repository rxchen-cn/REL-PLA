from __future__ import annotations

from dataclasses import asdict
import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import RelPLAConfig, get_split_paths
from .metrics import compute_regression_metrics
from .utils import count_trainable_params, ensure_parent, get_world_size, is_distributed, is_main_process


class RelPLATrainer:
    def __init__(self, model: torch.nn.Module, config: RelPLAConfig, device: torch.device):
        self.model = model
        self.config = config
        self.device = device
        self.main_process = is_main_process()

        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.train.learning_rate,
            weight_decay=config.train.weight_decay,
        )
        self.lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
        self.best_val_rmse = float("inf")
        self.best_metrics: Optional[Dict[str, float]] = None
        self.best_rmse_metrics: Optional[Dict[str, float]] = None

        self._wandb = None
        if config.train.report_to_wandb and self.main_process:
            try:
                import wandb

                self._wandb = wandb
                self._wandb.init(
                    project=config.train.wandb_project,
                    name=config.train.run_name,
                    config={
                        "data": asdict(config.data),
                        "retrieval": asdict(config.retrieval),
                        "prompt": asdict(config.prompt),
                        "model": asdict(config.model),
                        "train": asdict(config.train),
                    },
                )
                self._wandb.define_metric("epoch")
                self._wandb.define_metric("train/loss", step_metric="epoch")
                for split in get_split_paths(config.data, include_train=False):
                    self._wandb.define_metric(f"{split}/*", step_metric="epoch")
                self._wandb.define_metric("best/*", step_metric="epoch")
            except Exception:
                self._wandb = None
                print(
                    "[wandb] init failed, fallback to terminal-only logging. "
                    "Please check wandb login/network/environment."
                )

    def _unwrap_model(self) -> torch.nn.Module:
        return self.model.module if hasattr(self.model, "module") else self.model

    def _move_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in batch.items()}

    @staticmethod
    def _format_split_metrics(split: str, metrics: Dict[str, float]) -> str:
        return (
            f"{split}_rmse={metrics[f'{split}_rmse']:.4f} "
            f"{split}_mae={metrics[f'{split}_mae']:.4f} "
            f"{split}_sd={metrics[f'{split}_sd']:.4f} "
            f"{split}_pearson={metrics[f'{split}_pearson']:.4f} "
            f"{split}_spearman={metrics[f'{split}_spearman']:.4f}"
        )

    @staticmethod
    def _flatten_eval_metrics(metrics_by_split: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        flat: Dict[str, float] = {}
        for metrics in metrics_by_split.values():
            flat.update(metrics)
        return flat

    @staticmethod
    def _build_eval_log_payload(metrics_by_split: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        payload: Dict[str, float] = {}
        for split, metrics in metrics_by_split.items():
            for key, value in metrics.items():
                metric_name = key.removeprefix(f"{split}_")
                payload[f"{split}/{metric_name}"] = float(value)
        return payload

    def _build_lr_scheduler(self, num_training_steps: int) -> None:
        scheduler_type = str(self.config.train.lr_scheduler_type).lower()
        warmup_ratio = float(self.config.train.warmup_ratio)
        warmup_ratio = min(max(warmup_ratio, 0.0), 1.0)
        min_lr_ratio = float(self.config.train.min_lr_ratio)
        min_lr_ratio = min(max(min_lr_ratio, 0.0), 1.0)

        warmup_steps = int(num_training_steps * warmup_ratio)

        if scheduler_type == "cosine":
            def lr_lambda(current_step: int) -> float:
                if warmup_steps > 0 and current_step < warmup_steps:
                    return float(current_step + 1) / float(max(1, warmup_steps))

                progress = (current_step - warmup_steps) / float(max(1, num_training_steps - warmup_steps))
                progress = min(max(progress, 0.0), 1.0)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)
            if self.main_process:
                print(
                    f"[lr_scheduler] type=cosine warmup_ratio={warmup_ratio:.4f} "
                    f"warmup_steps={warmup_steps}/{num_training_steps} min_lr_ratio={min_lr_ratio:.4f}"
                )
            return

        # Fallback to constant LR if unknown scheduler type is provided.
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda _: 1.0)
        if self.main_process:
            print(f"[lr_scheduler] unknown type `{scheduler_type}`, fallback to constant.")

    def train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.train()
        losses = []
        num_steps = len(loader)
        accum_steps = max(1, int(self.config.train.gradient_accumulation_steps))
        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            batch = self._move_batch(batch)
            out = self.model(
                query_h_p=batch["query_h_p"],
                query_h_l=batch["query_h_l"],
                query_m_p=batch["query_m_p"],
                query_m_l=batch["query_m_l"],
                neighbor_h_p=batch["neighbor_h_p"],
                neighbor_h_l=batch["neighbor_h_l"],
                neighbor_m_p=batch["neighbor_m_p"],
                neighbor_m_l=batch["neighbor_m_l"],
                neighbor_y=batch["neighbor_y"],
                neighbor_s=batch["neighbor_s"],
                labels=batch["query_y"],
            )
            loss = out["loss"]
            step_loss = float(loss.item())
            losses.append(step_loss)
            (loss / accum_steps).backward()

            should_step = (step % accum_steps == 0) or (step == num_steps)
            if should_step:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.grad_clip_norm)
                self.optimizer.step()
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

            if self.main_process and step % self.config.train.log_every == 0:
                window_loss = float(np.mean(losses[-self.config.train.log_every:]))
                lr = float(self.optimizer.param_groups[0]["lr"])
                print(
                    f"[train] epoch={epoch} step={step}/{num_steps} "
                    f"loss={window_loss:.6f} lr={lr:.6e}"
                )

        return float(np.mean(losses)) if losses else float("nan")

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, split: str, show_progress: bool = False) -> Dict[str, float]:
        self.model.eval()
        y_true = []
        y_pred = []
        query_idx = []
        batch_iter = loader
        if show_progress and self.main_process:
            batch_iter = tqdm(loader, total=len(loader), desc=f"Evaluating {split}", unit="batch")
        for batch in batch_iter:
            batch = self._move_batch(batch)
            out = self.model(
                query_h_p=batch["query_h_p"],
                query_h_l=batch["query_h_l"],
                query_m_p=batch["query_m_p"],
                query_m_l=batch["query_m_l"],
                neighbor_h_p=batch["neighbor_h_p"],
                neighbor_h_l=batch["neighbor_h_l"],
                neighbor_m_p=batch["neighbor_m_p"],
                neighbor_m_l=batch["neighbor_m_l"],
                neighbor_y=batch["neighbor_y"],
                neighbor_s=batch["neighbor_s"],
                labels=None,
            )
            pred = out["pred"].detach().cpu().numpy()
            y = batch["query_y"].detach().cpu().numpy()
            y_pred.append(pred)
            y_true.append(y)
            if "query_idx" in batch:
                query_idx.append(batch["query_idx"].detach().cpu().numpy())

        y_true_arr = np.concatenate(y_true) if y_true else np.empty(0, dtype=np.float32)
        y_pred_arr = np.concatenate(y_pred) if y_pred else np.empty(0, dtype=np.float32)
        if is_distributed():
            gathered_true = [None for _ in range(get_world_size())]
            gathered_pred = [None for _ in range(get_world_size())]
            dist.all_gather_object(gathered_true, y_true_arr)
            dist.all_gather_object(gathered_pred, y_pred_arr)
            y_true_arr = np.concatenate([x for x in gathered_true if x is not None and len(x) > 0])
            y_pred_arr = np.concatenate([x for x in gathered_pred if x is not None and len(x) > 0])

        metrics = compute_regression_metrics(y_true_arr, y_pred_arr)
        metrics = {f"{split}_{k}": v for k, v in metrics.items()}
        return metrics

    def _save_checkpoint(self, path: str, epoch: int, metrics_by_split: Dict[str, Dict[str, float]]) -> None:
        ensure_parent(path)
        torch.save(
            {
                "epoch": epoch,
                "model_state": self._unwrap_model().state_dict(),
                "metrics_by_split": metrics_by_split,
                "config": {
                    "model": asdict(self.config.model),
                    "prompt": asdict(self.config.prompt),
                },
            },
            path,
        )

    def fit(self, train_loader: DataLoader, eval_loaders: Dict[str, DataLoader]) -> Dict[str, float]:
        if "val" not in eval_loaders:
            raise ValueError("eval_loaders must contain a `val` split.")
        if "test" not in eval_loaders:
            raise ValueError("eval_loaders must contain a `test` split.")

        trainable, total, ratio = count_trainable_params(self._unwrap_model())
        if self.main_process:
            print(f"Trainable params: {trainable:,} / {total:,} ({ratio:.4%})")
        accum_steps = max(1, int(self.config.train.gradient_accumulation_steps))
        steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
        num_training_steps = max(1, self.config.train.epochs * steps_per_epoch)
        if self.main_process:
            print(
                f"[grad_accum] gradient_accumulation_steps={accum_steps}, "
                f"optimizer_steps_per_epoch={steps_per_epoch}"
            )
        self._build_lr_scheduler(num_training_steps=num_training_steps)

        for epoch in range(1, self.config.train.epochs + 1):
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            train_loss = self.train_epoch(train_loader, epoch)
            eval_metrics = {
                split: self.evaluate(loader, split=split)
                for split, loader in eval_loaders.items()
            }
            val_metrics = eval_metrics["val"]
            lr = float(self.optimizer.param_groups[0]["lr"])

            log_payload: Dict[str, float] = {
                "epoch": float(epoch),
                "train/loss": train_loss,
                "train/lr": lr,
            }
            log_payload.update(self._build_eval_log_payload(eval_metrics))

            if self.main_process:
                eval_summary = " ".join(
                    self._format_split_metrics(split, metrics)
                    for split, metrics in eval_metrics.items()
                )
                print(
                    f"[epoch={epoch}] train_loss={train_loss:.6f} {eval_summary}"
                )

            if self._wandb is not None:
                self._wandb.log(log_payload)

            if val_metrics["val_rmse"] < self.best_val_rmse:
                self.best_val_rmse = float(val_metrics["val_rmse"])
                merged = {
                    **self._flatten_eval_metrics(eval_metrics),
                    "epoch": float(epoch),
                    "train_loss": train_loss,
                }
                self.best_metrics = merged
                if self.main_process:
                    self._save_checkpoint(self.config.artifact.best_ckpt_path, epoch, eval_metrics)
                    print(f"[checkpoint] saved best model to {self.config.artifact.best_ckpt_path}")

            self.best_rmse_metrics = self.best_metrics

        if self.best_metrics is None:
            raise RuntimeError("Training finished without any checkpoint.")
        if is_distributed():
            best_payload = [self.best_metrics if self.main_process else None]
            dist.broadcast_object_list(best_payload, src=0)
            self.best_metrics = best_payload[0]
            rmse_payload = [self.best_rmse_metrics if self.main_process else None]
            dist.broadcast_object_list(rmse_payload, src=0)
            self.best_rmse_metrics = rmse_payload[0]
        if self.main_process and self.best_rmse_metrics is not None:
            best_summaries = []
            for split in eval_loaders:
                best_summaries.append(
                    self._format_split_metrics(split, self.best_rmse_metrics)
                )
            print(
                f"[best_val_rmse] epoch={int(self.best_rmse_metrics['epoch'])} "
                + " ".join(best_summaries)
            )
            print("[best]", self.best_metrics)
        if self._wandb is not None and self.best_metrics is not None:
            best_log_payload = {
                "epoch": float(self.best_metrics["epoch"]),
                "best/train_loss": float(self.best_metrics["train_loss"]),
            }
            for key, value in self.best_metrics.items():
                if key in {"epoch", "train_loss"}:
                    continue
                best_log_payload[f"best/{key}"] = float(value)
            self._wandb.log(best_log_payload)
            self._wandb.summary.update({f"best/{k}": v for k, v in self.best_metrics.items()})
            self._wandb.finish()
        return self.best_metrics
