"""
AdaptiveOnlineLearner — the orchestrator.

Wires every component into the full pipeline:

  live traffic → graph_builder → sliding_window → drift_detector
       │                                              │ (if drift)
       ▼                                              ▼
   GNN predict                          retrain (window + replay)
       │                                              │
       ▼                                              ▼
  output result                         update model & buffer
"""

import random
import logging
from typing import Dict, List, Optional
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data

from config import CONFIG
from graph_builder import build_graph
from model import GNNDDoSDetector
from sliding_window import SlidingWindow
from drift_detector import DriftDetector
from replay_buffer import ReplayBuffer
from ewc import EWC

logger = logging.getLogger("AdaptiveGNN.Learner")


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)

    Focuses on hard examples by down-weighting easy ones.
    For binary/multiclass: alpha is a tensor of class weights.
    """

    def __init__(
        self,
        alpha: torch.Tensor = None,
        gamma: float = 2.0,
        weight: torch.Tensor = None,
    ):
        super().__init__()
        self.alpha = alpha  # Class weights tensor [w0, w1]
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_weight = (1 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss

        return focal_loss.mean()


class AdaptiveOnlineLearner:
    def __init__(self, cfg: Optional[Dict] = None):
        c = cfg or CONFIG
        self.device = torch.device(c["device"])

        # ── components ──
        self.model = GNNDDoSDetector().to(self.device)
        self.window = SlidingWindow()
        self.drift = DriftDetector()
        self.buffer = ReplayBuffer()
        self.ewc = EWC(self.model)

        # ── training objects ──
        self.retrain_epochs = c["retrain_epochs"]
        self.replay_size = c["replay_size"]
        self.retrain_cooldown = c["retrain_cooldown"]
        self.batch_size = c["batch_size"]
        self.grad_clip = c["grad_clip"]
        self.log_every = c["log_every"]
        self.uncertain_buffer_max = c["uncertain_buffer_max"]
        self.uncertain_replay_per_retrain = c["uncertain_replay_per_retrain"]

        cw = torch.tensor(c["class_weights"], dtype=torch.float32, device=self.device)

        # Use Focal Loss if configured, otherwise standard weighted CE
        if c.get("use_focal_loss", False):
            self.ce_loss = FocalLoss(
                alpha=cw,  # Class weights [w_normal, w_attack]
                gamma=c.get("focal_gamma", 2.0),
                weight=None,  # Don't double-weight
            )
            logger.info(
                "Using Focal Loss with gamma=%.1f, weights=%s",
                c.get("focal_gamma", 2.0),
                c["class_weights"],
            )
        else:
            self.ce_loss = nn.CrossEntropyLoss(weight=cw)

        self.use_focal = c.get("use_focal_loss", False)

        self.optim = torch.optim.Adam(
            self.model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"]
        )
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optim, factor=c["sched_factor"], patience=c["sched_patience"]
        )

        # ── bookkeeping ──
        self._step = 0
        self.last_retrain_step = 0
        self._ready = False
        self.acc_window: deque = deque(maxlen=200)
        self.uncertain_buffer: deque = deque(maxlen=self.uncertain_buffer_max)
        self.log: Dict[str, list] = dict(drifts=[], retrains=[], preds=[])

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  INITIAL (SEED) TRAINING
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def initial_train(self, graphs: List[Data], epochs: int = CONFIG["seed_epochs"]):
        logger.info("Initial training  (%d graphs, %d epochs)", len(graphs), epochs)
        loader = DataLoader(graphs, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for ep in range(1, epochs + 1):
            total_loss = correct = total = 0
            for batch in loader:
                batch = batch.to(self.device)
                self.optim.zero_grad()
                logits = self.model(
                    batch.x, batch.edge_index, batch.batch, batch.edge_attr
                )
                loss = self.ce_loss(logits, batch.y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optim.step()
                total_loss += loss.item() * batch.num_graphs
                correct += (logits.argmax(1) == batch.y).sum().item()
                total += batch.num_graphs
            if ep % 10 == 0 or ep == epochs:
                logger.info(
                    "  epoch %2d/%d  loss=%.4f  acc=%.4f",
                    ep,
                    epochs,
                    total_loss / total,
                    correct / total,
                )

        # EWC baseline snapshot
        self.ewc.update(self.model, loader, str(self.device))

        # seed replay buffer
        self.buffer.add_many([g.cpu() for g in graphs])

        # seed sliding window reference
        for g in graphs[-self.window.size :]:
            emb = self.model.embed_single(g, str(self.device))
            self.window.add(g, emb)
        self.window.snapshot_reference()

        self._ready = True
        logger.info("Initial training done.  Buffer=%d", len(self.buffer))

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  PROCESS ONE TIME-STEP
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def process(self, flows: List[Dict], label: Optional[int] = None) -> Dict:
        """Feed one time-step of flows through the full pipeline."""

        # 1 — build graph
        graph = build_graph(flows, label=label).to(self.device)

        # 2 — predict (uncertainty-aware band on p_attack)
        pred, conf, p_attack, is_uncertain = self.model.predict_single(
            graph, str(self.device)
        )

        # 3 — embed → sliding window
        emb = self.model.embed_single(graph, str(self.device))
        self.window.add(graph.cpu(), emb)
        self._step += 1

        if self._step % self.log_every == 0:
            ev = float(np.var(emb))
            logger.info(
                "Embedding variance: %.6f (~0 = collapsed; >0.1 ideally)",
                ev,
            )

        result = dict(
            step=self._step,
            pred=pred,
            conf=conf,
            label_str="DDoS" if pred == 1 else "Benign",
            drift=False,
            retrained=False,
        )

        # accuracy tracking (when labels available)
        if label is not None and label >= 0:
            hit = int(pred == label)
            self.acc_window.append(hit)
            result["correct"] = bool(hit)
            result["roll_acc"] = float(np.mean(self.acc_window))

        # 4 — drift check
        if (
            self._ready
            and self.window.ready()
            and self.window.ref_embeddings is not None
        ):
            detected, info = self.drift.test(
                self.window.ref_embeddings,
                self.window.current_emb_matrix(),
            )
            result["drift_info"] = info
            result["drift"] = detected

            if detected:
                logger.warning(
                    "DRIFT step=%d  MMD^2=%.6f  p=%.4f  PH=%.2f",
                    self._step,
                    info["mmd2"],
                    info["p_value"],
                    info["ph_value"],
                )
                self.log["drifts"].append(dict(step=self._step, **info))

                skip_retrain = (
                    self._step - self.last_retrain_step
                ) < self.retrain_cooldown
                if skip_retrain:
                    logger.info(
                        "Skipping retrain (cooldown: %d steps since last retrain)",
                        self.retrain_cooldown,
                    )
                else:
                    if self._retrain():
                        self.last_retrain_step = self._step
                        result["retrained"] = True
                        self.window.snapshot_reference()

        # 7 — update replay buffer
        if label is not None and label >= 0:
            self.buffer.add(graph.cpu())

        self.log["preds"].append(
            dict(
                step=self._step,
                pred=pred,
                conf=conf,
                uncertain=is_uncertain,
                drift=result["drift"],
            )
        )
        return result

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  RETRAINING ROUTINE
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _retrain(self) -> bool:
        # labelled graphs from the current window
        win_graphs = [g for g in self.window.graphs if g.y.item() >= 0]
        n_replay = min(self.replay_size, len(self.buffer))
        n_replay = max(1, n_replay)
        rep_graphs = self.buffer.sample(n_replay)

        train_data = [g.cpu() for g in win_graphs] + rep_graphs
        if self.uncertain_buffer:
            n_u = min(self.uncertain_replay_per_retrain, len(self.uncertain_buffer))
            extra = [self.uncertain_buffer.popleft() for _ in range(n_u)]
            train_data.extend(extra)
            logger.info("   uncertain replay: added %d graphs", n_u)
        random.shuffle(train_data)

        if len(train_data) < 4:
            logger.warning(
                "Too few labelled samples (%d), skipping retrain", len(train_data)
            )
            return False

        logger.info(
            "Retrain  window=%d  replay=%d  total=%d",
            len(win_graphs),
            len(rep_graphs),
            len(train_data),
        )

        loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        final_loss = 0.0
        for _ in range(self.retrain_epochs):
            ep_loss = ep_n = 0
            for batch in loader:
                batch = batch.to(self.device)
                self.optim.zero_grad()
                logits = self.model(
                    batch.x, batch.edge_index, batch.batch, batch.edge_attr
                )
                ce = self.ce_loss(logits, batch.y)
                loss = ce + self.ewc.penalty(self.model)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optim.step()
                ep_loss += ce.item() * batch.num_graphs
                ep_n += batch.num_graphs
            final_loss = ep_loss / max(ep_n, 1)
        self.sched.step(final_loss)

        # refresh EWC baseline
        self.ewc.update(self.model, loader, str(self.device))

        # push window data into buffer
        self.buffer.add_many([g.cpu() for g in win_graphs])

        self.log["retrains"].append(
            dict(step=self._step, size=len(train_data), loss=final_loss)
        )
        logger.info("   Retrain done  loss=%.4f", final_loss)
        return True

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  STATUS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def status(self) -> Dict:
        return dict(
            step=self._step,
            roll_acc=float(np.mean(self.acc_window)) if self.acc_window else None,
            n_drifts=len(self.log["drifts"]),
            n_retrains=len(self.log["retrains"]),
            buf_size=len(self.buffer),
            buf_dist=self.buffer.class_dist,
        )
