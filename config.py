"""
Centralised configuration for the entire pipeline.
Edit values here — every other module reads from this dict.
"""

import torch

CONFIG = {
    # ── device ──
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    # ── GNN model (GATv2 + edge attrs; see graph_builder) ──
    "node_feat_dim": 30,
    "edge_feat_dim": 25,
    "hidden": 64,
    "n_classes": 2,  # Binary: Normal (0) vs Attack (1)
    "dropout": 0.3,
    # ── sliding window ──
    "win_size": 30,
    "win_stride": 5,
    # ── drift detector ──
    "drift_alpha": 0.005,
    "drift_perms": 50,
    "ph_delta": 0.005,
    "ph_lambda": 0.8,
    # ── replay buffer / retrain ──
    "buf_capacity": 300,
    "replay_size": 150,
    "retrain_cooldown": 150,
    # ── class balance in buffer ──
    # Enforce balanced buffer: max 150 samples per class (0=Normal, 1=Attack)
    "max_per_class": 150,
    "target_buffer_dist": {0: 150, 1: 150},  # Target: 150 Normal, 150 Attack
    # ── class imbalance (CrossEntropyLoss weight per class 0,1) ──
    # Higher weight for Attack class to handle imbalance (ratio ~30:1)
    "class_weights": [1.0, 10.0],  # Weight attacks 10x more
    "use_focal_loss": False,  # Use weighted cross-entropy instead
    "focal_gamma": 2.0,  # Focal loss gamma (not used if use_focal_loss=False)
    # ── uncertainty (softmax p_attack thresholds; between → uncertain) ──
    "uncertainty_attack_hi": 0.7,
    "uncertainty_attack_lo": 0.3,
    # ── uncertain graphs: queue for replay on next retrain ──
    "uncertain_buffer_max": 64,
    "uncertain_replay_per_retrain": 32,
    # ── overconfidence detection ──
    # Flag predictions with confidence > threshold as potentially overconfident
    "confidence_threshold": 0.99,
    # Entropy threshold: low entropy (<= threshold) indicates high confidence
    "entropy_threshold": 0.1,
    # True = Welford scaling per batch order; False = offline StandardScaler on full CSV
    "online_feature_norm": False,
    # ── training ──
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 16,  # Flows per graph (for training loader)
    "graph_batch_size": 10,  # Flows per graph for data streaming (smaller = more batches)
    "seed_epochs": 30,
    "retrain_epochs": 10,
    "replay_ratio": 0.3,
    "grad_clip": 1.0,
    # ── EWC (Elastic Weight Consolidation) ──
    "ewc_lambda": 50.0,
    # ── scheduler ──
    "sched_factor": 0.5,
    "sched_patience": 3,
    # ── data paths and stream lengths ──
    "data_path": r"data/UNSW-NB15_1.xlsx",
    "max_samples": 30000,  # Max samples to load (full dataset ~700K rows)
    "sample_ratio": None,  # Float 0-1 to sample fraction
    "use_balanced_stream": True,  # Use balanced streaming for training
    "balance_ratio": 0.5,  # Target ratio for balanced mode
    "seed_stream_len": 1000,  # Flows for seed training
    "online_stream_len": 1000,  # Process N flows online
    "log_every": 100,  # Log every N steps
    # ── simulator ──
    "seed": 42,
    "log_every": 50,
    # ── metrics tracking ──
    # Window size for rolling accuracy calculation
    "rolling_window_size": 200,
    # Track F1 score and entropy per step
    "track_f1_score": True,
    "track_entropy": True,
}
