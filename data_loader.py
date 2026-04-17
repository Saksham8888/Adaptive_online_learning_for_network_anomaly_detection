import logging
import os
from typing import Dict, Generator, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from config import CONFIG
from graph_builder import build_graph
from online_scaler import RunningStandardScaler
# logger = logging.getLogger("AdaptiveGNN.DataLoader")

logger = logging.getLogger("AdaptiveGNN.DataLoader")

_SCALER_COLS = [
    # Basic
    "duration",
    "protocol",
    "packet_count",
    "byte_count",
    # TCP flags
    "flags_syn",
    "flags_ack",
    "flags_fin",
    "flags_rst",
    # Rates
    "flow_packets_per_sec",
    "flow_bytes_per_sec",
    "Srate",
    "Drate",
    # Directional
    "fwd_packet_count",
    "bwd_packet_count",
    "fwd_byte_count",
    "bwd_byte_count",
    # TTL
    "sttl",
    "dttl",
    # TCP window
    "swin",
    "dwin",
    # Jitter
    "sjit",
    "djit",
    # Inter-packet time
    "sintpkt",
    "dintpkt",
    # TCP RTT
    "tcprtt",
    "synack",
    "ackdat",
    # Connection tracking
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    # Service
    "service",
    # Deltas
    "rate_delta",
    "duration_delta",
    "ttl_diff",
]

# Standard UNSW-NB15 training workbook layout (no header row): 49 columns.
# 0-46: features; 47: attack_cat; 48: Label (0/1)
_XLSX_ATTACK_CAT_COL = 47
_XLSX_LABEL_COL = 48
_XLSX_IX = {
    "srcip": 0,
    "sport": 1,
    "dstip": 2,
    "dsport": 3,
    "proto": 4,
    "dur": 6,
    "sbytes": 7,
    "dbytes": 8,
    "spkts": 16,
    "dpkts": 17,
}


def _proto_to_num(proto) -> int:
    if pd.isna(proto):
        return 0
    m = {
        "tcp": 6,
        "udp": 17,
        "icmp": 1,
        "igmp": 2,
        "ipv6": 41,
        "ipv6-icmp": 58,
        "arp": 0,
        "ospf": 89,
    }
    k = str(proto).lower().strip()
    if k in m:
        return m[k]
    return (sum(ord(c) for c in k) % 200) + 50


def _label_from_attack_cat(series: pd.Series) -> pd.Series:
    """
    Binary classification:
    - 0 = Normal (benign traffic) - ONLY exact match "normal"
    - 1 = Attack (all attack types + NA/empty values)
    """

    def get_label(x):
        if pd.isna(x):
            return 1  # NA -> Attack
        val = str(x).strip().lower()
        if val == "normal":
            return 0  # Normal
        return 1  # Everything else -> Attack

    return series.apply(get_label)


def _get_binary_label(
    attack_cat_series: pd.Series, label_col_series: pd.Series = None
) -> pd.Series:
    """
    Get binary label from either:
    1. Direct label column (0/1) if available
    2. Derive from attack_cat: "normal" -> 0, everything else -> 1
    """
    # Try to use direct label column first
    if label_col_series is not None:
        # Ensure it's binary (0 or 1)
        try:
            direct_labels = pd.to_numeric(label_col_series, errors="coerce")
            # Check if it contains valid 0/1 values
            unique_vals = direct_labels.dropna().unique()
            if set(unique_vals).issubset({0, 1}):
                # Convert to int, keep NA as 1 (attack)
                return direct_labels.fillna(1).astype(int)
        except:
            pass

    # Fall back to deriving from attack_cat
    return _label_from_attack_cat(attack_cat_series)


class UNSWNB15DataLoader:
    """
    UNSW-NB15 from CSV (testing layout) or Excel training layout (49 columns, no header).
    Produces flow dicts with optional online normalization, batch z-scores, entropy, sin/cos time.
    Binary classification: Normal (0) vs Attack (1).
    """

    _CSV_REQUIRED = [
        "id",
        "dur",
        "proto",
        "spkts",
        "dpkts",
        "sbytes",
        "dbytes",
        "rate",
        "label",
        "attack_cat",
    ]

    def __init__(
        self,
        data_path: str,
        batch_size: int = 30,
        online_norm: bool = None,
        max_samples: int = None,
        sample_ratio: float = None,
    ):
        """
        Args:
            data_path: Path to CSV or Excel file
            batch_size: Batch size for streaming
            online_norm: Use online normalization (Welford) vs offline StandardScaler
            max_samples: Maximum number of samples to load (None = all)
            sample_ratio: Float 0-1 to sample a fraction of data (e.g., 0.1 for 10%)
        """
        self.data_path = data_path
        self.batch_size = batch_size
        self.online_norm = (
            online_norm
            if online_norm is not None
            else CONFIG.get("online_feature_norm", False)
        )
        self.max_samples = max_samples
        self.sample_ratio = sample_ratio

        logger.info("Loading dataset from %s...", data_path)
        ext = os.path.splitext(data_path)[1].lower()

        if ext in (".xlsx", ".xls"):
            # For large Excel files, use pandas with nrows parameter
            if max_samples:
                # Read only first N rows (most efficient for Excel)
                raw = pd.read_excel(
                    data_path, header=None, engine="openpyxl", nrows=max_samples
                )
                logger.info("Loaded first %d rows from Excel", len(raw))
            elif sample_ratio and sample_ratio < 1.0:
                # Need to read all to sample - use skiprows for efficiency
                import math

                total_est = 2000000  # Estimate for UNSW-NB15
                skip_interval = max(1, int(1 / sample_ratio))
                skiprows = [i for i in range(1, total_est) if i % skip_interval != 0]
                raw = pd.read_excel(
                    data_path, header=None, engine="openpyxl", skiprows=skiprows
                )
                logger.info(
                    "Loaded ~%d rows (%.1f%% sample) from Excel",
                    len(raw),
                    sample_ratio * 100,
                )
            else:
                raw = pd.read_excel(data_path, header=None, engine="openpyxl")

            self.df = UNSWNB15DataLoader._frame_from_xlsx_training(raw)
        else:
            if sample_ratio and sample_ratio < 1.0:
                raw = pd.read_csv(
                    data_path,
                    nrows=int(sample_ratio * 100000)
                    if not max_samples
                    else max_samples,
                )
            elif max_samples:
                raw = pd.read_csv(data_path, nrows=max_samples)
            else:
                raw = pd.read_csv(data_path)

            raw.columns = [
                str(c).lower().strip().replace(" ", "_") for c in raw.columns
            ]
            self.df = UNSWNB15DataLoader._frame_from_csv_testing(raw)

        n_before = len(self.df)
        self.df = self.df.loc[self.df["flow_packets_per_sec"] < 1e6].reset_index(
            drop=True
        )
        n_drop = n_before - len(self.df)
        if n_drop:
            logger.info("Dropped %d rows with flow_packets_per_sec >= 1e6", n_drop)
        if len(self.df) == 0:
            raise ValueError(
                "No rows left after filtering extreme flow_packets_per_sec"
            )

        self._offline_scaler = None
        self._online_scaler = None
        if self.online_norm:
            self._online_scaler = RunningStandardScaler(len(_SCALER_COLS))
            logger.info("Using online (Welford) normalization per batch order.")
        else:
            self._offline_scaler = StandardScaler()
            self.df[_SCALER_COLS] = self._offline_scaler.fit_transform(
                self.df[_SCALER_COLS]
            )
            logger.info("Using offline StandardScaler on engineered features.")

        logger.info("Loaded %d flows", len(self.df))
        logger.info("Class distribution (Binary):")
        label_counts = self.df["label"].value_counts().sort_index()
        for lbl, cnt in label_counts.items():
            lbl_name = "Normal" if lbl == 0 else "Attack"
            logger.info(
                "  Label %d (%s): %d flows (%.1f%%)",
                lbl,
                lbl_name,
                cnt,
                100 * cnt / len(self.df),
            )

        # Show class balance ratio
        n_normal = (self.df["label"] == 0).sum()
        n_attack = (self.df["label"] == 1).sum()
        if n_normal > 0 and n_attack > 0:
            ratio = min(n_normal, n_attack) / max(n_normal, n_attack)
            logger.info("  Class balance ratio: %.2f", ratio)
            if ratio < 0.3:
                logger.warning(
                    "  ⚠ Severe imbalance! Model may be biased toward majority class."
                )
        elif n_normal == 0:
            logger.warning("  ⚠ NO NORMAL SAMPLES! All data is Attack.")
        elif n_attack == 0:
            logger.warning("  ⚠ NO ATTACK SAMPLES! All data is Normal.")

    @staticmethod
    def _frame_from_xlsx_training(raw: pd.DataFrame) -> pd.DataFrame:
        """
        Full UNSW-NB15 column mapping:
        Col 0: srcip, 1: sport, 2: dstip, 3: dsport, 4: proto, 5: state
        Col 6: dur, 7: sbytes, 8: dbytes, 9: sttl, 10: dttl
        Col 11: sloss, 12: dloss, 13: service, 14: Srate, 15: Drate
        Col 16: spkts, 17: dpkts, 18: swin, 19: dwin
        Col 20: stcpb, 21: dtcpb, 22: smeansz, 23: dmeansz
        Col 24: trans_depth, 25: res_bdy_len, 26: sjit, 27: djit
        Col 28: stime, 29: ltime, 30: sintpkt, 31: dintpkt
        Col 32: tcprtt, 33: synack, 34: ackdat
        Col 35-41: Various CT features
        Col 42: is_ftp_login, 43: ct_ftp_cmd, 44: ct_flw_http_mthd
        Col 45-46: More CT features
        Col 47: attack_cat, 48: label
        """
        ncols = raw.shape[1]

        # Handle variable column counts
        if ncols < 47:
            raise ValueError(
                f"Expected at least 47 columns in UNSW-NB15 xlsx, got {ncols}"
            )
        if ncols > 49:
            logger.warning("Extra columns detected (%d). Using first 49.", ncols)
            raw = raw.iloc[:, :49]

        def col(j: int) -> pd.Series:
            if j < 0 or j >= ncols:
                return pd.Series(dtype=object)
            return raw.iloc[:, j]

        def num_col(j: int) -> pd.Series:
            return pd.to_numeric(col(j), errors="coerce").fillna(0.0).astype(np.float64)

        # Core features
        dur = num_col(6)
        spkts = num_col(16)
        dpkts = num_col(17)
        sbytes = num_col(7)
        dbytes = num_col(8)
        total_bytes = sbytes + dbytes

        # Extended features
        sttl = num_col(9)
        dttl = num_col(10)
        Srate = num_col(14)
        Drate = num_col(15)
        swin = num_col(18)
        dwin = num_col(19)
        sjit = num_col(26)
        djit = num_col(27)
        sintpkt = num_col(30)
        dintpkt = num_col(31)
        tcprtt = num_col(32)
        synack = num_col(33)
        ackdat = num_col(34)

        # Connection tracking features
        ct_state_ttl = num_col(35)
        ct_dst_ltm = num_col(37)
        ct_src_ltm = num_col(38)
        ct_src_dport_ltm = num_col(39)
        ct_dst_sport_ltm = num_col(40)
        ct_dst_src_ltm = num_col(41)

        # TCP state
        state = col(5)

        # Protocol
        proto = col(4)

        # Service
        service = col(13)

        # Rate calculations
        rate = (spkts + dpkts) / np.maximum(dur.values, 1e-12)

        # TCP flags from state
        flags_syn = (
            state.astype(str).str.upper().str.contains("SYN", na=False).astype(int)
        )
        flags_ack = (
            state.astype(str).str.upper().str.contains("ACK", na=False).astype(int)
        )
        flags_fin = (
            state.astype(str).str.upper().str.contains("FIN", na=False).astype(int)
        )
        flags_rst = (
            state.astype(str).str.upper().str.contains("RST", na=False).astype(int)
        )

        # Labels
        attack_cat = col(47)
        label_series = col(48) if ncols > 48 else None

        if label_series is not None:
            label = _get_binary_label(attack_cat, label_series)
        else:
            label = _label_from_attack_cat(attack_cat)

        src_ip = col(0).astype(str).fillna("unknown")
        dst_ip = col(2).astype(str).fillna("unknown")

        # Map service to numeric
        service_map = {
            "http": 1,
            "ftp": 2,
            "smtp": 3,
            "ssh": 4,
            "dns": 5,
            "snmp": 6,
            "dhcp": 7,
            "-": 0,
        }
        service_num = (
            service.astype(str).str.lower().map(lambda x: service_map.get(x, 0))
        )

        return pd.DataFrame(
            {
                # IP info
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                # Basic flow info
                "duration": dur,
                "protocol": proto.map(_proto_to_num).fillna(0),
                "packet_count": spkts + dpkts,
                "byte_count": total_bytes,
                # TCP flags
                "flags_syn": flags_syn,
                "flags_ack": flags_ack,
                "flags_fin": flags_fin,
                "flags_rst": flags_rst,
                # Rates
                "flow_packets_per_sec": rate.astype(np.float64),
                "flow_bytes_per_sec": np.where(dur > 0, total_bytes / dur, 0.0),
                "Srate": Srate,
                "Drate": Drate,
                # Directional packets/bytes
                "fwd_packet_count": spkts,
                "bwd_packet_count": dpkts,
                "fwd_byte_count": sbytes,
                "bwd_byte_count": dbytes,
                # TTL
                "sttl": sttl,
                "dttl": dttl,
                # TCP window
                "swin": swin,
                "dwin": dwin,
                # Jitter
                "sjit": sjit,
                "djit": djit,
                # Inter-packet time
                "sintpkt": sintpkt,
                "dintpkt": dintpkt,
                # TCP RTT
                "tcprtt": tcprtt,
                "synack": synack,
                "ackdat": ackdat,
                # Connection tracking
                "ct_state_ttl": ct_state_ttl,
                "ct_dst_ltm": ct_dst_ltm,
                "ct_src_ltm": ct_src_ltm,
                "ct_src_dport_ltm": ct_src_dport_ltm,
                "ct_dst_sport_ltm": ct_dst_sport_ltm,
                "ct_dst_src_ltm": ct_dst_src_ltm,
                # Service
                "service": service_num,
                # Derived deltas
                "rate_delta": pd.Series(rate, dtype=np.float64).diff().fillna(0.0),
                "duration_delta": dur.diff().fillna(0.0),
                "ttl_diff": sttl - dttl,
                # Label
                "label": label,
            }
        )

    @staticmethod
    def _frame_from_csv_testing(raw: pd.DataFrame) -> pd.DataFrame:
        # Check for required columns but be flexible
        required = ["dur", "proto", "spkts", "dpkts", "sbytes", "dbytes"]
        missing = [c for c in required if c not in raw.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        dur = pd.to_numeric(raw["dur"], errors="coerce").fillna(0.0).astype(np.float64)
        rate = (
            pd.to_numeric(raw["rate"], errors="coerce").fillna(0.0).astype(np.float64)
        )
        sbytes = (
            pd.to_numeric(raw["sbytes"], errors="coerce").fillna(0.0).astype(np.float64)
        )
        dbytes = (
            pd.to_numeric(raw["dbytes"], errors="coerce").fillna(0.0).astype(np.float64)
        )
        total_bytes = sbytes + dbytes

        # Try direct label column first, then derive from attack_cat
        label_series = raw["label"] if "label" in raw.columns else None
        attack_cat_series = raw["attack_cat"] if "attack_cat" in raw.columns else None

        if label_series is not None:
            label = _get_binary_label(attack_cat_series, label_series)
        else:
            label = _label_from_attack_cat(attack_cat_series)

        src_id = (
            raw["id"].astype(str) if "id" in raw.columns else pd.Series(range(len(raw)))
        )

        return pd.DataFrame(
            {
                "src_ip": "nb15_s_" + src_id,
                "dst_ip": "nb15_d_" + src_id,
                "duration": dur,
                "protocol": raw["proto"].map(_proto_to_num).fillna(0),
                "packet_count": pd.to_numeric(raw["spkts"], errors="coerce").fillna(0)
                + pd.to_numeric(raw["dpkts"], errors="coerce").fillna(0),
                "byte_count": total_bytes,
                "flags_syn": 0,
                "flags_ack": 0,
                "flow_packets_per_sec": rate,
                "flow_bytes_per_sec": np.where(dur > 0, total_bytes / dur, 0.0),
                "fwd_packet_count": pd.to_numeric(raw["spkts"], errors="coerce")
                .fillna(0)
                .astype(np.float64),
                "bwd_packet_count": pd.to_numeric(raw["dpkts"], errors="coerce")
                .fillna(0)
                .astype(np.float64),
                "fwd_byte_count": sbytes,
                "bwd_byte_count": dbytes,
                "rate_delta": rate.diff().fillna(0.0),
                "duration_delta": dur.diff().fillna(0.0),
                "label": label,
            }
        )

    def _apply_online_scaler(self, b: pd.DataFrame) -> pd.DataFrame:
        out = b.copy()
        X = out[_SCALER_COLS].values.astype(np.float64)
        self._online_scaler.partial_fit(X)
        out[_SCALER_COLS] = self._online_scaler.transform(X)
        return out

    @staticmethod
    def _batch_temporal_and_stats(batch_df: pd.DataFrame) -> List[Dict]:
        n = len(batch_df)
        if n == 0:
            return []
        proto = batch_df["protocol"].values
        _, counts = np.unique(proto, return_counts=True)
        p = counts.astype(np.float64) / counts.sum()
        proto_entropy = float(-np.sum(p * np.log(p + 1e-12)))

        z_pkt = batch_df["packet_count"].values
        z_pkt = (z_pkt - z_pkt.mean()) / (z_pkt.std() + 1e-8)
        z_rate = batch_df["flow_packets_per_sec"].values
        z_rate = (z_rate - z_rate.mean()) / (z_rate.std() + 1e-8)

        denom = max(n - 1, 1)
        angles = 2.0 * np.pi * np.arange(n, dtype=np.float64) / denom
        t_sin = np.sin(angles)
        t_cos = np.cos(angles)

        rows = batch_df.to_dict("records")
        for i, row in enumerate(rows):
            row["batch_z_packet"] = float(z_pkt[i])
            row["batch_z_rate"] = float(z_rate[i])
            row["proto_entropy"] = proto_entropy
            row["t_sin"] = float(t_sin[i])
            row["t_cos"] = float(t_cos[i])
        return rows

    def _slice_to_flows(self, batch_df: pd.DataFrame) -> List[Dict]:
        if self.online_norm:
            batch_df = self._apply_online_scaler(batch_df)
        return self._batch_temporal_and_stats(batch_df)

    def stream(self) -> Generator[Tuple[List[Dict], int], None, None]:
        for i in range(0, len(self.df), self.batch_size):
            batch_df = self.df.iloc[i : i + self.batch_size]
            flows = self._slice_to_flows(batch_df)
            # Label: use MAJORITY class in the batch
            label = int(batch_df["label"].mode().iloc[0])
            yield flows, label

    def stream_balanced(
        self, samples_per_class: int = None, target_ratio: float = 0.5
    ) -> Generator[Tuple[List[Dict], int], None, None]:
        """
        Stream with balanced class sampling using PURE batches (one class per batch).
        """
        df_0 = self.df[self.df["label"] == 0]
        df_1 = self.df[self.df["label"] == 1]

        if samples_per_class is None:
            min_class = min(len(df_0), len(df_1))
            maj_class = max(len(df_0), len(df_1))
            maj_target = int(min_class * (1 - target_ratio) / target_ratio)
            samples_per_class = min(min_class, min(maj_target, maj_class))

        df_0_sample = df_0.sample(
            n=min(samples_per_class, len(df_0)), random_state=42
        ).reset_index(drop=True)
        df_1_sample = df_1.sample(
            n=min(samples_per_class, len(df_1)), random_state=42
        ).reset_index(drop=True)

        logger.info(
            "Balanced stream: %d Normal, %d Attack (%.1f%% Attack)",
            len(df_0_sample),
            len(df_1_sample),
            100 * len(df_1_sample) / (len(df_0_sample) + len(df_1_sample)),
        )

        # Create PURE batches (all same class) and alternate
        batches_0 = [
            df_0_sample.iloc[i : i + self.batch_size]
            for i in range(0, len(df_0_sample), self.batch_size)
        ]
        batches_1 = [
            df_1_sample.iloc[i : i + self.batch_size]
            for i in range(0, len(df_1_sample), self.batch_size)
        ]

        # Alternate between Normal and Attack batches
        max_batches = max(len(batches_0), len(batches_1))
        for i in range(max_batches):
            # Yield Normal batch
            if i < len(batches_0):
                batch_df = batches_0[i].reset_index(drop=True)
                flows = self._slice_to_flows(batch_df)
                yield flows, 0  # Normal

            # Yield Attack batch
            if i < len(batches_1):
                batch_df = batches_1[i].reset_index(drop=True)
                flows = self._slice_to_flows(batch_df)
                yield flows, 1  # Attack
                batch_0, batch_1 = [], []

        # Yield remaining
        if batch_0 or batch_1:
            batch_df = pd.DataFrame(batch_0 + batch_1).reset_index(drop=True)
            flows = self._slice_to_flows(batch_df)
            has_attack = (batch_df["label"] == 1).any()
            label = 1 if has_attack else 0
            yield flows, label

    def load_seed_dataset(
        self, n_samples: int = 80, balanced: bool = True
    ) -> List[Data]:
        """
        Load seed dataset for initial training.

        Args:
            n_samples: Total number of samples (distributed across classes)
            balanced: If True, sample equally from both classes with PURE batches
        """
        if balanced:
            # Sample equally from both classes
            n_per_class = n_samples // 2
            df_0 = self.df[self.df["label"] == 0].sample(
                n=min(n_per_class, (self.df["label"] == 0).sum()), random_state=42
            )
            df_1 = self.df[self.df["label"] == 1].sample(
                n=min(n_per_class, (self.df["label"] == 1).sum()), random_state=42
            )

            logger.info(
                "Balanced seed: %d Normal rows, %d Attack rows", len(df_0), len(df_1)
            )

            graphs = []

            # Create PURE batches (all same class per batch)
            for df, label in [(df_0, 0), (df_1, 1)]:
                for i in range(0, len(df), self.batch_size):
                    batch_df = df.iloc[i : i + self.batch_size]
                    flows = self._slice_to_flows(batch_df)
                    graphs.append(build_graph(flows, label=label))

            # Shuffle the graphs with fixed seed for reproducibility
            import random

            rng = random.Random(42)
            rng.shuffle(graphs)

        else:
            seed_df = self.df.head(n_samples)
            graphs = []

            for i in range(0, len(seed_df), self.batch_size):
                batch_df = seed_df.iloc[i : i + self.batch_size]
                flows = self._slice_to_flows(batch_df)
                label = int(batch_df["label"].mode().iloc[0])
                graphs.append(build_graph(flows, label))

        return graphs


CICDDOS2019DataLoader = UNSWNB15DataLoader
