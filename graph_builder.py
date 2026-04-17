"""
Graph construction from batches of network flows.

build_graph() converts a list of flow dicts into a PyTorch Geometric Data object:
  - Nodes: distinct IPs (src_ip / dst_ip)
  - Edges: one directed edge per flow
  - Node features: 30-dim aggregated per IP
  - Edge attributes: 25-dim per flow
  - All features column-wise L2-normalized
"""

from typing import Dict, List, Optional

import numpy as np
import torch
from torch_geometric.data import Data

from config import CONFIG

# Feature dimensions
NODE_FEAT_DIM = 30
EDGE_FEAT_DIM = 25


def build_graph(flows: List[Dict], label: Optional[int] = None) -> Data:
    """
    Build a PyG Data graph from a batch of flow records.

    Expanded features from UNSW-NB15 dataset:
    - Node: aggregated flow statistics per IP
    - Edge: per-flow features (traffic, TCP, CT stats)
    """
    if not flows:
        raise ValueError("Cannot build graph from empty flow list")

    unique_ips = sorted({f["src_ip"] for f in flows} | {f["dst_ip"] for f in flows})
    ip_to_idx = {ip: i for i, ip in enumerate(unique_ips)}
    V = len(unique_ips)
    E = len(flows)

    node_feats = np.zeros((V, NODE_FEAT_DIM), dtype=np.float32)
    edge_src = []
    edge_dst = []
    edge_feats = np.zeros((E, EDGE_FEAT_DIM), dtype=np.float32)

    src_stats = {i: [] for i in range(V)}
    dst_stats = {i: [] for i in range(V)}
    src_out = np.zeros(V, dtype=np.float32)
    src_in = np.zeros(V, dtype=np.float32)

    # Edge feature extraction
    for k, f in enumerate(flows):
        si = ip_to_idx[f["src_ip"]]
        di = ip_to_idx[f["dst_ip"]]
        edge_src.append(si)
        edge_dst.append(di)

        src_stats[si].append(k)
        dst_stats[di].append(k)

        # Basic traffic
        edge_feats[k, 0] = f.get("packet_count", 0)
        edge_feats[k, 1] = f.get("byte_count", 0)
        edge_feats[k, 2] = f.get("duration", 0)
        edge_feats[k, 3] = f.get("protocol", 0)

        # TCP flags
        edge_feats[k, 4] = f.get("flags_syn", 0)
        edge_feats[k, 5] = f.get("flags_ack", 0)
        edge_feats[k, 6] = f.get("flags_fin", 0)
        edge_feats[k, 7] = f.get("flags_rst", 0)

        # Rates
        edge_feats[k, 8] = f.get("flow_packets_per_sec", 0)
        edge_feats[k, 9] = f.get("flow_bytes_per_sec", 0)
        edge_feats[k, 10] = f.get("Srate", 0)
        edge_feats[k, 11] = f.get("Drate", 0)

        # Directional
        edge_feats[k, 12] = f.get("fwd_packet_count", 0)
        edge_feats[k, 13] = f.get("bwd_packet_count", 0)
        edge_feats[k, 14] = f.get("fwd_byte_count", 0)
        edge_feats[k, 15] = f.get("bwd_byte_count", 0)

        # TTL
        edge_feats[k, 16] = f.get("sttl", 0)
        edge_feats[k, 17] = f.get("dttl", 0)

        # TCP stats
        edge_feats[k, 18] = f.get("swin", 0)
        edge_feats[k, 19] = f.get("dwin", 0)
        edge_feats[k, 20] = f.get("tcprtt", 0)
        edge_feats[k, 21] = f.get("synack", 0)

        # Jitter
        edge_feats[k, 22] = f.get("sjit", 0)
        edge_feats[k, 23] = f.get("djit", 0)

        # Service
        edge_feats[k, 24] = f.get("service", 0)

        src_out[si] += 1
        src_in[di] += 1

    # Node feature aggregation
    for i in range(V):
        row = node_feats[i]

        src_k = src_stats[i]
        dst_k = dst_stats[i]
        all_k = src_k + dst_k

        if all_k:
            pkts = [edge_feats[k, 0] for k in all_k]
            byts = [edge_feats[k, 1] for k in all_k]
            durs = [edge_feats[k, 2] for k in all_k]

            row[0] = float(np.mean(pkts))
            row[1] = float(np.mean(byts))
            row[2] = float(np.mean(durs))

        if src_k:
            # Outgoing stats
            row[3] = float(np.mean([edge_feats[k, 0] for k in src_k]))  # avg packets
            row[4] = float(np.mean([edge_feats[k, 1] for k in src_k]))  # avg bytes
            row[5] = sum(edge_feats[k, 4] for k in src_k)  # SYN count
            row[6] = sum(edge_feats[k, 5] for k in src_k)  # ACK count
            row[7] = float(np.mean([edge_feats[k, 3] for k in src_k]))  # avg protocol
            row[8] = float(np.mean([edge_feats[k, 8] for k in src_k]))  # avg rate
            row[9] = float(np.mean([edge_feats[k, 10] for k in src_k]))  # Srate

        if dst_k:
            # Incoming stats
            row[10] = float(np.mean([edge_feats[k, 0] for k in dst_k]))  # avg packets
            row[11] = float(np.mean([edge_feats[k, 1] for k in dst_k]))  # avg bytes
            row[12] = sum(edge_feats[k, 4] for k in dst_k)  # SYN count
            row[13] = sum(edge_feats[k, 5] for k in dst_k)  # ACK count
            row[14] = float(np.mean([edge_feats[k, 9] for k in dst_k]))  # Drate

        # Degree features
        row[15] = src_out[i]
        row[16] = src_in[i]
        row[17] = src_out[i] + src_in[i]  # total degree

        # TCP window stats
        if src_k:
            row[18] = float(np.mean([edge_feats[k, 18] for k in src_k]))  # avg swin
            row[19] = float(np.mean([edge_feats[k, 20] for k in src_k]))  # avg tcprtt

        # TTL stats
        if src_k and dst_k:
            row[20] = float(np.mean([edge_feats[k, 16] for k in src_k]))  # avg sttl
            row[21] = float(np.mean([edge_feats[k, 17] for k in dst_k]))  # avg dttl

        # Jitter
        if src_k:
            row[22] = float(np.mean([edge_feats[k, 22] for k in src_k]))
        if dst_k:
            row[23] = float(np.mean([edge_feats[k, 23] for k in dst_k]))

        # Service mode
        if all_k:
            services = [edge_feats[k, 24] for k in all_k]
            row[24] = max(set(services), key=services.count) if services else 0

        # Byte ratio
        if src_k:
            row[25] = float(np.mean([edge_feats[k, 14] for k in src_k]))  # fwd bytes
        if dst_k:
            row[26] = float(np.mean([edge_feats[k, 15] for k in dst_k]))  # bwd bytes

        # Connection tracking aggregated
        row[27] = src_out[i] / max(src_in[i], 1)  # out/in ratio
        row[28] = float(np.mean([edge_feats[k, 12] for k in src_k])) if src_k else 0
        row[29] = float(np.mean([edge_feats[k, 13] for k in dst_k])) if dst_k else 0

    # L2 normalize
    for j in range(NODE_FEAT_DIM):
        col = node_feats[:, j]
        norm = np.linalg.norm(col)
        if norm > 1e-8:
            node_feats[:, j] = col / norm

    for j in range(EDGE_FEAT_DIM):
        col = edge_feats[:, j]
        norm = np.linalg.norm(col)
        if norm > 1e-8:
            edge_feats[:, j] = col / norm

    x = torch.from_numpy(node_feats)
    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr = torch.from_numpy(edge_feats)
    y = torch.tensor([label if label is not None else -1], dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
