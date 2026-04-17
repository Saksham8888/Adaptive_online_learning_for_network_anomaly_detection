"""
NS-3 to GNN Integration Server

Receives network flow data from ns-3 simulation via TCP/UDP sockets
and processes them through the adaptive GNN pipeline.

Usage:
    python ns3_gnn_server.py --mode ns3 --port 5000
"""

import argparse
import json
import socket
import threading
import logging
import sys
from typing import List, Dict, Optional
import numpy as np

# Import GNN pipeline components
from config import CONFIG
from learner import AdaptiveOnlineLearner
from graph_builder import build_graph

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("NS3GNNServer")


class NS3FlowReceiver:
    """Receives flow data from ns-3 simulation."""

    def __init__(self, host: str = "0.0.0.0", port: int = 5000, protocol: str = "tcp"):
        self.host = host
        self.port = port
        self.protocol = protocol.lower()
        self.socket = None
        self.running = False
        self.clients = []

    def start(self):
        """Start the flow receiver server."""
        if self.protocol == "tcp":
            self._start_tcp()
        else:
            self._start_udp()

    def _start_tcp(self):
        """Start TCP server."""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind((self.host, self.port))
        self.socket.listen(5)
        self.running = True

        logger.info(f"TCP Server listening on {self.host}:{self.port}")

        while self.running:
            try:
                client_socket, address = self.socket.accept()
                logger.info(f"Connection from ns-3: {address}")
                thread = threading.Thread(
                    target=self._handle_tcp_client, args=(client_socket, address)
                )
                thread.daemon = True
                thread.start()
            except Exception as e:
                if self.running:
                    logger.error(f"Error accepting connection: {e}")

    def _handle_tcp_client(self, client_socket, address):
        """Handle TCP client connection."""
        buffer = ""
        try:
            while self.running:
                data = client_socket.recv(4096)
                if not data:
                    break

                buffer += data.decode("utf-8")

                # Process complete JSON objects
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    if line.strip():
                        try:
                            flows = json.loads(line)
                            self.process_flows(flows)
                        except json.JSONDecodeError as e:
                            logger.warning(f"Invalid JSON: {e}")

        except Exception as e:
            logger.error(f"Client error: {e}")
        finally:
            client_socket.close()
            logger.info(f"Client disconnected: {address}")

    def _start_udp(self):
        """Start UDP server."""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind((self.host, self.port))
        self.running = True

        logger.info(f"UDP Server listening on {self.host}:{self.port}")

        while self.running:
            try:
                data, address = self.socket.recvfrom(65536)
                flows = json.loads(data.decode("utf-8"))
                self.process_flows(flows)
            except Exception as e:
                logger.error(f"UDP receive error: {e}")

    def process_flows(self, flows: List[Dict]) -> Optional[Dict]:
        """Process received flows through GNN pipeline. Override this method."""
        logger.info(f"Received {len(flows)} flows")
        return None

    def stop(self):
        """Stop the server."""
        self.running = False
        if self.socket:
            self.socket.close()


class GNNPipeline:
    """Wrapper for the GNN intrusion detection pipeline."""

    def __init__(self, config: Dict = None):
        self.config = config or CONFIG
        self.learner = AdaptiveOnlineLearner(self.config)
        self.initialized = False
        self.step = 0

        # Statistics
        self.total_flows = 0
        self.total_attacks = 0
        self.total_normal = 0

    def initialize(self, seed_graphs: List = None):
        """Initialize the GNN model with seed data."""
        if seed_graphs is None:
            logger.info("No seed data provided, using untrained model")
            self.initialized = True
            return

        logger.info(f"Training initial model with {len(seed_graphs)} seed graphs")
        self.learner.initial_train(seed_graphs)
        self.initialized = True
        logger.info("GNN model initialized and ready")

    def process_batch(self, flows: List[Dict], label: int = None) -> Dict:
        """
        Process a batch of network flows through the GNN pipeline.

        Args:
            flows: List of flow dictionaries from ns-3
            label: Ground truth label (0=normal, 1=attack, None=unknown)

        Returns:
            Dictionary with prediction results
        """
        self.step += 1

        # Convert ns-3 flows to graph builder format
        converted_flows = self._convert_flows(flows)

        if not converted_flows:
            return {
                "step": self.step,
                "status": "no_valid_flows",
                "pred": -1,
                "conf": 0.0,
            }

        # Update statistics
        self.total_flows += len(converted_flows)
        if label is not None:
            if label == 1:
                self.total_attacks += len(converted_flows)
            else:
                self.total_normal += len(converted_flows)

        # Process through GNN
        if not self.initialized:
            return {
                "step": self.step,
                "status": "not_initialized",
                "pred": -1,
                "conf": 0.0,
            }

        try:
            result = self.learner.process(converted_flows, label=label)

            return {
                "step": self.step,
                "status": "success",
                "pred": result.get("pred", -1),
                "pred_label": result.get("label_str", "Unknown"),
                "conf": result.get("conf", 0.0),
                "drift": result.get("drift", False),
                "drift_info": result.get("drift_info", {}),
                "retrained": result.get("retrained", False),
                "correct": result.get("correct", None),
                "roll_acc": result.get("roll_acc", None),
            }

        except Exception as e:
            logger.error(f"Error processing flows: {e}")
            return {
                "step": self.step,
                "status": "error",
                "error": str(e),
                "pred": -1,
                "conf": 0.0,
            }

    def _convert_flows(self, ns3_flows: List[Dict]) -> List[Dict]:
        """
        Convert ns-3 flow format to graph builder format.

        ns-3 format:
        {
            "flowId": int,
            "src_ip": "x.x.x.x",
            "dst_ip": "x.x.x.x",
            "src_port": int,
            "dst_port": int,
            "protocol": int,
            "tx_bytes": int,
            "rx_bytes": int,
            "tx_packets": int,
            "rx_packets": int,
            ...
        }

        Graph builder format:
        {
            "src_ip": "x.x.x.x",
            "dst_ip": "x.x.x.x",
            "duration": float,
            "protocol": int,
            "packet_count": int,
            "byte_count": int,
            "flags_syn": int,
            ...
        }
        """
        converted = []

        for flow in ns3_flows:
            try:
                # Parse IPs
                src_ip = str(flow.get("src_ip", "0.0.0.0"))
                dst_ip = str(flow.get("dst_ip", "0.0.0.0"))

                # Basic features
                packet_count = flow.get("tx_packets", 0) + flow.get("rx_packets", 0)
                byte_count = flow.get("tx_bytes", 0) + flow.get("rx_bytes", 0)

                # Calculate duration
                tx_first = flow.get("tx_first", 0)
                tx_last = flow.get("tx_last", tx_first)
                duration = max(0.001, tx_last - tx_first)

                # Calculate rates
                tx_rate = flow.get("tx_bytes", 0) / duration if duration > 0 else 0
                rx_rate = flow.get("rx_bytes", 0) / duration if duration > 0 else 0

                # Protocol (6=TCP, 17=UDP, 1=ICMP)
                protocol = flow.get("protocol", 6)

                # TCP flags (inferred from port patterns)
                src_port = flow.get("src_port", 0)
                dst_port = flow.get("dst_port", 0)
                flags_syn = 1 if (protocol == 6 and dst_port in [80, 443, 8080]) else 0
                flags_ack = 1 if (protocol == 6 and packet_count > 1) else 0

                # Connection tracking features (simulated)
                ct_state_ttl = min(100, packet_count // 10 + 1)

                converted_flow = {
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "duration": duration,
                    "protocol": protocol,
                    "packet_count": packet_count,
                    "byte_count": byte_count,
                    "flags_syn": flags_syn,
                    "flags_ack": flags_ack,
                    "flags_fin": 0,
                    "flags_rst": 0,
                    "flow_packets_per_sec": packet_count / duration
                    if duration > 0
                    else 0,
                    "flow_bytes_per_sec": byte_count / duration if duration > 0 else 0,
                    "Srate": flow.get("tx_packets", 0) / duration
                    if duration > 0
                    else 0,
                    "Drate": flow.get("rx_packets", 0) / duration
                    if duration > 0
                    else 0,
                    "fwd_packet_count": flow.get("tx_packets", 0),
                    "bwd_packet_count": flow.get("rx_packets", 0),
                    "fwd_byte_count": flow.get("tx_bytes", 0),
                    "bwd_byte_count": flow.get("rx_bytes", 0),
                    "sttl": flow.get("ttl", 64),
                    "dttl": flow.get("ttl", 64),
                    "swin": flow.get("window_size", 65535),
                    "dwin": flow.get("window_size", 65535),
                    "sjit": 0.05,  # Simulated
                    "djit": 0.05,  # Simulated
                    "sintpkt": duration * 1000 / max(1, flow.get("tx_packets", 1)),
                    "dintpkt": duration * 1000 / max(1, flow.get("rx_packets", 1)),
                    "tcprtt": duration * 0.1,  # Simulated
                    "synack": duration * 0.05,  # Simulated
                    "ackdat": duration * 0.05,  # Simulated
                    "ct_state_ttl": ct_state_ttl,
                    "ct_dst_ltm": ct_state_ttl,
                    "ct_src_ltm": ct_state_ttl,
                    "ct_src_dport_ltm": ct_state_ttl // 2,
                    "ct_dst_sport_ltm": ct_state_ttl // 2,
                    "ct_dst_src_ltm": ct_state_ttl,
                    "service": self._infer_service(dst_port),
                    "rate_delta": 0,
                    "duration_delta": 0,
                    "ttl_diff": 0,
                }

                converted.append(converted_flow)

            except Exception as e:
                logger.warning(f"Error converting flow: {e}")
                continue

        return converted

    def _infer_service(self, port: int) -> int:
        """Infer service type from port number."""
        service_map = {
            80: 1,  # HTTP
            443: 2,  # HTTPS
            53: 3,  # DNS
            22: 4,  # SSH
            21: 5,  # FTP
            25: 6,  # SMTP
            8080: 1,  # HTTP-ALT
            3306: 7,  # MySQL
            5432: 8,  # PostgreSQL
        }
        return service_map.get(port, 0)

    def get_stats(self) -> Dict:
        """Get pipeline statistics."""
        status = self.learner.status()
        return {
            "step": self.step,
            "total_flows": self.total_flows,
            "total_attacks": self.total_attacks,
            "total_normal": self.total_normal,
            "rolling_accuracy": status.get("roll_acc"),
            "n_drifts": status.get("n_drifts", 0),
            "n_retrains": status.get("n_retrains", 0),
            "buffer_size": status.get("buf_size", 0),
            "buffer_dist": status.get("buf_dist", {}),
        }


class NS3GNNServer(NS3FlowReceiver):
    """NS-3 flow receiver with integrated GNN processing."""

    def __init__(self, config: Dict = None, **kwargs):
        super().__init__(**kwargs)
        self.gnn_pipeline = GNNPipeline(config)

    def initialize(self, seed_graphs: List = None):
        """Initialize GNN pipeline."""
        self.gnn_pipeline.initialize(seed_graphs)

    def process_flows(self, flows: List[Dict]) -> Optional[Dict]:
        """Process flows through GNN pipeline."""
        result = self.gnn_pipeline.process_batch(flows)

        # Log prediction
        if result["status"] == "success":
            logger.info(
                f"Step {result['step']}: pred={result['pred_label']} "
                f"conf={result['conf']:.3f} "
                f"{'[DRIFT]' if result['drift'] else ''} "
                f"{'[RETRAINED]' if result['retrained'] else ''}"
            )

            # Log accuracy periodically
            if result["step"] % 50 == 0:
                stats = self.gnn_pipeline.get_stats()
                logger.info(
                    f"Stats: flows={stats['total_flows']} "
                    f"acc={stats['rolling_accuracy']:.3f if stats['rolling_accuracy'] else 'N/A'} "
                    f"drifts={stats['n_drifts']} retrains={stats['n_retrains']}"
                )
        elif result["status"] == "error":
            logger.error(f"Error at step {result['step']}: {result.get('error')}")

        return result

    def get_pipeline(self) -> GNNPipeline:
        """Get the GNN pipeline for external access."""
        return self.gnn_pipeline


def run_server(args):
    """Run the NS-3 GNN server."""
    server = NS3GNNServer(
        host=args.host, port=args.port, protocol=args.protocol, config=CONFIG
    )

    # Initialize with optional seed data
    if args.seed_data:
        logger.info(f"Loading seed data from {args.seed_data}")
        # TODO: Load seed graphs from file
        server.initialize()
    else:
        server.initialize()

    logger.info("Starting NS-3 GNN Server...")
    logger.info(f"Protocol: {args.protocol.upper()}")
    logger.info(f"Listening on: {args.host}:{args.port}")

    try:
        server.start()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.stop()

    # Print final statistics
    stats = server.get_pipeline().get_stats()
    print("\n" + "=" * 60)
    print("FINAL STATISTICS")
    print("=" * 60)
    print(f"Total flows processed: {stats['total_flows']}")
    print(f"Normal traffic: {stats['total_normal']}")
    print(f"Attack traffic: {stats['total_attacks']}")
    print(f"Drift events detected: {stats['n_drifts']}")
    print(f"Retraining events: {stats['n_retrains']}")
    print(f"Final buffer size: {stats['buffer_size']}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NS-3 to GNN Integration Server")

    parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=5000, help="Port to listen on (default: 5000)"
    )
    parser.add_argument(
        "--protocol",
        type=str,
        choices=["tcp", "udp"],
        default="tcp",
        help="Protocol to use (default: tcp)",
    )
    parser.add_argument(
        "--seed-data", type=str, default=None, help="Path to seed data file"
    )

    args = parser.parse_args()
    run_server(args)
