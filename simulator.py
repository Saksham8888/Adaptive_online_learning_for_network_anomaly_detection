"""
S3 Network Traffic Simulator for Adaptive GNN Testing.

Generates synthetic network flows with configurable attack phases
for testing concept drift detection and model adaptation.

Features:
- Normal traffic generation (HTTP, HTTPS, DNS, SSH, FTP)
- Attack types: DDoS (volumetric, slowloris), Port Scan, Brute Force
- Configurable phases with concept drift
- All features match UNSW-NB15 format
"""

from typing import Tuple, List, Dict, Generator
import numpy as np
from config import CONFIG


class S3Simulator:
    """
    S3 Network Traffic Simulator.

    Attack phases:
        Phase 0 (baseline): Normal traffic only
        Phase 1: Normal + DDoS (volumetric)
        Phase 2: Normal + Slowloris
        Phase 3: Normal + Port Scan
        Phase 4: Normal + Brute Force
        Phase 5: Normal + Mixed attacks
    """

    # Protocol codes
    PROTO_MAP = {"tcp": 6, "udp": 17, "icmp": 1}
    SERVICE_MAP = {"http": 1, "https": 2, "dns": 3, "ssh": 4, "ftp": 5, "smtp": 6}

    def __init__(self, seed: int = None):
        self.seed = seed or CONFIG.get("seed", 42)
        self.rng = np.random.RandomState(self.seed)
        self.phase = 0
        self.step = 0

    def _generate_normal(self, n_flows: int = 20) -> List[Dict]:
        """Generate normal traffic patterns."""
        services = ["http", "https", "dns", "ssh", "ftp"]
        ips = [
            f"192.168.{self.rng.randint(1, 10)}.{self.rng.randint(1, 255)}"
            for _ in range(20)
        ]

        flows = []
        for _ in range(n_flows):
            service = self.rng.choice(services)
            dur = self.rng.exponential(2.0) + 0.1
            spkts = self.rng.randint(5, 50)
            dpkts = self.rng.randint(5, 50)
            sbytes = self.rng.randint(500, 10000)
            dbytes = self.rng.randint(500, 10000)

            flows.append(
                {
                    "src_ip": self.rng.choice(ips),
                    "dst_ip": self.rng.choice(ips),
                    "duration": dur,
                    "protocol": self.PROTO_MAP["tcp"],
                    "packet_count": spkts + dpkts,
                    "byte_count": sbytes + dbytes,
                    "flags_syn": 1 if service in ["http", "https"] else 0,
                    "flags_ack": 1,
                    "flags_fin": 0,
                    "flags_rst": 0,
                    "flow_packets_per_sec": (spkts + dpkts) / max(dur, 0.1),
                    "flow_bytes_per_sec": (sbytes + dbytes) / max(dur, 0.1),
                    "Srate": spkts / max(dur, 0.1),
                    "Drate": dpkts / max(dur, 0.1),
                    "fwd_packet_count": spkts,
                    "bwd_packet_count": dpkts,
                    "fwd_byte_count": sbytes,
                    "bwd_byte_count": dbytes,
                    "sttl": self.rng.randint(60, 255),
                    "dttl": self.rng.randint(60, 255),
                    "swin": self.rng.randint(1000, 65535),
                    "dwin": self.rng.randint(1000, 65535),
                    "sjit": abs(self.rng.normal(0.05, 0.02)),
                    "djit": abs(self.rng.normal(0.05, 0.02)),
                    "sintpkt": dur / max(spkts, 1) * 1000,
                    "dintpkt": dur / max(dpkts, 1) * 1000,
                    "tcprtt": self.rng.exponential(0.1),
                    "synack": self.rng.exponential(0.05),
                    "ackdat": self.rng.exponential(0.05),
                    "ct_state_ttl": self.rng.randint(1, 10),
                    "ct_dst_ltm": self.rng.randint(1, 20),
                    "ct_src_ltm": self.rng.randint(1, 20),
                    "ct_src_dport_ltm": self.rng.randint(1, 15),
                    "ct_dst_sport_ltm": self.rng.randint(1, 15),
                    "ct_dst_src_ltm": self.rng.randint(1, 10),
                    "service": self.SERVICE_MAP.get(service, 0),
                    "rate_delta": 0,
                    "duration_delta": 0,
                    "ttl_diff": 0,
                }
            )
        return flows

    def _generate_ddos_volumetric(self, n_flows: int = 30) -> List[Dict]:
        """Generate volumetric DDoS traffic."""
        bots = [
            f"10.{self.rng.randint(1, 10)}.{self.rng.randint(1, 255)}.{self.rng.randint(1, 255)}"
            for _ in range(100)
        ]
        target = "192.168.1.100"

        flows = []
        for _ in range(n_flows):
            dur = self.rng.exponential(0.1) + 0.01
            spkts = self.rng.randint(100, 1000)
            dpkts = self.rng.randint(0, 10)
            sbytes = self.rng.randint(50000, 500000)
            dbytes = self.rng.randint(0, 100)

            flows.append(
                {
                    "src_ip": self.rng.choice(bots),
                    "dst_ip": target,
                    "duration": dur,
                    "protocol": self.PROTO_MAP["tcp"],
                    "packet_count": spkts + dpkts,
                    "byte_count": sbytes + dbytes,
                    "flags_syn": 1,
                    "flags_ack": 0,
                    "flags_fin": 0,
                    "flags_rst": 0,
                    "flow_packets_per_sec": (spkts + dpkts) / max(dur, 0.01),
                    "flow_bytes_per_sec": sbytes / max(dur, 0.01),
                    "Srate": spkts / max(dur, 0.01),
                    "Drate": dpkts / max(dur, 0.01),
                    "fwd_packet_count": spkts,
                    "bwd_packet_count": dpkts,
                    "fwd_byte_count": sbytes,
                    "bwd_byte_count": dbytes,
                    "sttl": 64,
                    "dttl": 128,
                    "swin": 29200,
                    "dwin": 29200,
                    "sjit": abs(self.rng.normal(0.01, 0.005)),
                    "djit": 0,
                    "sintpkt": dur / max(spkts, 1) * 1000,
                    "dintpkt": 100,
                    "tcprtt": 0,
                    "synack": 0,
                    "ackdat": 0,
                    "ct_state_ttl": 1,
                    "ct_dst_ltm": 1,
                    "ct_src_ltm": 100,
                    "ct_src_dport_ltm": 1,
                    "ct_dst_sport_ltm": 1,
                    "ct_dst_src_ltm": 100,
                    "service": self.SERVICE_MAP["http"],
                    "rate_delta": 0,
                    "duration_delta": 0,
                    "ttl_diff": -64,
                }
            )
        return flows

    def _generate_slowloris(self, n_flows: int = 10) -> List[Dict]:
        """Generate Slowloris attack traffic."""
        attackers = [
            f"10.{self.rng.randint(1, 10)}.{self.rng.randint(1, 255)}.{self.rng.randint(1, 255)}"
            for _ in range(20)
        ]
        target = "192.168.1.100"

        flows = []
        for _ in range(n_flows):
            dur = self.rng.exponential(60) + 30
            spkts = self.rng.randint(1, 5)
            dpkts = self.rng.randint(0, 2)
            sbytes = self.rng.randint(50, 200)
            dbytes = self.rng.randint(0, 50)

            flows.append(
                {
                    "src_ip": self.rng.choice(attackers),
                    "dst_ip": target,
                    "duration": dur,
                    "protocol": self.PROTO_MAP["tcp"],
                    "packet_count": spkts + dpkts,
                    "byte_count": sbytes + dbytes,
                    "flags_syn": 1,
                    "flags_ack": 1,
                    "flags_fin": 0,
                    "flags_rst": 0,
                    "flow_packets_per_sec": (spkts + dpkts) / max(dur, 1),
                    "flow_bytes_per_sec": sbytes / max(dur, 1),
                    "Srate": spkts / max(dur, 1),
                    "Drate": dpkts / max(dur, 1),
                    "fwd_packet_count": spkts,
                    "bwd_packet_count": dpkts,
                    "fwd_byte_count": sbytes,
                    "bwd_byte_count": dbytes,
                    "sttl": 64,
                    "dttl": 128,
                    "swin": 512,
                    "dwin": 65535,
                    "sjit": abs(self.rng.normal(0.5, 0.2)),
                    "djit": abs(self.rng.normal(0.1, 0.05)),
                    "sintpkt": dur / max(spkts, 1) * 1000,
                    "dintpkt": 5000,
                    "tcprtt": self.rng.exponential(1),
                    "synack": self.rng.exponential(0.5),
                    "ackdat": self.rng.exponential(0.5),
                    "ct_state_ttl": 50,
                    "ct_dst_ltm": 1,
                    "ct_src_ltm": 50,
                    "ct_src_dport_ltm": 1,
                    "ct_dst_sport_ltm": 1,
                    "ct_dst_src_ltm": 50,
                    "service": self.SERVICE_MAP["http"],
                    "rate_delta": 0,
                    "duration_delta": 0,
                    "ttl_diff": -64,
                }
            )
        return flows

    def _generate_port_scan(self, n_flows: int = 50) -> List[Dict]:
        """Generate port scan traffic."""
        scanners = [
            f"10.{self.rng.randint(1, 10)}.{self.rng.randint(1, 255)}.{self.rng.randint(1, 255)}"
            for _ in range(10)
        ]
        targets = [f"192.168.1.{i}" for i in range(1, 50)]

        flows = []
        for _ in range(n_flows):
            dur = self.rng.exponential(0.5) + 0.01
            spkts = 1
            dpkts = self.rng.randint(0, 2)
            sbytes = self.rng.randint(40, 100)
            dbytes = self.rng.randint(0, 50)

            flows.append(
                {
                    "src_ip": self.rng.choice(scanners),
                    "dst_ip": self.rng.choice(targets),
                    "duration": dur,
                    "protocol": self.PROTO_MAP["tcp"],
                    "packet_count": spkts + dpkts,
                    "byte_count": sbytes + dbytes,
                    "flags_syn": 1,
                    "flags_ack": 0,
                    "flags_fin": 0,
                    "flags_rst": 1 if self.rng.random() > 0.5 else 0,
                    "flow_packets_per_sec": (spkts + dpkts) / max(dur, 0.01),
                    "flow_bytes_per_sec": sbytes / max(dur, 0.01),
                    "Srate": spkts / max(dur, 0.01),
                    "Drate": dpkts / max(dur, 0.01),
                    "fwd_packet_count": spkts,
                    "bwd_packet_count": dpkts,
                    "fwd_byte_count": sbytes,
                    "bwd_byte_count": dbytes,
                    "sttl": 64,
                    "dttl": 64,
                    "swin": 1024,
                    "dwin": 1024,
                    "sjit": 0,
                    "djit": 0,
                    "sintpkt": dur * 1000,
                    "dintpkt": 0,
                    "tcprtt": 0,
                    "synack": 0,
                    "ackdat": 0,
                    "ct_state_ttl": 1,
                    "ct_dst_ltm": 1,
                    "ct_src_ltm": 50,
                    "ct_src_dport_ltm": 50,
                    "ct_dst_sport_ltm": 50,
                    "ct_dst_src_ltm": 50,
                    "service": 0,
                    "rate_delta": 0,
                    "duration_delta": 0,
                    "ttl_diff": 0,
                }
            )
        return flows

    def _generate_brute_force(self, n_flows: int = 15) -> List[Dict]:
        """Generate brute force SSH attack."""
        attackers = [
            f"10.{self.rng.randint(1, 10)}.{self.rng.randint(1, 255)}.{self.rng.randint(1, 255)}"
            for _ in range(30)
        ]
        target = "192.168.1.100"

        flows = []
        for _ in range(n_flows):
            dur = self.rng.exponential(2) + 0.5
            spkts = self.rng.randint(5, 20)
            dpkts = self.rng.randint(5, 20)
            sbytes = self.rng.randint(500, 2000)
            dbytes = self.rng.randint(500, 2000)

            flows.append(
                {
                    "src_ip": self.rng.choice(attackers),
                    "dst_ip": target,
                    "duration": dur,
                    "protocol": self.PROTO_MAP["tcp"],
                    "packet_count": spkts + dpkts,
                    "byte_count": sbytes + dbytes,
                    "flags_syn": 1,
                    "flags_ack": 1,
                    "flags_fin": 0,
                    "flags_rst": 0,
                    "flow_packets_per_sec": (spkts + dpkts) / max(dur, 0.1),
                    "flow_bytes_per_sec": (sbytes + dbytes) / max(dur, 0.1),
                    "Srate": spkts / max(dur, 0.1),
                    "Drate": dpkts / max(dur, 0.1),
                    "fwd_packet_count": spkts,
                    "bwd_packet_count": dpkts,
                    "fwd_byte_count": sbytes,
                    "bwd_byte_count": dbytes,
                    "sttl": 64,
                    "dttl": 128,
                    "swin": 8192,
                    "dwin": 8192,
                    "sjit": abs(self.rng.normal(0.1, 0.05)),
                    "djit": abs(self.rng.normal(0.1, 0.05)),
                    "sintpkt": dur / max(spkts, 1) * 1000,
                    "dintpkt": dur / max(dpkts, 1) * 1000,
                    "tcprtt": self.rng.exponential(0.2),
                    "synack": self.rng.exponential(0.1),
                    "ackdat": self.rng.exponential(0.1),
                    "ct_state_ttl": 30,
                    "ct_dst_ltm": 1,
                    "ct_src_ltm": 30,
                    "ct_src_dport_ltm": 1,
                    "ct_dst_sport_ltm": 1,
                    "ct_dst_src_ltm": 30,
                    "service": self.SERVICE_MAP["ssh"],
                    "rate_delta": 0,
                    "duration_delta": 0,
                    "ttl_diff": -64,
                }
            )
        return flows

    def _mix_flows(
        self,
        normal_flows: List[Dict],
        attack_flows: List[Dict],
        attack_ratio: float = 0.3,
    ) -> Tuple[List[Dict], int]:
        """Mix normal and attack flows."""
        n_attack = int(len(normal_flows) * attack_ratio / (1 - attack_ratio))
        n_attack = min(n_attack, len(attack_flows), len(normal_flows) * 2)

        if n_attack == 0:
            return normal_flows, 0

        mixed = list(normal_flows) + attack_flows[:n_attack]
        self.rng.shuffle(mixed)
        return mixed, 1

    def set_phase(self, phase: int):
        """Set the current attack phase."""
        self.phase = phase
        print(f"S3 Simulator: Phase {phase} activated")

    def stream(
        self, n_steps: int = 500
    ) -> Generator[Tuple[List[Dict], int], None, None]:
        """
        Stream synthetic traffic with configurable phases.

        Phase assignments:
        - Steps 0-99: Normal only (baseline)
        - Steps 100-199: Normal + Volumetric DDoS
        - Steps 200-299: Normal + Slowloris
        - Steps 300-399: Normal + Port Scan
        - Steps 400-499: Normal + Brute Force
        """
        phase_names = [
            "Baseline (Normal only)",
            "Volumetric DDoS",
            "Slowloris",
            "Port Scan",
            "Brute Force SSH",
        ]

        prev_phase = -1

        for t in range(n_steps):
            # Determine phase
            if t < 100:
                phase = 0
            elif t < 200:
                phase = 1
            elif t < 300:
                phase = 2
            elif t < 400:
                phase = 3
            else:
                phase = 4

            # Log phase change
            if phase != prev_phase:
                print(f"\n{'=' * 60}")
                print(
                    f"S3 Simulator: {phase_names[phase]} Phase (steps {t}-{min(t + 100, n_steps)})"
                )
                print(f"{'=' * 60}\n")
                prev_phase = phase

            # Generate normal traffic
            n_normal = self.rng.randint(15, 35)
            normal_flows = self._generate_normal(n_normal)

            # Add attack traffic based on phase
            if phase == 0:
                # Baseline: normal only
                flows = normal_flows
                label = 0
            elif phase == 1:
                # Volumetric DDoS
                n_attack = self.rng.randint(30, 60)
                attack_flows = self._generate_ddos_volumetric(n_attack)
                flows, label = self._mix_flows(normal_flows, attack_flows, 0.4)
            elif phase == 2:
                # Slowloris
                n_attack = self.rng.randint(10, 25)
                attack_flows = self._generate_slowloris(n_attack)
                flows, label = self._mix_flows(normal_flows, attack_flows, 0.3)
            elif phase == 3:
                # Port Scan
                n_attack = self.rng.randint(40, 80)
                attack_flows = self._generate_port_scan(n_attack)
                flows, label = self._mix_flows(normal_flows, attack_flows, 0.5)
            else:
                # Brute Force
                n_attack = self.rng.randint(15, 30)
                attack_flows = self._generate_brute_force(n_attack)
                flows, label = self._mix_flows(normal_flows, attack_flows, 0.35)

            self.step += 1
            yield flows, label

    def get_phase_info(self) -> Dict:
        """Get information about current phase."""
        phase_names = [
            "Baseline (Normal only)",
            "Volumetric DDoS",
            "Slowloris",
            "Port Scan",
            "Brute Force SSH",
        ]
        return {
            "current_phase": self.phase,
            "phase_name": phase_names[self.phase]
            if self.phase < len(phase_names)
            else "Unknown",
            "total_steps": self.step,
        }


# Alias for backwards compatibility
TrafficSimulator = S3Simulator
