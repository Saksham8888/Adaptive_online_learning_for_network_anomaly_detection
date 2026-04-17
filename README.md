## ns-3 Network Intrusion Detection Simulation

This module provides ns-3 simulation for generating realistic network traffic with various attack types, integrated with the Adaptive Online GNN pipeline.

### Directory Structure

```
ns3/
├── README.md                 # This file
├── simulator/
│   └── src/
│       ├── intrusion-simulation.cc    # Main simulation
│       └── intrusion-simulation.h     # Header file
├── client/
│   └── ns3_client.py         # Python client for testing
└── wscript                   # Build script
```

### Prerequisites

1. **Install ns-3**
   ```bash
   # Clone ns-3 repository
   git clone https://gitlab.com/nsnam/ns-3-dev.git
   cd ns-3-dev
   
   # Configure with Python bindings
   ./waf configure --enable-sudo --enable-examples --with-python=/usr/bin/python3
   
   # Build
   ./waf build
   ```

2. **Install Python dependencies**
   ```bash
   pip install numpy torch torch-geometric scipy
   ```

### Building the Simulation

1. Copy the simulation files to ns-3:
   ```bash
   cp -r ns3/simulator/src/* ns-3-dev/scratch/
   ```

2. Build and run:
   ```bash
   cd ns-3-dev
   ./waf --run scratch/intrusion-simulation
   ```

### Running with GNN Pipeline

1. **Start the Python GNN Server:**
   ```bash
   cd nnd_2
   python ns3_gnn_server.py --port 5000 --protocol tcp
   ```

2. **Run the ns-3 simulation (modified to send data):**
   ```bash
   cd ns-3-dev
   ./waf --run "scratch/intrusion-simulation --python=1 --python-addr=127.0.0.1 --python-port=5000"
   ```

### Attack Scenarios

The simulation includes the following attack types:

| Attack Type | Time Window | Description |
|-------------|-------------|-------------|
| Volumetric DDoS | 20-30s | UDP flood from multiple sources |
| Slowloris | 35-45s | Slow HTTP connections |
| Port Scan | 50-55s | Sequential TCP port scanning |
| Brute Force | 55-60s | SSH brute force attempts |

### Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--clients` | 20 | Number of normal client nodes |
| `--servers` | 5 | Number of server nodes |
| `--attackers` | 10 | Number of attacker nodes |
| `--time` | 60 | Simulation time in seconds |
| `--batch` | 1.0 | Flow batch interval |
| `--python` | 1 | Enable Python communication |
| `--python-addr` | 127.0.0.1 | Python server address |
| `--python-port` | 5000 | Python server port |

### Flow Data Format

The simulation sends flow data in JSON format:

```json
{
  "flowId": 1,
  "src_ip": "10.1.1.1",
  "dst_ip": "10.1.2.1",
  "src_port": 12345,
  "dst_port": 80,
  "protocol": 6,
  "tx_bytes": 1024,
  "rx_bytes": 2048,
  "tx_packets": 10,
  "rx_packets": 8,
  "tx_first": 1.0,
  "tx_last": 1.5,
  "ttl": 64
}
```

### Testing Without Full ns-3

For quick testing, use the included Python simulator:

```bash
cd nnd_2
python main_simulator.py
```

### Architecture

```
┌─────────────────┐     TCP/UDP      ┌──────────────────┐
│   ns-3 Network  │ ───────────────► │  Python GNN       │
│   Simulator    │   Flow JSON      │  Server           │
│                 │                  │                   │
│  • Clients      │                  │  • Flow Receiver  │
│  • Servers      │                  │  • Graph Builder   │
│  • Attackers    │ ◄─────────────── │  • GNN Classifier │
│  • DDoS         │   Predictions    │  • Drift Detector │
│  • Slowloris    │                  │  • Retraining     │
│  • Port Scan    │                  │                   │
└─────────────────┘                  └───────────────────┘
```

### Customizing Attacks

Edit `intrusion-simulation.cc` to add custom attack scenarios:

```cpp
// Add new attack type
AttackConfig customAttack;
customAttack.type = CUSTOM_ATTACK;
customAttack.name = "Custom Attack";
customAttack.startTime = 45.0;
customAttack.endTime = 50.0;
customAttack.attackerCount = 5;
customAttack.targetStart = 1;
customAttack.targetEnd = m_nServers;
m_attacks.push_back(customAttack);
```
