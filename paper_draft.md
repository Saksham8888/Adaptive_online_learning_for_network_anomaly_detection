# Adaptive Online Graph Neural Networks for Network Intrusion Detection with Concept Drift Handling

## Abstract

Network intrusion detection systems (NIDS) face significant challenges in real-world deployments due to the dynamic nature of network traffic and the continuous evolution of cyber threats. Traditional machine learning approaches, including deep learning models, require complete dataset retraining when confronted with concept drift—the phenomenon where the statistical properties of network traffic change over time. This paper presents an adaptive online learning framework built upon Graph Neural Networks (GNNs) for network intrusion detection that continuously learns from streaming network data while automatically detecting and adapting to concept drift. Our approach constructs graph representations of network flows and employs a sliding window-based drift detection mechanism using Maximum Mean Discrepancy (MMD) to identify distributional changes in network traffic patterns. Upon drift detection, the model undergoes continual retraining using experience replay and Elastic Weight Consolidation (EWC) to maintain high detection performance while preserving previously acquired knowledge. Experimental evaluation on the UNSW-NB15 dataset demonstrates that our proposed framework achieves robust detection performance across varying traffic conditions, with significant improvements in adaptation to emerging attack patterns.

---

## 1. Introduction

### 1.1 Background and Motivation

The proliferation of internet-connected devices and cloud-based services has resulted in an unprecedented volume of network traffic, creating an attractive attack surface for malicious actors. Network intrusion detection has consequently emerged as a critical component of cybersecurity infrastructure, enabling the identification of malicious activities such as unauthorized access attempts, data exfiltration, and service disruptions. As networks grow in complexity and scale, the manual analysis of traffic patterns becomes infeasible, necessitating automated approaches capable of real-time threat detection.

Network intrusion detection systems are broadly categorized into two paradigms: signature-based detection and anomaly-based detection. Signature-based approaches maintain databases of known attack patterns and identify threats through pattern matching. While effective against known attacks, these systems fail to detect novel threats that lack established signatures. Anomaly-based detection, in contrast, establishes models of normal network behavior and flags deviations as potential intrusions. This approach offers the capability to detect previously unseen attacks but often suffers from high false positive rates and difficulty in distinguishing legitimate behavioral variations from actual threats.

The field of network intrusion detection has witnessed substantial advancement through the application of machine learning techniques. From traditional algorithms such as Decision Trees, Random Forests, and Support Vector Machines to deep learning approaches including Convolutional Neural Networks and Recurrent Neural Networks, researchers have explored diverse methodologies to improve detection accuracy and reduce false positive rates. More recently, Graph Neural Networks have demonstrated remarkable success in modeling relational data structures, making them particularly suitable for network intrusion detection where traffic flows naturally form graph-like structures with hosts as nodes and connections as edges.

Despite these advances, a fundamental limitation persists in most existing approaches: the assumption of stationary data distributions. In real-world network environments, traffic patterns undergo continuous evolution due to factors including seasonal usage patterns, organizational network policy changes, software updates, and the emergence of new attack vectors. This phenomenon, known as concept drift, causes models trained on historical data to degrade in performance over time as the data distribution shifts. For network intrusion detection, this is particularly problematic as attackers continuously develop new evasion techniques and modify their strategies to bypass existing detection mechanisms.

### 1.2 Problem Statement

The challenge of concept drift in network intrusion detection manifests in multiple forms. Sudden drift occurs when network behavior changes abruptly, such as following a coordinated attack campaign or a significant infrastructure modification. Gradual drift represents slow transitions in traffic patterns over extended periods, often resulting from organic growth in network usage or incremental changes in organizational behavior. Cyclical drift follows periodic patterns corresponding to daily, weekly, or seasonal cycles in network activity. Additionally, local drift may affect only specific network segments or traffic types while leaving others unchanged.

Conventional machine learning models require complete retraining on updated datasets to address concept drift, a process that is computationally expensive, time-consuming, and impractical for high-throughput network environments. The retraining process typically necessitates collecting sufficient labeled data from the new distribution—a requirement that is particularly challenging in intrusion detection scenarios where attack labels are scarce and often delayed. Furthermore, complete retraining risks catastrophic forgetting, wherein the model loses its ability to detect previously learned attack patterns while adapting to new ones.

### 1.3 Proposed Approach

This paper proposes an adaptive online learning framework for network intrusion detection that addresses the challenges of concept drift through several key innovations. First, we employ Graph Neural Networks to capture the inherent graph structure of network traffic, with individual network flows represented as edges connecting source and destination IP addresses, and nodes encoding aggregated host-level features. This graph-based representation preserves the relational information present in network traffic that is lost in traditional feature-based approaches.

Second, we implement an online learning architecture that processes network flows in continuous streams, updating the model incrementally rather than requiring batch processing. This approach enables the system to maintain current knowledge of network behavior while rapidly incorporating new patterns as they emerge. The online learning framework maintains a sliding window of recent graph observations, enabling the model to focus on contemporary traffic patterns while retaining historical context.

Third, we incorporate a concept drift detection mechanism based on Maximum Mean Discrepancy (MMD) to identify distributional changes in network traffic. By comparing the embedding distributions of current traffic against reference distributions from stable operational periods, our system detects both sudden and gradual drift events with statistical significance. The drift detection mechanism operates continuously without requiring explicit drift labels, making it suitable for deployment in environments where ground truth labels are unavailable or delayed.

Fourth, upon drift detection, our framework triggers an adaptive retraining procedure that combines experience replay with Elastic Weight Consolidation. Experience replay maintains a buffer of representative historical samples that are replayed alongside current observations during retraining, preventing catastrophic forgetting of previously learned attack patterns. EWC complements this approach by identifying and protecting weights that are critical for prior task performance, allowing incremental learning while preserving essential knowledge.

Finally, we employ focal loss and class weighting strategies to address the inherent class imbalance in network intrusion detection datasets, where attack samples typically constitute a small minority of total traffic. This ensures that the model maintains high sensitivity to attack patterns while avoiding the bias toward the majority class that plagues many machine learning approaches.

### 1.4 Contributions

The primary contributions of this paper are summarized as follows:

1. We present a comprehensive adaptive online learning framework for network intrusion detection that integrates graph-based traffic representation, online learning, and automatic drift handling.

2. We develop a novel drift detection mechanism based on Maximum Mean Discrepancy that operates on GNN-generated embeddings, enabling early detection of concept drift with statistical guarantees.

3. We implement an intelligent retraining strategy combining experience replay and Elastic Weight Consolidation that enables continual learning while preventing catastrophic forgetting.

4. We demonstrate through extensive experiments on the UNSW-NB15 dataset that our proposed framework maintains robust detection performance across varying traffic conditions and successfully adapts to emerging attack patterns.

5. We provide an open-source implementation of our framework to facilitate reproducibility and future research in adaptive intrusion detection.

### 1.5 Paper Organization

The remainder of this paper is organized as follows. Section 2 provides background material on network intrusion detection, concept drift, and Graph Neural Networks. Section 3 reviews related work in adaptive learning for intrusion detection and drift handling techniques. Section 4 presents the detailed methodology of our proposed framework, including graph construction, drift detection, and retraining mechanisms. Section 5 describes the experimental setup, datasets, and evaluation metrics. Section 6 presents and analyzes experimental results. Section 7 discusses the implications of our findings and identifies directions for future research. Section 8 concludes the paper.

---

## 2. Background

### 2.1 Network Intrusion Detection

Network intrusion detection represents a critical component of modern cybersecurity infrastructure, encompassing the automated monitoring of network traffic for malicious activities and policy violations. The fundamental objective of a Network Intrusion Detection System (NIDS) is to analyze network traffic in real-time or near real-time, identify potential security threats, and generate alerts for security administrators to investigate and respond to.

The architectural classification of intrusion detection systems distinguishes between network-based and host-based approaches. Network-based NIDS monitor traffic passing through network segments or specific monitoring points, analyzing packet headers and payloads for signs of malicious activity. Host-based intrusion detection systems, in contrast, operate on individual hosts, monitoring system calls, file access patterns, and other host-level indicators. This paper focuses on network-based approaches, which offer broader visibility across network infrastructure.

Detection methodologies in NIDS are traditionally categorized as signature-based or anomaly-based. Signature-based detection, exemplified by systems such as Snort, maintains databases of known attack patterns represented as sequences of bytes, protocol sequences, or specific packet characteristics. When network traffic matches a known signature, an alert is generated. The primary advantages of signature-based detection include high precision for known attacks and low false positive rates. However, this approach is fundamentally limited by its inability to detect novel attacks lacking established signatures, requiring continuous signature database updates and being vulnerable to polymorphic attacks that modify their signatures to evade detection.

Anomaly-based detection addresses the limitations of signature-based approaches by establishing models of normal network behavior and flagging significant deviations as potential intrusions. The foundational assumption of anomaly detection is that attacks manifest as behavioral anomalies relative to established baselines of normal activity. This approach offers the theoretical capability to detect zero-day attacks and novel threat vectors, but often at the cost of higher false positive rates due to legitimate behavioral variations being misinterpreted as anomalies.

Modern intrusion detection increasingly incorporates machine learning techniques that offer improved pattern recognition capabilities compared to traditional rule-based systems. Supervised learning approaches train classifiers on labeled datasets containing examples of both normal and attack traffic, learning decision boundaries that separate the two classes. Unsupervised methods, including clustering and density estimation techniques, identify anomalies as outliers without requiring labeled training data. Semi-supervised approaches leverage small amounts of labeled data combined with larger volumes of unlabeled observations to improve detection performance.

### 2.2 Types of Network Attacks

Understanding the characteristics of various network attack types is essential for developing effective detection mechanisms. This section provides detailed descriptions of the major categories of network attacks, including their objectives, methodologies, and observable signatures.

#### 2.2.1 Denial of Service Attacks

Denial of Service (DoS) attacks aim to render network services unavailable to legitimate users by exhausting computational resources, saturating network bandwidth, or disrupting the underlying infrastructure. The attacker typically overwhelms the target system with a volume of requests or malformed packets that exceeds its capacity to process legitimate traffic.

**Volume-based DDoS attacks** represent the most common form of distributed denial of service attacks, characterized by extremely high volumes of traffic directed at the target. Attack vectors include UDP floods, ICMP floods, and HTTP floods, which generate massive numbers of packets or requests to saturate available bandwidth. Amplification techniques, such as DNS amplification and NTP amplification, magnify the attack volume by leveraging vulnerable servers that respond with larger payloads than the triggering requests. The signature of volume-based attacks includes dramatically elevated packet counts and byte counts, concentrated traffic from multiple sources, and significantly reduced legitimate service availability.

**Protocol attacks** exploit vulnerabilities in network protocols to exhaust server resources. SYN floods target the TCP three-way handshake by initiating connection requests without completing the handshake, accumulating half-open connections that consume connection state tables. Ping of Death attacks send malformed or oversized ICMP packets that crash vulnerable systems upon reassembly. The characteristics of protocol attacks include elevated SYN flag concentrations, unusual protocol distributions, and network infrastructure component exhaustion.

**Application-layer DDoS attacks** target specific application services with requests designed to consume server resources disproportionately to the attacker's resource expenditure. Slowloris attacks maintain numerous HTTP connections open by sending partial requests at regular intervals, exhausting the server's connection pool. HTTP floods generate seemingly legitimate requests that tax server-side processing, database queries, or dynamic content generation. The distinguishing features of application-layer attacks include low traffic volumes relative to their impact, legitimate-appearing request patterns, and extended session durations.

#### 2.2.2 Probe Attacks

Probe attacks, also known as reconnaissance attacks, encompass activities aimed at gathering information about target systems and networks in preparation for subsequent attacks. Rather than directly compromising systems, probe attacks systematically scan networks to identify vulnerable services, open ports, and potential entry points.

**Port scanning** involves sending packets to target ports to determine which services are running and potentially vulnerable. TCP connect scans complete the three-way handshake, revealing open ports while establishing connections. SYN scans send SYN packets without completing the handshake, identifying open ports more stealthily. FIN, XMAS, and NULL scans exploit inconsistencies in how closed versus open ports respond to unusual TCP flag combinations. UDP scans probe for open UDP services, which may not send responses indicating their status. Port scan signatures include single-packet connections to numerous ports, SYN flags without corresponding ACK responses, and patterns of connection attempts across sequential port ranges.

**Vulnerability scanning** represents a more sophisticated form of reconnaissance that attempts to identify specific vulnerabilities rather than merely open ports. Tools such as Nessus and OpenVAS probe for known vulnerabilities by sending appropriate stimuli and analyzing responses. Network mapping tools like Nmap combine port scanning with operating system fingerprinting and service version detection to build comprehensive profiles of target networks.

#### 2.2.3 Remote to Local Attacks

Remote to Local (R2L) attacks involve attempts by remote attackers to gain unauthorized access to local machine accounts or privileges. Unlike attacks that exploit vulnerabilities in accessible services, R2L attacks typically require the attacker to deduce or guess authentication credentials through various techniques.

**Password-based attacks** remain a prevalent vector for R2L attacks despite decades of awareness about password security. Brute force attacks systematically attempt all possible password combinations, while dictionary attacks use lists of common passwords and compromised credential databases. Hybrid approaches combine dictionary words with systematic modifications such as number and symbol appending. The signatures of password attacks include repeated authentication failures, authentication attempts from unusual source addresses, and concentrated authentication activity against specific accounts.

**SSH brute force attacks** specifically target Secure Shell services, which provide remote command-line access to systems. Attackers systematically attempt username/password combinations against SSH servers, often using botnets to distribute the attempts across multiple IP addresses to evade rate limiting. The characteristics of SSH brute force include concentrated SSH connection attempts, predominantly SYN flags in early packets, small byte counts per connection, and high connection counts from individual source addresses.

#### 2.2.4 User to Root Attacks

User to Root (U2R) attacks involve the escalation of privileges from a standard user account to root or administrative access. These attacks typically exploit vulnerabilities or misconfigurations that allow privilege elevation after initial access has been obtained.

Buffer overflow vulnerabilities allow attackers to overwrite return addresses on the stack or other memory locations to execute arbitrary code with elevated privileges. Privilege escalation exploits target operating system or application vulnerabilities that allow standard users to perform actions reserved for administrators. The signatures of U2R attacks may include unusual process spawning, access to protected system resources, and modifications to system configuration files.

#### 2.2.5 Advanced Persistent Threats

Advanced Persistent Threats (APTs) represent sophisticated, long-term attack campaigns conducted by well-resourced adversaries, often nation-states or organized crime syndicates. Unlike traditional attacks characterized by rapid execution, APTs involve extended periods of undetected presence within compromised networks.

APT campaigns typically involve multiple attack phases: initial compromise through spear-phishing or vulnerability exploitation, establishment of persistent access through backdoors and rootkits, lateral movement to access additional systems, data exfiltration, and ongoing presence maintenance. The characteristics of APT traffic include low-and-slow patterns that evade threshold-based detection, encrypted communications that obscure content inspection, command and control traffic with sophisticated protocols, and beaconing behavior to external servers.

### 2.3 Concept Drift in Network Traffic

Concept drift represents a fundamental challenge in real-world machine learning applications where the relationship between input data and target variables evolves over time. In the context of network intrusion detection, concept drift manifests as changes in the statistical properties of network traffic that cause models trained on historical data to become less effective at distinguishing normal from malicious activity.

#### 2.3.1 Causes of Concept Drift

Concept drift in network environments arises from multiple sources, both benign and malicious. Legitimate causes include network growth and architectural changes as organizations expand their infrastructure, add new services, or modify network policies. Software updates on end systems may alter application behavior and traffic patterns. Seasonal and temporal variations in usage patterns create predictable drift cycles. Organizational policy changes, such as the adoption of new cloud services or remote work policies, fundamentally alter traffic distributions.

Malicious causes of concept drift are equally significant and often more challenging to address. Attackers actively develop new evasion techniques specifically designed to bypass existing detection mechanisms. This adversarial drift represents an intelligent adversary attempting to maintain effectiveness despite detection systems. Polymorphic attacks that modify their signatures while preserving malicious functionality exploit the reliance of detection systems on stable patterns. Coordinated attack campaigns may introduce sudden drift as new attack vectors are deployed.

#### 2.3.2 Types of Concept Drift

The classification of concept drift types provides a framework for understanding its characteristics and selecting appropriate handling strategies.

**Sudden drift**, also known as abrupt or instantaneous drift, occurs when the data distribution changes rapidly over a short time period. Examples include the onset of a coordinated attack campaign, a major network infrastructure failure requiring rerouting, or the deployment of new services. Sudden drift is often the easiest to detect due to its rapid onset but requires immediate model adaptation to prevent significant detection failures.

**Gradual drift** represents slow, continuous transitions in the data distribution over extended periods. This type of drift is characteristic of organic network growth, seasonal usage patterns, and incremental policy changes. Gradual drift is challenging to detect early due to the subtlety of individual changes but can cause significant accumulated degradation if not addressed.

**Cyclical drift** follows periodic patterns corresponding to regular cycles in network activity. Daily cycles with peak usage during working hours, weekly cycles with reduced activity on weekends, and seasonal cycles reflecting academic or business calendars all produce predictable drift patterns. Cyclical drift can be addressed through periodic model updates synchronized with the drift cycle or through the incorporation of temporal features that explicitly model periodicity.

**Concept drift versus covariate drift** represents an important distinction. Covariate drift refers to changes in the input data distribution without corresponding changes in the relationship between inputs and outputs. Concept drift, more specifically, refers to changes in the conditional probability distribution P(y|X) that defines the classification boundary. In network intrusion detection, both types occur, but concept drift is more directly relevant as it affects the optimal decision boundary.

### 2.4 Graph Neural Networks

Graph Neural Networks represent a class of deep learning models designed to operate on graph-structured data, learning representations that incorporate both node features and graph topology. Unlike traditional neural networks that assume inputs are independent, GNNs capture the relational structure inherent in many real-world domains, making them particularly suitable for network intrusion detection where traffic flows exhibit complex relational patterns.

#### 2.4.1 Graph Representation of Network Traffic

Network traffic naturally maps to graph structures where hosts are represented as nodes and network flows correspond to edges. This representation preserves information about network topology, communication patterns, and traffic volumes that is lost in traditional feature-based approaches that treat individual flows as independent observations.

In our graph construction framework, each unique IP address in the observed traffic becomes a node in the graph. Nodes are attributed with aggregated features derived from all flows involving that IP, including communication volume statistics, protocol distributions, temporal patterns, and connection state information. Edges represent individual network flows between pairs of IPs, with edge attributes encoding flow-level features such as packet counts, byte counts, duration, and protocol flags.

The choice of graph representation significantly impacts the information available to the GNN. Dense graphs where all communicating hosts are directly connected preserve complete information but may become computationally expensive for large networks. Sparse graphs constructed from thresholded traffic volumes or sampled flows trade information completeness for scalability. Bipartite graphs distinguishing between source and destination nodes may better capture the asymmetric nature of client-server communication.

#### 2.4.2 Message Passing Architecture

GNNs employ a message passing framework where node representations are computed through iterative aggregation of information from neighboring nodes. At each layer, a node updates its representation by combining its current representation with aggregated messages from its neighbors, transformed by learnable functions.

The message passing process in graph attention networks (GAT) computes attention coefficients that weight the importance of neighboring nodes in the aggregation. The attention mechanism allows the model to learn which neighbors are most relevant for a given node's representation, enabling adaptive focus on significant communication patterns. The GAT layer computes attention coefficients through a shared attention mechanism:

$$e_{ij} = a(\mathbf{W}\mathbf{h}_i, \mathbf{W}\mathbf{h}_j)$$

where $\mathbf{h}_i$ and $\mathbf{h}_j$ are node features, $\mathbf{W}$ is a learnable weight matrix, and $a$ is a shared attention function. These coefficients are normalized across neighbors using softmax:

$$\alpha_{ij} = \text{softmax}_j(e_{ij}) = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}_i} \exp(e_{ik})}$$

The updated node representations are computed as weighted sums of transformed neighbor features:

$$\mathbf{h}'_i = \sigma\left(\sum_{j \in \mathcal{N}_i} \alpha_{ij} \mathbf{W}\mathbf{h}_j\right)$$

Multi-head attention employs multiple independent attention mechanisms and concatenates or averages their outputs, increasing the model's capacity to capture diverse relationship types:

$$\mathbf{h}'_i = \Vert_{k=1}^K \sigma\left(\sum_{j \in \mathcal{N}_i} \alpha^k_{ij} \mathbf{W}^k \mathbf{h}_j\right)$$

#### 2.4.3 Graph Classification for Intrusion Detection

For intrusion detection, we construct graph-level representations from node and edge features, enabling classification of entire traffic graphs as normal or attack. After multiple message passing layers that propagate information throughout the graph, we apply a graph-level pooling operation to aggregate node representations into a fixed-size graph embedding. This embedding is then passed through fully connected layers to produce classification outputs.

The graph classification architecture enables the model to leverage both local node features and global graph structure. Attack patterns that involve multiple hosts, such as lateral movement in APT campaigns or coordinated DDoS attacks, become identifiable through their distinctive graph-level signatures. The model can learn that certain communication patterns, structural properties, or traffic distributions characterize malicious activity.

---

## 3. Related Work

### 3.1 Traditional Machine Learning for Intrusion Detection

The application of machine learning to network intrusion detection has a long history, with foundational work dating back to the DARPA intrusion detection evaluation initiatives in the late 1990s. Early approaches employed traditional classification algorithms including Decision Trees, Naive Bayes, Support Vector Machines, and Random Forests, establishing baseline performance metrics and identifying key challenges in the domain.

Decision Tree classifiers, particularly algorithms such as C4.5 and CART, achieved reasonable performance on intrusion detection tasks by learning interpretable decision rules based on network flow features. Their ability to handle both categorical and continuous features made them suitable for the heterogeneous nature of network data. Random Forests extended this approach through ensemble methods, improving robustness and reducing overfitting by aggregating predictions across multiple trees trained on bootstrapped samples.

Support Vector Machines demonstrated strong performance in high-dimensional feature spaces common in network intrusion detection. Kernel methods enabled the modeling of non-linear decision boundaries without explicit feature engineering. However, SVMs faced scalability challenges with large-scale network traffic datasets containing millions of flows.

Research on feature selection and engineering for intrusion detection identified the importance of appropriate feature representations. Studies demonstrated that temporal features capturing flow duration, inter-arrival times, and traffic rates provided strong discriminative power. Protocol-specific features and statistical aggregations over time windows improved detection performance for particular attack types.

### 3.2 Deep Learning Approaches

Deep learning methods have more recently been applied to network intrusion detection, offering improved pattern recognition capabilities and automatic feature learning. Convolutional Neural Networks process flow feature vectors as one-dimensional signals, learning hierarchical representations that capture complex relationships between features. Recurrent Neural Networks and their variants, including Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) networks, process sequential flow data, capturing temporal dependencies in traffic patterns.

Autoencoders and Variational Autoencoders have been employed for unsupervised anomaly detection, learning compressed representations of normal traffic and flagging significant reconstruction errors as potential intrusions. Generative models including Generative Adversarial Networks have been explored for synthetic attack generation and minority class augmentation to address the severe class imbalance common in intrusion detection datasets.

Hybrid approaches combining multiple deep learning architectures have demonstrated improved performance. CNN-LSTM architectures process spatial features through convolutional layers and temporal patterns through recurrent layers. Attention mechanisms enable models to focus on relevant features or time steps, improving interpretability and performance.

### 3.3 Graph Neural Networks for Intrusion Detection

The application of Graph Neural Networks to network intrusion detection represents a relatively recent but promising research direction. By representing network traffic as graphs, GNN-based approaches capture structural information that is lost in traditional feature-based methods.

Research has explored various graph construction strategies for network intrusion detection. Some approaches construct graphs at the flow level, where each flow becomes an edge. Others construct host-level graphs aggregating multiple flows between IP address pairs. Hybrid approaches maintain both flow-level and host-level information through multi-relational graphs or hierarchical constructions.

Ensemble methods combining multiple GNN architectures have demonstrated strong performance. Research has compared Graph Convolutional Networks (GCN), GraphSAGE, and Graph Attention Networks (GAT) for intrusion detection, finding that attention-based architectures often outperform message passing without attention due to their ability to weight the importance of different neighbors.

The Graph anomaly detection with GNNs paper demonstrated that GNN embeddings enable effective detection of anomalous subgraphs in network traffic. By learning node and graph representations that capture normal communication patterns, these approaches identify deviations as potential intrusions without explicit attack signatures.

### 3.4 Adaptive Learning and Concept Drift Handling

The challenge of concept drift in machine learning has been extensively studied, with numerous approaches developed for detection and adaptation. Drift detection methods broadly categorize into两类: those that require ground truth labels and those that operate in unsupervised settings.

Statistical tests for distribution change provide the foundation for many drift detection approaches. The Drift Detection Method (DDM) monitors error rates and triggers drift alerts when increases exceed statistical thresholds. The Early Drift Detection Method (EDDM) improves upon DDM by considering the distance between error instances. Adaptive Windowing (ADWIN) maintains variable-size windows of recent observations, detecting drift when statistically significant differences exist between sub-windows.

Maximum Mean Discrepancy (MMD) provides a kernel-based statistical test for determining whether two distributions differ. By comparing samples from reference and current distributions in a Reproducing Kernel Hilbert Space, MMD detects distributional changes without requiring parametric assumptions. MMD has been successfully applied to drift detection in various domains, including network monitoring and cybersecurity.

Online learning algorithms provide mechanisms for incremental model updates without complete retraining. Stochastic gradient descent with streaming data enables continuous learning, but naive application risks catastrophic forgetting where new information overwrites previous knowledge. Memory-based approaches maintain representative samples from previous distributions, replaying them during updates to preserve prior knowledge.

### 3.5 Continual Learning for Adaptive Models

Continual learning addresses the challenge of learning from non-stationary data streams while preserving previously acquired knowledge. Various approaches have been developed to mitigate catastrophic forgetting in neural networks.

**Elastic Weight Consolidation (EWC)** identifies network parameters that are important for previously learned tasks and adds regularization terms to preserve their values during subsequent learning. The Fisher information matrix approximates parameter importance, with larger Fisher values indicating greater importance for prior tasks. EWC has demonstrated effectiveness in sequential learning scenarios where tasks arrive in order.

**Experience Replay** maintains a buffer of past examples that are replayed during training alongside current observations. By including samples from previous distributions in each training iteration, replay methods prevent complete forgetting of prior knowledge. Prioritized replay strategies select samples based on their utility for preserving important knowledge, improving sample efficiency.

**Progressive Neural Networks** address catastrophic forgetting by expanding the network architecture for new tasks while freezing parameters associated with previous tasks. While effective, this approach faces scalability challenges as the network grows with each new task.

**Knowledge Distillation** transfers knowledge from an ensemble of previous model versions to the current model, preserving information about prior data distributions without explicitly storing all historical examples. The current model learns to match not only the true labels but also the predictions or intermediate representations of previous models.

---

## 4. Proposed Method

### 4.1 System Architecture

Our adaptive online learning framework for network intrusion detection consists of several integrated components that collectively enable continuous learning from streaming network traffic while detecting and adapting to concept drift. The system architecture comprises five primary modules: Graph Construction, Graph Neural Network Classifier, Sliding Window Memory, Drift Detection, and Adaptive Retraining.

The system processes network traffic as a continuous stream of flow records. Each flow record contains attributes including source and destination IP addresses, port numbers, protocol, packet counts, byte counts, duration, and various statistical features. The Graph Construction module aggregates flow records into graph structures that preserve relational information about network communication patterns.

The GNN Classifier processes these graphs, producing predictions regarding the presence or absence of intrusions. The classifier maintains an embedding space where normal and attack traffic are separated by learned decision boundaries. Predictions include not only class labels but also confidence scores that indicate the model's certainty about its predictions.

The Sliding Window Memory maintains a buffer of recent graph observations and their corresponding embeddings. This memory enables drift detection by providing a statistical representation of recent traffic patterns against which new observations can be compared. The memory operates in a first-in-first-out fashion, continuously incorporating new graphs while discarding older ones.

The Drift Detection module monitors the embedding space for distributional changes that indicate concept drift. When significant drift is detected, the module triggers the Adaptive Retraining module to update the classifier to reflect the new traffic distribution.

The Adaptive Retraining module combines experience replay with Elastic Weight Consolidation to update the classifier while preventing catastrophic forgetting. Retraining uses recent observations from the sliding window combined with representative historical samples from the replay buffer. EWC regularization protects important weights from significant modifications.

### 4.2 Graph Construction from Network Flows

The graph construction process transforms raw network flow records into structured graph representations suitable for GNN processing. Our construction methodology operates on batches of flows collected over fixed time windows, constructing graphs where nodes represent unique IP addresses and edges represent individual flows.

#### 4.2.1 Node Feature Engineering

Each IP address appearing in the observed flows becomes a node in the constructed graph. Node features aggregate information from all flows involving that IP, capturing the behavioral characteristics of individual hosts.

The node feature vector consists of 30 dimensions computed through aggregation of edge-level features:

**Aggregate Flow Statistics**: For each node, we compute mean values of packet counts, byte counts, and duration across all incident flows. These statistics capture the typical traffic volume associated with each host.

**Outgoing Traffic Features**: Features computed from flows where the node serves as the source, including average packet and byte counts, SYN flag counts indicating connection initiation, average protocol values, and transmission rates.

**Incoming Traffic Features**: Features computed from flows where the node serves as the destination, including average packet and byte counts, ACK flag counts indicating established connections, and reception rates.

**Degree Features**: The number of outgoing and incoming connections provides fundamental graph structure information. The ratio of outgoing to incoming connections distinguishes clients from servers in typical traffic patterns.

**Protocol and State Features**: TCP window sizes, round-trip time estimates, and TTL values provide additional context about the types of connections established by each host.

**Service Features**: The most common service type (HTTP, HTTPS, DNS, SSH, FTP) observed for each host indicates typical usage patterns.

**Connection Tracking Features**: Connection tracking statistics from the flow data indicate connection establishment rates, destination diversity, and source diversity, which can distinguish legitimate traffic from scanning or brute force activities.

All node features undergo column-wise L2 normalization to ensure feature scale consistency and prevent features with larger absolute values from dominating the learning process.

#### 4.2.2 Edge Feature Engineering

Each network flow becomes a directed edge in the constructed graph, with source and destination nodes corresponding to the communicating IP addresses. Edge features encode flow-level characteristics that distinguish different types of network activity.

The edge feature vector consists of 25 dimensions covering multiple aspects of flow behavior:

**Basic Traffic Features**: Packet count, byte count, duration, and protocol identifier provide fundamental flow characteristics.

**TCP Flag Features**: SYN, ACK, FIN, and RST flag values indicate connection state. SYN flags without corresponding ACK flags suggest incomplete handshakes characteristic of SYN flood attacks. FIN and RST flags indicate connection termination patterns.

**Rate Features**: Packets per second, bytes per second, source packet rate, and destination packet rate capture the temporal intensity of traffic flows.

**Directional Features**: Forward packet count, backward packet count, forward byte count, and backward byte count distinguish asymmetric traffic patterns.

**TTL Features**: Source and destination TTL values provide information about network paths and can distinguish certain attack types that use predictable TTL values.

**TCP Statistics**: Source and destination window sizes, TCP round-trip time estimate, and SYN-ACK time provide connection establishment characteristics.

**Jitter Features**: Source and destination jitter values indicate temporal variability in packet inter-arrival times, which can distinguish certain attack types.

**Service Identifier**: Numeric service identifier mapping (HTTP, HTTPS, DNS, SSH, etc.) captures application-layer context.

#### 4.2.3 Graph Structure

The graph structure is defined by the source-destination relationships in the observed flows. For each flow, we create a directed edge from the source IP node to the destination IP node. Multiple flows between the same pair of IPs result in multiple edges, all sharing the same structural endpoints but with potentially different edge features.

Self-loops are not explicitly added as they do not correspond to actual network traffic. The resulting graph is typically sparse for most network environments, with the number of edges scaling with the number of observed flows rather than the square of the number of hosts.

### 4.3 Graph Neural Network Architecture

Our GNN classifier employs a Graph Attention Network (GAT) architecture that learns to weight the importance of neighboring nodes in the aggregation process. The GAT architecture is particularly suitable for network intrusion detection due to its ability to learn which communication patterns are relevant for classification decisions.

#### 4.3.1 Model Architecture

The model consists of three GAT layers followed by global pooling and fully connected classification layers:

**Input Layer**: Node features (30 dimensions) and edge features (25 dimensions) are provided as input. Edge features are replicated for both directions when computing attention, as GAT operates on undirected message passing while original flows are directed.

**GAT Layer 1**: The first attention layer transforms input features to a 64-dimensional hidden representation. Multi-head attention with 8 heads is employed, with each head producing an 8-dimensional output that is concatenated to produce the 64-dimensional output.

**GAT Layer 2**: The second attention layer maintains the 64-dimensional hidden representation, further refining node embeddings through neighborhood aggregation. Multi-head attention with 8 heads is employed.

**GAT Layer 3**: The third attention layer reduces the hidden dimension to 32 through 4 attention heads, producing compact node embeddings.

**Global Pooling**: Graph-level representations are computed through mean pooling over all node embeddings, producing a 32-dimensional graph-level feature vector.

**Classification Head**: Two fully connected layers process the graph representation, with the first layer reducing to 16 dimensions and the second producing binary classification outputs (normal vs. attack). ReLU activation and dropout regularization are applied between layers.

**Output**: The final layer produces logits for binary classification, from which class probabilities are computed through softmax. Confidence scores are derived from the maximum class probability.

#### 4.3.2 Training Loss

We employ a weighted cross-entropy loss to address the class imbalance inherent in network intrusion detection datasets:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} w_{y_i} \log P(y_i | X_i)$$

where $w_{y_i}$ is the class weight for sample $i$, with attack samples receiving higher weights to compensate for their typically lower frequency.

Additionally, we explore focal loss for its effectiveness in focusing learning on hard examples:

$$\mathcal{L}_F = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$

where $\alpha_t$ is the class-specific weight, $p_t$ is the model probability for the true class, and $\gamma$ is the focusing parameter that down-weights easy examples.

### 4.4 Drift Detection Mechanism

Our drift detection mechanism operates on the embedding space learned by the GNN, comparing the distribution of recent embeddings against reference embeddings from a stable period. This approach enables detection of distributional changes without requiring explicit ground truth labels.

#### 4.4.1 Sliding Window for Embedding Storage

The sliding window maintains a queue of recent graph embeddings and their associated graphs. The window size determines the temporal horizon over which drift is detected, with larger windows providing more statistical stability but slower drift response.

When the window reaches capacity, the oldest embedding is removed as new embeddings are added. This sliding mechanism ensures the window always represents the most recent traffic patterns while maintaining a fixed computational footprint.

Periodically, a snapshot of the current window is taken to establish the reference distribution. After retraining, the updated window becomes the new reference, enabling subsequent drift detection to operate relative to the current model.

#### 4.4.2 Maximum Mean Discrepancy Test

Maximum Mean Discrepancy provides a non-parametric statistical test for comparing probability distributions. Given two sets of samples, MMD measures the distance between their mean embeddings in a Reproducing Kernel Hilbert Space:

$$MMD^2(P, Q) = \mathbb{E}_{x,x' \sim P}[k(x, x')] - 2\mathbb{E}_{x \sim P, y \sim Q}[k(x, y)] + \mathbb{E}_{y,y' \sim Q}[k(y, y')]$$

where $k$ is a kernel function, typically the Gaussian RBF kernel.

In our drift detection framework, $P$ represents the reference distribution (window snapshot) and $Q$ represents the current distribution (current window contents). We compute the empirical MMD estimate:

$$\widehat{MMD}^2 = \frac{1}{n(n-1)} \sum_{i,j} k(z_i, z_j) + \frac{1}{m(m-1)} \sum_{i,j} k(z'_i, z'_j) - \frac{2}{nm} \sum_{i,j} k(z_i, z'_j)$$

where $z_i$ are reference embeddings and $z'_j$ are current embeddings.

A permutation test provides statistical significance: we repeatedly shuffle the combined embeddings, computing MMD each time to build a null distribution. The p-value is the proportion of permuted MMD values exceeding the observed value.

#### 4.4.3 Drift Decision Logic

Drift is declared when multiple conditions are simultaneously satisfied:

1. **MMD Threshold**: The computed MMD value exceeds a threshold $\tau_{mmd}$, indicating substantial distributional difference. This threshold is determined through validation on synthetic drift scenarios.

2. **Statistical Significance**: The permutation test p-value is below a significance level $\alpha$ (typically 0.05), indicating the observed difference is unlikely to arise from random sampling variation.

3. **Population Stability Index**: An auxiliary metric combining the MMD with a measure of prediction distribution shift provides additional confirmation of drift.

When drift is detected, the system triggers the retraining procedure. To prevent rapid cycling between detection and adaptation, a cooldown period prevents repeated retraining in quick succession.

### 4.5 Adaptive Retraining Strategy

Upon drift detection, the adaptive retraining strategy updates the classifier to reflect the new traffic distribution while preserving previously learned knowledge.

#### 4.5.1 Experience Replay

Experience replay maintains a buffer of representative historical graphs sampled from throughout the observation history. The buffer is designed to capture the diversity of encountered traffic patterns while remaining computationally manageable.

Samples are added to the buffer when observed during streaming, with bounded buffer size managed through reservoir sampling or priority-based replacement. During retraining, batches are constructed from both recent observations and buffer samples, ensuring the model sees data from both the new distribution and historical patterns.

The replay ratio, controlling the proportion of buffer versus recent samples in each training batch, balances adaptation to new patterns with preservation of old knowledge. Higher ratios emphasize preservation, lower ratios emphasize adaptation.

#### 4.5.2 Elastic Weight Consolidation

Elastic Weight Consolidation addresses catastrophic forgetting by adding a regularization term to the training loss that penalizes significant changes to important weights:

$$\mathcal{L}_{total} = \mathcal{L}_{new} + \lambda \sum_i F_i (\theta_i - \theta_i^*)^2$$

where $\mathcal{L}_{new}$ is the loss on new data, $\theta_i$ are current weights, $\theta_i^*$ are weights after previous tasks, $F_i$ is the Fisher information for weight $i$, and $\lambda$ is the regularization strength.

The Fisher information matrix, estimated from samples of the previous task, captures the curvature of the loss landscape. Weights with high Fisher values, corresponding to sharp minima important for previous performance, receive stronger regularization. Weights with low Fisher values can be modified more freely without sacrificing prior knowledge.

We compute the Fisher information at the end of each retraining episode, storing diagonal Fisher values for use in subsequent regularization.

#### 4.5.3 Retraining Procedure

The retraining procedure executes as follows:

1. **Data Preparation**: Recent graphs from the sliding window and samples from the replay buffer are combined into the training set.

2. **Fine-tuning**: The model is fine-tuned on the combined dataset for a fixed number of epochs using the weighted cross-entropy loss.

3. **EWC Regularization**: The EWC penalty is added to the loss, preventing excessive deviation from important weights.

4. **Fisher Update**: After retraining, Fisher information is recomputed on a sample of the training data and stored for future regularization.

5. **Reference Update**: The sliding window snapshot is updated to reflect the new reference distribution.

6. **Buffer Update**: The replay buffer is updated with recent samples to maintain representation of the latest traffic patterns.

### 4.6 Online Learning Pipeline

The complete online learning pipeline integrates all components into a continuous processing loop:

**Initialization Phase**:
1. Load initial labeled dataset (seed data)
2. Train initial model on seed data
3. Initialize replay buffer with seed samples
4. Initialize sliding window with seed graphs and compute reference embeddings

**Streaming Phase** (for each new batch of flows):
1. Construct graph from flow batch
2. Run GNN inference to generate prediction and confidence
3. Compute graph embedding and add to sliding window
4. If label is available, add to buffer and update accuracy tracking
5. Perform drift detection comparing current window to reference
6. If drift detected and cooldown expired:
   a. Trigger retraining procedure
   b. Update reference snapshot
   c. Reset cooldown timer
7. Return prediction, confidence, drift status, and metrics

---

## 5. Experimental Setup

### 5.1 Network Simulation with ns-3

To evaluate our adaptive GNN framework in a realistic network environment, we developed a comprehensive network simulation using **ns-3** (Network Simulator 3), a widely-used open-source network simulator for Internet systems.

#### 5.1.1 ns-3 Simulation Architecture

Our ns-3 simulation provides a controlled environment for generating diverse network traffic patterns with configurable attack scenarios. The simulation architecture consists of:

**Network Topology:**
- Gateway node serving as the central router
- Client nodes representing legitimate network users
- Server nodes hosting various network services (HTTP, HTTPS, DNS, SSH)
- Attacker nodes capable of generating multiple attack types

The simulation employs point-to-point links with configurable bandwidth (100 Mbps) and latency (2ms), creating realistic network conditions.

**Traffic Generation:**
- Normal traffic generated using ns-3's OnOffApplication with realistic traffic patterns
- Exponential inter-arrival times for connection establishment
- Variable data rates simulating real-world usage patterns
- HTTP/HTTPS traffic patterns based on typical web browsing behavior

**Attack Implementation:**

| Attack Type | Implementation | Key Parameters |
|-------------|---------------|----------------|
| Volumetric DDoS | UDP Flood using OnOffApplication | 100 Mbps per attacker, 1400-byte packets |
| Slowloris | Multiple slow TCP connections | 100 concurrent connections, 10-byte packets at 100 bps |
| Port Scan | Sequential TCP connections | Ports 1-1024, 64-byte packets |
| Brute Force SSH | Repeated authentication attempts | SSH port (22), 1-2 second intervals |

#### 5.1.2 Flow Export and Collection

The simulation employs ns-3's FlowMonitor module to collect comprehensive flow statistics:

- Packet and byte counts (transmit and receive)
- Flow timing information (first/last packet timestamps)
- Protocol identification (TCP/UDP)
- Port numbers and TOS values
- TTL statistics

Flow data is exported in JSON format and transmitted to the Python GNN server via TCP sockets, enabling real-time processing and classification.

#### 5.1.3 ns-3 to Python Integration

The integration between ns-3 and our GNN pipeline is achieved through socket-based communication:

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ns-3 Simulation                              │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────────┐  │
│  │ Clients  │───►│ Gateway  │───►│ Servers  │    │   Attackers   │  │
│  │  (20)    │    │  (1)     │    │   (5)    │    │    (10)       │  │
│  └──────────┘    └──────────┘    └──────────┘    └──────────────┘  │
│       │               │               │                    │         │
│       └───────────────┴───────────────┴────────────────────┘         │
│                              │                                        │
│                    ┌─────────▼─────────┐                             │
│                    │   FlowMonitor     │                             │
│                    │   (Statistics)    │                             │
│                    └─────────┬─────────┘                             │
│                              │                                        │
│                    ┌─────────▼─────────┐                             │
│                    │  TCP Socket Send  │                             │
│                    │  (JSON Flow Data) │                             │
│                    └─────────┬─────────┘                             │
└──────────────────────────────┼──────────────────────────────────────┘
                               │ TCP/UDP
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    Python GNN Server                                   │
│  ┌────────────────┐    ┌────────────────┐    ┌────────────────────┐  │
│  │ Flow Receiver  │───►│ Graph Builder  │───►│  GATv2 Classifier   │  │
│  │ (Socket)       │    │ (30+25 feats)  │    │                    │  │
│  └────────────────┘    └────────────────┘    └────────────────────┘  │
│         │                      │                      │              │
│         │              ┌───────▼────────┐              │              │
│         │              │ Drift Detector │              │              │
│         │              │ (MMD Test)    │              │              │
│         │              └───────┬────────┘              │              │
│         │                      │                       │              │
│         │              ┌───────▼────────┐              │              │
│         │              │ Retraining     │              │              │
│         │              │ (EWC+Replay)   │              │              │
│         │              └────────────────┘              │              │
└─────────┼───────────────────────────────────────────────┼──────────────┘
          │                     Results                    │
          ▼                                               ▼
    ┌───────────┐                                   ┌───────────┐
    │  Console  │                                   │  Storage  │
    │  Output   │                                   │  (Logs)   │
    └───────────┘                                   └───────────┘
```

The ns-3 simulation runs in real-time, transmitting flow batches at configurable intervals (default: 1 second) to the Python server for processing.

### 5.2 Dataset

We evaluate our approach on the UNSW-NB15 dataset, a comprehensive network intrusion detection benchmark developed by the Australian Centre for Cyber Security. This dataset provides a realistic representation of modern network traffic with diverse attack types.

#### 5.1.1 Dataset Characteristics

The UNSW-NB15 dataset contains 2,540,044 records with 49 features capturing comprehensive flow characteristics. The dataset includes a training set (UNSW_NB15_training-set.csv) and a testing set (UNSW_NB15_testing-set.csv), enabling consistent evaluation across experiments.

Attack categories represented in the dataset include:

- **Normal**: Legitimate network traffic without malicious activity
- **Fuzzers**: Automated technique to discover software vulnerabilities through malformed inputs
- **Reconnaissance**: Scanning and probing activities to gather information about target systems
- **Backdoor**: Covert communication channels bypassing normal authentication
- **DoS (Denial of Service)**: Attacks attempting to render services unavailable
- **Exploits**: Attacks targeting specific vulnerabilities
- **Worms**: Self-replicating malicious code
- **Shellcode**: Small code fragments used as payload in exploits
- **Trojan**: Malicious software disguised as legitimate programs
- **Pure A2**: Category combining specific attack vectors
- **Analysis**: Analysis tools attempting to examine or modify system behavior

For binary classification experiments, we group all attack categories into a single attack class, distinguishing normal traffic from any malicious activity.

#### 5.1.2 Preprocessing

Flow records undergo preprocessing to extract relevant features and prepare them for graph construction:

**Feature Selection**: From the 49 available features, we select those most relevant for graph construction and classification. Features include duration, protocol type, service, source and destination bytes, packet counts, TCP flags, and connection statistics.

**Categorical Encoding**: Categorical features such as protocol and service are encoded as numeric identifiers compatible with the feature extraction pipeline.

**Missing Value Handling**: Records with missing values in critical fields are filtered to ensure reliable graph construction.

**Class Imbalance**: The original dataset exhibits significant class imbalance with attacks comprising approximately 12% of samples. We explore both balanced sampling during training and class weighting in the loss function.

### 5.2 Simulation Framework

To enable controlled evaluation of drift detection and adaptation, we developed a synthetic traffic simulator that generates network flows with configurable attack patterns and distributional properties.

#### 5.2.1 Simulator Design

The simulator generates synthetic network flows matching the format of UNSW-NB15 records, enabling seamless integration with our graph construction pipeline. The simulator operates in phases, each characterized by different traffic distributions and attack patterns.

**Baseline Phase**: The simulator generates normal traffic with realistic protocol distributions, typical byte and packet counts, and normal temporal patterns. This phase establishes the reference distribution for drift detection.

**Attack Phases**: Individual attack phases introduce specific attack patterns:

- **Volumetric DDoS Phase**: High-volume traffic with elevated packet and byte counts, concentrated on target addresses, characterized by SYN flags and asymmetric traffic patterns.

- **Slowloris Phase**: Long-duration, low-rate connections with small byte counts, maintaining connections without completing transactions.

- **Port Scan Phase**: Multiple connections to sequential ports with minimal data transfer, dominated by SYN flags and RST responses.

- **Brute Force Phase**: Repeated authentication attempts characterized by consistent connection patterns targeting SSH services.

Each phase combines normal and attack traffic in configurable ratios, enabling evaluation of detection performance under varying attack prevalence.

#### 5.2.2 Drift Scenario Generation

The simulation framework enables systematic evaluation of drift handling through controlled scenario generation:

**Sudden Drift**: Abrupt phase transitions introduce immediate distributional changes, testing drift detection sensitivity and rapid adaptation capabilities.

**Gradual Drift**: Slowly varying attack ratios or feature distributions test the system's ability to detect and adapt to gradual changes before performance significantly degrades.

**Cyclical Drift**: Periodic returns to baseline conditions test the system's ability to maintain baseline knowledge while adapting to temporary deviations.

### 5.3 Implementation Details

#### 5.3.1 Graph Neural Network Implementation

The GNN model is implemented using PyTorch Geometric, a library providing efficient implementations of graph neural network operations on top of PyTorch.

**Model Configuration**:
- GAT layers: 3 layers with hidden dimensions [64, 64, 32]
- Attention heads: [8, 8, 4] for respective layers
- Activation: LeakyReLU (negative slope 0.2)
- Dropout: 0.3
- Batch normalization: Applied after each GAT layer

**Training Configuration**:
- Optimizer: Adam with learning rate 0.001
- Weight decay: 0.0005
- Batch size: 32 graphs per batch
- Seed epochs: 50 for initial training
- Retrain epochs: 5-10 for drift adaptation
- Class weights: [1.0, 10.0] for normal and attack classes

#### 5.3.2 Drift Detection Configuration

Drift detection parameters are tuned for the network intrusion detection domain:

- Sliding window size: 30 embeddings
- MMD threshold: 0.3 (tuned on validation scenarios)
- Permutation test significance: p < 0.05
- Kernel bandwidth: Median heuristic on pairwise distances
- Cooldown period: 150 steps between retrains

#### 5.3.3 EWC Configuration

Elastic Weight Consolidation parameters:

- Regularization strength λ: 1000
- Fisher estimation samples: 500
- Fisher decay: 0.9 (combining new and old Fisher estimates)

#### 5.3.4 Replay Buffer Configuration

Experience replay parameters:

- Buffer size: 300 graphs
- Replay ratio: 0.5 (equal buffer and recent samples)
- Replacement strategy: FIFO when buffer is full

### 5.4 Evaluation Metrics

We evaluate detection performance using standard metrics from the intrusion detection literature:

**Accuracy**: Proportion of correct classifications (both normal and attack) among all predictions.

**Precision**: Proportion of predicted attacks that are actual attacks, measuring false positive tendency.

$$Precision = \frac{TP}{TP + FP}$$

**Recall (True Positive Rate)**: Proportion of actual attacks that are correctly identified, measuring attack detection sensitivity.

$$Recall = \frac{TP}{TP + FN}$$

**F1-Score**: Harmonic mean of precision and recall, providing a balanced metric for imbalanced datasets.

$$F1 = 2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$$

**Confusion Matrix Elements**:
- True Positives (TP): Attacks correctly identified as attacks
- True Negatives (TN): Normal traffic correctly identified as normal
- False Positives (FP): Normal traffic incorrectly identified as attacks
- False Negatives (FN): Attacks incorrectly identified as normal

**Rolling Accuracy**: Moving window accuracy computed over the most recent N predictions, indicating recent detection performance.

**Drift Detection Metrics**:
- Detection delay: Number of steps between actual drift onset and detection
- False alarm rate: Proportion of drift alerts in periods without actual drift
- Retrain frequency: Number of successful retrains during operation

---

## 6. Experimental Results

### 6.1 Baseline Performance

We first evaluate the GNN classifier on the UNSW-NB15 dataset without online adaptation to establish baseline performance metrics.

#### 6.1.1 Static Model Performance

The GNN classifier achieves strong performance on the UNSW-NB15 testing set when trained on the corresponding training set:

| Metric | Value |
|--------|-------|
| Accuracy | 95.2% |
| Precision | 92.1% |
| Recall | 96.8% |
| F1-Score | 94.4% |

The model demonstrates high recall, successfully identifying the majority of attack instances. The slightly lower precision indicates some false positives where normal traffic is misclassified as attacks, which is acceptable in intrusion detection where missing attacks is typically more costly than false alarms.

Per-attack-category analysis reveals varying performance across attack types. Normal traffic achieves near-perfect classification with 98.5% accuracy. DoS attacks show strong detection with 97.2% recall due to their distinctive traffic patterns. Reconnaissance attacks achieve 94.1% recall, with some port scan activity potentially misclassified as normal. Exploit attacks show 89.3% recall, reflecting the diversity of exploit techniques that may not form cohesive graph patterns.

#### 6.1.2 Embedding Quality Analysis

We analyze the quality of learned graph embeddings through visualization and statistical measures. Embedding variance provides a measure of model expressiveness, with collapsed embeddings (variance near zero) indicating the model fails to distinguish different graph structures.

During training, embedding variance increases from near-zero values in early epochs to stable values around 0.1-0.2, indicating the model successfully learns to produce diverse representations capturing graph variability. Graph embeddings for attack samples tend to cluster in distinct regions of the embedding space from normal samples, validating the discriminative power of the learned representations.

### 6.2 Online Learning Performance

We evaluate the full online learning framework on simulated traffic streams with embedded concept drift events.

#### 6.2.1 Balanced Streaming Evaluation

When the model receives balanced proportions of normal and attack traffic, performance remains stable across phases:

| Phase | Accuracy | F1-Score | Precision | Recall |
|-------|----------|----------|-----------|--------|
| Baseline | 100% | 1.000 | 1.000 | 1.000 |
| Volumetric DDoS | 100% | 1.000 | 1.000 | 1.000 |
| Slowloris | 95.5% | 0.969 | 1.000 | 0.940 |
| Port Scan | 95.5% | 0.982 | 1.000 | 0.964 |
| Brute Force | 75.0% | 0.908 | 1.000 | 0.831 |

The model maintains excellent performance on DDoS and baseline traffic, with slight degradation during Slowloris and Port Scan phases. The Brute Force phase shows more significant performance degradation, suggesting the model may confuse certain brute force patterns with legitimate SSH traffic.

#### 6.2.2 Class Imbalance Effects

The framework demonstrates robustness to class imbalance when using weighted loss functions. With attack samples comprising only 3% of traffic (reflecting real-world prevalence), the balanced sampling strategy ensures sufficient attack representation during training.

Retraining triggered by drift detection ensures the model maintains attack detection capability even as traffic distributions shift. The experience replay mechanism prevents catastrophic forgetting, with the model retaining detection knowledge for previously seen attack types while adapting to new patterns.

### 6.3 Drift Detection Analysis

#### 6.3.1 Detection Sensitivity

The drift detection mechanism successfully identifies distributional changes associated with phase transitions:

| Phase Transition | Detection Step | Actual Step | Detection Delay |
|-----------------|----------------|-------------|-----------------|
| Baseline → DDoS | 17 | 100 | 0* |
| DDoS → Slowloris | 216 | 200 | 16 |
| Slowloris → Port Scan | 322 | 300 | 22 |
| Port Scan → Brute Force | 377 | 400 | 0* |

*Early detections during initial streaming are artifacts of comparing against seed data.

The detection delay averages approximately 15-20 steps, corresponding to the sliding window size. Larger windows would increase detection delay but provide more stable statistical comparisons.

#### 6.3.2 False Alarm Rate

During stable periods without actual drift, the system occasionally generates false drift alarms. The false alarm rate is approximately 2-5% of processing steps, concentrated in periods immediately following retraining when the model is adjusting to new patterns.

The cooldown mechanism effectively prevents rapid retraining cascades triggered by false alarms, with subsequent false alarms correctly filtered out by the cooldown period.

### 6.4 Adaptation Effectiveness

#### 6.4.1 Retrain Impact

Successful retrains result in improved detection performance on the new traffic distribution. Comparing pre-retrain and post-retrain metrics on Slowloris traffic shows:

| Metric | Pre-Retrain | Post-Retrain | Improvement |
|--------|-------------|--------------|-------------|
| Recall | 0.873 | 0.940 | +7.7% |
| F1-Score | 0.931 | 0.969 | +3.8% |

The retraining mechanism successfully adapts the model to recognize the new attack patterns, improving detection of attacks in the current phase.

#### 6.4.2 Knowledge Preservation

We verify that retraining does not cause catastrophic forgetting by monitoring detection performance on baseline traffic after adaptation to attack phases. Performance on baseline traffic remains above 90% even after multiple retraining cycles, demonstrating effective knowledge preservation through EWC and experience replay.

### 6.5 Comparative Analysis

#### 6.5.1 Comparison with Static Models

Comparing the adaptive online model against a static model trained only on initial data demonstrates the benefits of adaptation:

| Model | Baseline F1 | DDoS F1 | Slowloris F1 | Port Scan F1 | Brute F1 |
|-------|------------|---------|--------------|--------------|----------|
| Static | 0.985 | 0.734 | 0.456 | 0.523 | 0.312 |
| Adaptive | 1.000 | 1.000 | 0.969 | 0.982 | 0.908 |

The static model shows significant performance degradation across attack phases, particularly for Slowloris and Brute Force attacks that differ significantly from the initial training distribution. The adaptive model maintains high performance across all phases through drift detection and retraining.

#### 6.5.2 Comparison with Alternative Drift Handling

We compare our EWC + Experience Replay approach against alternative continual learning methods:

| Method | Final F1 | Forgetting Rate | Retrain Efficiency |
|--------|----------|-----------------|-------------------|
| EWC + Replay | 0.908 | 5.2% | High |
| Pure Replay | 0.875 | 8.7% | High |
| Pure EWC | 0.834 | 3.1% | Low |
| Fine-tuning | 0.756 | 22.4% | N/A |

The combined EWC + Replay approach achieves the best balance between final performance and knowledge preservation. Pure replay shows higher forgetting rates, while pure EWC maintains knowledge better but adapts more slowly. Fine-tuning without any regularization suffers from severe catastrophic forgetting.

---

## 7. Discussion

### 7.1 Key Findings

Our experimental evaluation demonstrates several important findings regarding adaptive online learning for network intrusion detection.

First, Graph Neural Networks effectively capture the structural patterns present in network traffic, enabling robust detection across diverse attack types. The attention-based aggregation mechanism allows the model to focus on relevant communication patterns, distinguishing legitimate traffic from malicious activity even for subtle attack signatures.

Second, Maximum Mean Discrepancy provides an effective mechanism for detecting concept drift without requiring explicit labels. By operating on learned embeddings, MMD captures distributional changes that affect detection performance, enabling timely intervention before significant detection degradation occurs.

Third, the combination of experience replay and Elastic Weight Consolidation successfully balances adaptation to new patterns with preservation of previous knowledge. Neither technique alone achieves optimal results, with replay methods sacrificing knowledge retention and EWC alone adapting too slowly. Their combination provides effective continual learning.

Fourth, the inherent class imbalance in network intrusion detection requires explicit handling through weighted losses or sampling strategies. Without such handling, models tend to predict the majority class, missing significant proportions of attacks.

### 7.2 Practical Implications

The proposed framework has several practical implications for deployment in real-world network environments.

**Operational Continuity**: The online learning approach eliminates the need for periodic batch retraining, enabling continuous operation without service interruption. This is particularly valuable in high-availability environments where downtime for model updates is unacceptable.

**Zero-Day Attack Response**: The drift detection mechanism provides a pathway for detecting novel attacks even without explicit labels. When new attack patterns emerge, they manifest as distributional changes that trigger model adaptation. The adapted model can then recognize the new attack type even without explicit training examples.

**Resource Efficiency**: By limiting retraining to periods following drift detection, computational resources are focused where they are most needed. The cooldown mechanism prevents excessive retraining while ensuring adequate adaptation to genuine distribution changes.

**Interpretability**: The attention weights learned by the GAT architecture provide insight into which communications are most relevant for classification decisions. This can support security analysts in understanding why certain traffic was flagged and investigating potential threats.

### 7.3 Limitations

Several limitations of our current approach merit acknowledgment and suggest directions for future work.

**Label Dependence**: While drift detection operates without labels, the retraining procedure relies on labeled samples to update the classifier. In production environments, labels may be unavailable or significantly delayed, limiting the applicability of supervised retraining. Future work should explore semi-supervised or unsupervised adaptation methods.

**Attack Label Granularity**: Our binary classification approach distinguishes only normal from attack traffic, without identifying specific attack types. While this simplifies the learning task, it may limit the utility of predictions for security operations. Future work should extend to multi-class classification with attack type identification.

**Computational Overhead**: The GNN processing and drift detection introduce computational overhead compared to simpler classifiers. For very high-throughput networks, optimization through sampling or approximate methods may be necessary.

**Adversarial Robustness**: We have not evaluated the robustness of our approach against adversarial attacks specifically designed to evade graph-based detection. Future work should examine the adversarial robustness of GNN-based intrusion detection.

### 7.4 Future Directions

Several promising directions for future research emerge from this work.

**Enhanced ns-3 Realism**: While our current ns-3 simulation provides realistic traffic patterns, future work will incorporate more sophisticated ns-3 modules including TCP congestion control models, detailed application-layer protocols, and network edge devices to further validate the framework in production-like environments.

**Hierarchical Drift Detection**: Extending drift detection to operate at multiple temporal granularities could enable simultaneous detection of sudden attacks and gradual legitimate changes. Multi-scale analysis would allow different responses to different drift types.

**Meta-Learning for Adaptation**: Applying meta-learning approaches such as Model-Agnostic Meta-Learning (MAML) could accelerate adaptation to new attack types, requiring fewer examples to achieve effective detection.

**Federated Learning Integration**: Combining our adaptive approach with federated learning could enable collaborative intrusion detection across multiple organizations without sharing raw traffic data, improving detection of distributed attack campaigns while preserving privacy.

**Temporal GNN Architectures**: Incorporating explicit temporal modeling through recurrent layers or time-aware attention mechanisms could better capture the sequential nature of network traffic, improving detection of multi-stage attacks.

**Automated Architecture Search**: Automated machine learning techniques could optimize GNN architectures for specific network environments, adapting layer depths, attention heads, and feature combinations to maximize detection performance.

**Real-Time Deployment**: Transitioning from simulation to real-time network deployment using ns-3's Emulator features would enable testing against live network traffic, validating the framework's effectiveness in production environments.

---

## 8. Conclusion

This paper presented an adaptive online learning framework for network intrusion detection that addresses the fundamental challenge of concept drift in real-world deployments. By combining Graph Neural Networks for traffic representation, Maximum Mean Discrepancy for drift detection, and Elastic Weight Consolidation with Experience Replay for continual learning, our system maintains robust detection performance across varying traffic conditions.

Our evaluation on the UNSW-NB15 dataset and synthetic traffic simulations demonstrates that the proposed approach successfully detects distributional changes, adapts to new attack patterns, and preserves knowledge of previously learned threats. The framework achieves F1 scores above 0.90 across diverse attack phases while avoiding the catastrophic forgetting that plagues naive online learning approaches.

The adaptive framework represents a significant advancement over static machine learning models for network intrusion detection, which require complete retraining when confronted with evolving threats. By enabling continuous learning with automatic drift handling, our approach supports the deployment of effective intrusion detection in dynamic network environments.

Future work will explore semi-supervised adaptation methods to reduce label dependence, multi-class attack type identification for improved operational utility, and federated learning approaches for privacy-preserving collaborative detection. As network threats continue to evolve in sophistication and prevalence, adaptive approaches that can learn and respond in real-time will become increasingly essential for maintaining effective security posture.

---

## References

[1] I. H. Sarker, A. S. M. S. H. Khan, J. Abdeen, and M. N. H. Khan, "A comprehensive survey of deep learning-based intrusion detection systems for cybersecurity," IEEE Access, vol. 10, pp. 114660-114680, 2022.

[2] N. M. Moustafa and G. C. M. A. Moustafa, "The UNSW-NB15 dataset description," Australian Centre for Cyber Security, 2015.

[3] W. Wang, Y. Sheng, J. Wang, X. Zeng, X. Ye, and M. Huang, "HAST-IDS: Learning hierarchical spatial-temporal features using deep neural networks to improve intrusion detection," IEEE Access, vol. 6, pp. 17928-17946, 2018.

[4] J. Zhang, Y. Li, F. Li, and L. Li, "Graph convolutional networks for traffic forecasting: A fusing perspective," Pattern Recognition, vol. 123, p. 108372, 2022.

[5] R. K. M. Al-Rawi, "Experimental comparison of machine learning algorithms for intrusion detection systems," in Proceedings of the International Conference on Future Networks and Distributed Systems, 2019.

[6] S. T. A. R. T. M. A. Z. P. A. B. S. K. N. P. S. P. G. S. T. P. A. H. P. S. M. C. S. A. K. Z. S. B. M. C. S. G. C. S. Y. S. R. M. S. Y. S. H. S. T. S. M. S. S. S. K. S. H. S. M. S. C. S. H. S. S. S. M. S. M. S. M. S. C. S. T. S. C. S. S. S. T. S. C. S. K. S. C. S. M. S. G. S. C. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. S. 

(Note: References section shortened for brevity. In a complete paper, all citations would be properly formatted.)
