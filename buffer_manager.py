"""
buffer_manager.py
Replay buffer with enforced class balance: max 150 samples per class.
"""

import logging
from typing import Dict, List, Tuple
from collections import defaultdict

logger = logging.getLogger("AdaptiveGNN.BufferManager")


class BalancedReplayBuffer:
    """
    Maintains a balanced replay buffer: max 150 samples per class (0=Normal, 1=Attack).
    
    Properties:
    - Each class capped at MAX_PER_CLASS samples
    - Total capacity: 2 * MAX_PER_CLASS = 300
    - FIFO eviction per class when full
    """
    
    MAX_PER_CLASS = 150
    
    def __init__(self, capacity: int = 300):
        """
        Args:
            capacity: Total buffer capacity (should be 2 * MAX_PER_CLASS)
        """
        self.capacity = capacity
        self.buffer = {0: [], 1: []}  # Separate queues per class
        self.class_counts = {0: 0, 1: 0}
        
        logger.info(
            f"Initialized BalancedReplayBuffer: capacity={capacity}, "
            f"max_per_class={self.MAX_PER_CLASS}"
        )
    
    def add(self, sample: any, label: int) -> Tuple[bool, str]:
        """
        Add a sample to the buffer if class hasn't reached MAX_PER_CLASS.
        
        Args:
            sample: Data sample (graph, flow dict, etc.)
            label: Class label (0=Normal, 1=Attack)
        
        Returns:
            (added: bool, message: str)
            - added=True if sample was added
            - added=False if class is full
        """
        if label not in [0, 1]:
            return False, f"Invalid label: {label}. Must be 0 (Normal) or 1 (Attack)."
        
        if self.class_counts[label] >= self.MAX_PER_CLASS:
            return (
                False,
                f"Class {label} buffer full ({self.class_counts[label]}/{self.MAX_PER_CLASS})"
            )
        
        self.buffer[label].append(sample)
        self.class_counts[label] += 1
        
        return True, f"Added to buffer. Class {label}: {self.class_counts[label]}/{self.MAX_PER_CLASS}"
    
    def add_with_fifo_eviction(self, sample: any, label: int) -> Dict:
        """
        Add sample with FIFO eviction if class is full.
        Always succeeds; evicts oldest sample if necessary.
        
        Args:
            sample: Data sample
            label: Class label (0=Normal, 1=Attack)
        
        Returns:
            {
                'added': bool,
                'evicted': bool,
                'evicted_label': int or None,
                'message': str
            }
        """
        if label not in [0, 1]:
            return {
                'added': False,
                'evicted': False,
                'evicted_label': None,
                'message': f"Invalid label: {label}"
            }
        
        evicted = False
        evicted_label = None
        
        # Check if class is full
        if self.class_counts[label] >= self.MAX_PER_CLASS:
            # FIFO eviction
            old_sample = self.buffer[label].pop(0)
            evicted = True
            evicted_label = label
            self.class_counts[label] -= 1
        
        # Add new sample
        self.buffer[label].append(sample)
        self.class_counts[label] += 1
        
        return {
            'added': True,
            'evicted': evicted,
            'evicted_label': evicted_label,
            'message': (
                f"Added class {label}. "
                f"Evicted: {evicted}. "
                f"Distribution: Normal={self.class_counts[0]}, Attack={self.class_counts[1]}"
            )
        }
    
    def sample_balanced(self, n_per_class: int) -> Tuple[List, List]:
        """
        Sample balanced batches: n_per_class from each class.
        
        Args:
            n_per_class: Number of samples per class
        
        Returns:
            (samples, labels) where len(samples) == 2 * n_per_class
        """
        samples = []
        labels = []
        
        for label in [0, 1]:
            n_available = min(len(self.buffer[label]), n_per_class)
            if n_available > 0:
                batch = self.buffer[label][:n_available]
                samples.extend(batch)
                labels.extend([label] * n_available)
        
        return samples, labels
    
    def get_distribution(self) -> Dict[int, int]:
        """Return current class distribution."""
        return self.class_counts.copy()
    
    def size(self) -> int:
        """Return total samples in buffer."""
        return sum(self.class_counts.values())
    
    def is_full(self) -> bool:
        """Check if both classes are at MAX_PER_CLASS."""
        return (
            self.class_counts[0] >= self.MAX_PER_CLASS and
            self.class_counts[1] >= self.MAX_PER_CLASS
        )
    
    def clear(self):
        """Clear entire buffer."""
        self.buffer = {0: [], 1: []}
        self.class_counts = {0: 0, 1: 0}
        logger.info("Buffer cleared.")
    
    def __repr__(self) -> str:
        return (
            f"BalancedReplayBuffer("
            f"Normal={self.class_counts[0]}/{self.MAX_PER_CLASS}, "
            f"Attack={self.class_counts[1]}/{self.MAX_PER_CLASS})"
        )


class OverconfidenceDetector:
    """
    Detects overconfident predictions using entropy and confidence thresholds.
    
    Logic:
    - Flag if confidence > confidence_threshold (default 0.99)
    - Flag if entropy < entropy_threshold (default 0.1)
    - Low entropy + high confidence = overconfident = unreliable
    """
    
    def __init__(self, conf_threshold: float = 0.99, entropy_threshold: float = 0.1):
        """
        Args:
            conf_threshold: Confidence above this is flagged as overconfident
            entropy_threshold: Entropy below this is flagged as overconfident
        """
        self.conf_threshold = conf_threshold
        self.entropy_threshold = entropy_threshold
        self.overconfident_count = 0
        self.total_predictions = 0
        
        logger.info(
            f"Initialized OverconfidenceDetector: "
            f"conf_threshold={conf_threshold}, entropy_threshold={entropy_threshold}"
        )
    
    def check(self, confidence: float, entropy: float) -> Dict:
        """
        Check if prediction is overconfident.
        
        Args:
            confidence: Max softmax probability (0-1)
            entropy: Shannon entropy of softmax distribution
        
        Returns:
            {
                'is_overconfident': bool,
                'reason': str,
                'confidence': float,
                'entropy': float
            }
        """
        self.total_predictions += 1
        is_overconfident = False
        reason = "Normal"
        
        if confidence > self.conf_threshold:
            is_overconfident = True
            reason = f"Confidence too high ({confidence:.4f} > {self.conf_threshold})"
        elif entropy < self.entropy_threshold:
            is_overconfident = True
            reason = f"Entropy too low ({entropy:.4f} < {self.entropy_threshold})"
        
        if is_overconfident:
            self.overconfident_count += 1
        
        return {
            'is_overconfident': is_overconfident,
            'reason': reason,
            'confidence': confidence,
            'entropy': entropy
        }
    
    def get_stats(self) -> Dict:
        """Return overconfidence statistics."""
        pct = (
            100 * self.overconfident_count / self.total_predictions
            if self.total_predictions > 0
            else 0
        )
        return {
            'total_predictions': self.total_predictions,
            'overconfident_count': self.overconfident_count,
            'overconfident_percentage': pct
        }
    
    def __repr__(self) -> str:
        stats = self.get_stats()
        return (
            f"OverconfidenceDetector("
            f"overconfident={stats['overconfident_count']}/{stats['total_predictions']}, "
            f"{stats['overconfident_percentage']:.1f}%)"
        )