"""
Entry point - runs the adaptive online GNN pipeline
with S3 Network Traffic Simulator for concept drift testing.
"""

import logging
import sys

from config import CONFIG
from learner import AdaptiveOnlineLearner
from simulator import S3Simulator
from graph_builder import build_graph

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def generate_balanced_seed(
    simulator: S3Simulator, n_samples: int, n_steps: int = 100
) -> list:
    """Generate balanced seed graphs from the simulator."""
    graphs = []
    phase0_count = 0
    phase1_count = 0
    target_per_class = n_samples // 2

    stream = simulator.stream(n_steps=n_steps)
    for flows, label in stream:
        if label == 0 and phase0_count < target_per_class:
            graph = build_graph(flows, label=0)
            graphs.append(graph)
            phase0_count += 1
        elif label == 1 and phase1_count < target_per_class:
            graph = build_graph(flows, label=1)
            graphs.append(graph)
            phase1_count += 1

        if phase0_count >= target_per_class and phase1_count >= target_per_class:
            break

    return graphs


def main():
    banner = """
    +==========================================================+
    |   Adaptive Online GNN - S3 Simulator Pipeline            |
    |   Binary Classification: Normal (0) vs Attack (1)       |
    |   Testing Concept Drift Detection with 5 Attack Phases  |
    +==========================================================+"""
    print(banner)

    learner = AdaptiveOnlineLearner(CONFIG)
    simulator = S3Simulator(seed=CONFIG.get("seed", 42))

    print("\n[Phase 1]  Generating balanced seed dataset ...")
    seed_graphs = generate_balanced_seed(
        simulator,
        n_samples=CONFIG["seed_stream_len"],
        n_steps=200,
    )

    n_benign = sum(1 for g in seed_graphs if g.y.item() == 0)
    n_attack = sum(1 for g in seed_graphs if g.y.item() == 1)
    print(f"  Seed graphs: {len(seed_graphs)}")
    print(f"    Normal (0): {n_benign}")
    print(f"    Attack (1): {n_attack}")

    if n_benign == 0:
        print("  WARNING: No benign samples in seed data!")
    if n_attack == 0:
        print("  WARNING: No attack samples in seed data!")

    learner.initial_train(seed_graphs)

    print("\n[Phase 2]  Online processing with S3 Simulator ...")
    print("=" * 80)
    print("Attack Phases:")
    print("  - Steps 0-99:   Baseline (Normal only)")
    print("  - Steps 100-199: Volumetric DDoS")
    print("  - Steps 200-299: Slowloris")
    print("  - Steps 300-399: Port Scan")
    print("  - Steps 400-499: Brute Force SSH")
    print("=" * 80)

    stream = simulator.stream(n_steps=500)

    predictions_list = []
    true_labels_list = []
    confidences_list = []
    phase_changes = []

    for flows, label in stream:
        r = learner.process(flows, label=label)

        pred_label = r.get("pred", r.get("label", label))
        confidence = r.get("conf", 0.5)

        predictions_list.append(pred_label)
        true_labels_list.append(label)
        confidences_list.append(confidence)

        if r.get("drift", False):
            di = r.get("drift_info", {})
            rt = " (retrained)" if r.get("retrained", False) else ""
            print(
                f"\n  *** Step {r.get('step', 0):>4d} | DRIFT{rt}  "
                f"MMD^2={di.get('mmd2', 0):.6f}  "
                f"p={di.get('p_value', 0):.4f}  "
                f"PH={di.get('ph_value', 0):.2f} ***"
            )

        if r.get("step", 0) % CONFIG.get("log_every", 50) == 0 and r.get("step", 0) > 0:
            s = learner.status()
            acc_str = f"{s['roll_acc']:.3f}" if s["roll_acc"] is not None else "N/A"

            try:
                from sklearn.metrics import f1_score, precision_score, recall_score

                f1 = f1_score(
                    true_labels_list,
                    predictions_list,
                    average="binary",
                    zero_division=0,
                )
                prec = precision_score(
                    true_labels_list,
                    predictions_list,
                    average="binary",
                    zero_division=0,
                )
                rec = recall_score(
                    true_labels_list,
                    predictions_list,
                    average="binary",
                    zero_division=0,
                )
                f1_str = f"{f1:.3f}"
                prec_str = f"{prec:.3f}"
                rec_str = f"{rec:.3f}"
            except:
                f1_str = prec_str = rec_str = "Err"

            buf_dist = s.get("buf_dist", {0: 0, 1: 0})
            if not isinstance(buf_dist, dict):
                buf_dist = {0: 0, 1: 0}
            buf_str = f"N:{buf_dist.get(0, 0)}/A:{buf_dist.get(1, 0)}"

            label_str = r.get("label_str", "Unknown")

            print(
                f"  Step {r.get('step', 0):>4d} | pred={label_str:>9s} "
                f"conf={confidence:.3f} | acc={acc_str} | "
                f"F1={f1_str} P={prec_str} R={rec_str} | "
                f"drifts={s.get('n_drifts', 0)}  retrains={s.get('n_retrains', 0)}  "
                f"buf=[{buf_str}]"
            )

    s = learner.status()
    ra = s.get("roll_acc")
    ra_str = f"{ra:.4f}" if ra is not None else "N/A"

    try:
        from sklearn.metrics import (
            f1_score,
            precision_score,
            recall_score,
            confusion_matrix,
        )

        f1_final = f1_score(
            true_labels_list, predictions_list, average="binary", zero_division=0
        )
        precision = precision_score(
            true_labels_list, predictions_list, average="binary", zero_division=0
        )
        recall = recall_score(
            true_labels_list, predictions_list, average="binary", zero_division=0
        )
        f1_str = f"{f1_final:.4f}"
        prec_str = f"{precision:.4f}"
        rec_str = f"{recall:.4f}"

        cm = confusion_matrix(true_labels_list, predictions_list)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    except Exception as e:
        f1_str = prec_str = rec_str = "Err"
        tn, fp, fn, tp = 0, 0, 0, 0

    n_total_normal = sum(1 for l in true_labels_list if l == 0)
    n_total_attack = sum(1 for l in true_labels_list if l == 1)

    buf_dist_final = s.get("buf_dist", {0: 0, 1: 0})
    if not isinstance(buf_dist_final, dict):
        buf_dist_final = {0: 0, 1: 0}

    print(f"""
    +==========================================================+
    |                    FINAL SUMMARY                         |
    +==========================================================+
    |  Total graphs processed  :  {s.get("step", 0):<26d} |
    |  Rolling accuracy (200)  :  {ra_str:<26s} |
    |  F1 Score (binary)       :  {f1_str:<26s} |
    |  Precision               :  {prec_str:<26s} |
    |  Recall                  :  {rec_str:<26s} |
    |  Confusion Matrix        :  TN={tn:<6d} FP={fp:<6d} |
    |                          :  FN={fn:<6d} TP={tp:<6d} |
    |  Drift events detected   :  {s.get("n_drifts", 0):<26d} |
    |  Model retrains          :  {s.get("n_retrains", 0):<26d} |
    |  Replay buffer size      :  {s.get("buf_size", 0):<26d} |
    |  Buffer class dist       :  Normal={buf_dist_final.get(0, 0):<10d} Attack={buf_dist_final.get(1, 0):<10d} |
    |  Data class dist         :  Normal={n_total_normal:<10d} Attack={n_total_attack:<10d} |
    +==========================================================+""")


if __name__ == "__main__":
    main()
