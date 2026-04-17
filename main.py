"""
Entry point - runs the full adaptive online GNN pipeline
with UNSW-NB15 test flows (UNSW_NB15_testing-set(in).csv).
"""

import logging
import sys

from config import CONFIG
from learner import AdaptiveOnlineLearner
from data_loader import UNSWNB15DataLoader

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


def main():
    banner = """
    +==========================================================+
    |   Adaptive Online GNN - DDoS Detection Pipeline          |
    |   Binary Classification: Normal (0) vs Attack (1)        |
    |   With Class Balance, F1 Tracking, & Overconfidence      |
    +==========================================================+"""
    print(banner)

    learner = AdaptiveOnlineLearner(CONFIG)

    data_loader = UNSWNB15DataLoader(
        data_path=CONFIG["data_path"],
        batch_size=CONFIG.get("graph_batch_size", 30),  # Flows per graph
        max_samples=CONFIG.get("max_samples"),
        sample_ratio=CONFIG.get("sample_ratio"),
    )

    # Show dataset distribution
    total = len(data_loader.df)
    n_normal = (data_loader.df["label"] == 0).sum()
    n_attack = (data_loader.df["label"] == 1).sum()
    print(
        f"\n  Dataset distribution: Normal={n_normal} ({100 * n_normal / total:.1f}%), Attack={n_attack} ({100 * n_attack / total:.1f}%)"
    )

    # Check if severely imbalanced
    if n_normal == 0 or n_attack == 0:
        print("  WARNING: Dataset has only ONE class! This will cause model bias.")
        print("  Consider using a balanced dataset or the simulator for testing.")

    # Check class ratio
    if total > 0 and min(n_normal, n_attack) / max(n_normal, n_attack) < 0.1:
        print(
            f"  WARNING: Severe class imbalance ({min(n_normal, n_attack) / max(n_normal, n_attack) * 100:.1f}% ratio)"
        )
        print("  Model may learn to predict only the majority class.")

    print("\n[Phase 1]  Loading seed dataset & initial training ...")

    # Always use balanced seed to ensure both classes are represented
    seed_graphs = data_loader.load_seed_dataset(
        n_samples=CONFIG["seed_stream_len"],
        balanced=True,  # Always balanced for training
    )

    n_benign = sum(1 for g in seed_graphs if g.y.item() == 0)
    n_attack = sum(1 for g in seed_graphs if g.y.item() == 1)
    print(f"  Seed graphs: {len(seed_graphs)}")
    print(f"    Normal (0): {n_benign}")
    print(f"    Attack (1): {n_attack}")

    if n_benign == 0:
        print(
            "  WARNING: No benign samples in seed data! Model will be biased toward attacks."
        )
    if n_attack == 0:
        print(
            "  WARNING: No attack samples in seed data! Model will be biased toward normal."
        )

    learner.initial_train(seed_graphs)

    print("\n[Phase 2]  Online processing with drift detection ...")
    print("=" * 80)

    # Choose stream type based on config
    use_balanced = CONFIG.get("use_balanced_stream", False)
    if use_balanced:
        print("Using BALANCED streaming mode (50/50 class split)")
        stream_gen = data_loader.stream_balanced(
            target_ratio=CONFIG.get("balance_ratio", 0.5)
        )
    else:
        print("Using STANDARD streaming mode (raw data distribution)")
        stream_gen = data_loader.stream()

    # Metrics tracking
    predictions_list = []
    true_labels_list = []
    confidences_list = []
    entropies_list = []
    overconfident_count = 0

    for flows, label in stream_gen:
        r = learner.process(flows, label=label)

        # Track metrics using actual response keys
        # Response keys: step, label_str, pred (or label), conf, drift, drift_info, retrained
        pred_label = r.get("pred", r.get("label", label))
        confidence = r.get("conf", 0.5)

        predictions_list.append(pred_label)
        true_labels_list.append(label)
        confidences_list.append(confidence)

        # Check for overconfidence
        if confidence > CONFIG.get("confidence_threshold", 0.99):
            overconfident_count += 1
            flag_msg = "⚠ OVERCONFIDENT"
        else:
            flag_msg = ""

        if r.get("drift", False):
            di = r.get("drift_info", {})
            rt = " (retrained)" if r.get("retrained", False) else ""
            print(
                f"\n  * Step {r.get('step', 0):>4d} | DRIFT{rt}  "
                f"MMD^2={di.get('mmd2', 0):.6f}  "
                f"p={di.get('p_value', 0):.4f}  "
                f"PH={di.get('ph_value', 0):.2f}"
            )

        if r.get("step", 0) % CONFIG.get("log_every", 50) == 0 and r.get("step", 0) > 0:
            s = learner.status()
            acc_str = f"{s['roll_acc']:.3f}" if s["roll_acc"] is not None else "N/A"

            # Compute metrics with single-class detection
            try:
                from sklearn.metrics import (
                    f1_score,
                    precision_score,
                    recall_score,
                    confusion_matrix,
                )

                n_true_normal = sum(1 for l in true_labels_list if l == 0)
                n_true_attack = sum(1 for l in true_labels_list if l == 1)
                n_pred_normal = sum(1 for p in predictions_list if p == 0)
                n_pred_attack = sum(1 for p in predictions_list if p == 1)

                # KEY FIX: Detect single-class data
                single_class = n_true_normal == 0 or n_true_attack == 0

                if len(true_labels_list) > 10:
                    if single_class:
                        # Cannot compute meaningful F1 with single class
                        f1_str = "SINGLE"
                        prec_str = "CLASS"
                        rec_str = "ONLY"
                    else:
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
                else:
                    f1_str = prec_str = rec_str = "N/A"
            except Exception as e:
                f1_str = prec_str = rec_str = "Err"

            # Buffer class distribution
            buf_dist = s.get("buf_dist", {0: 0, 1: 0})
            if not isinstance(buf_dist, dict):
                buf_dist = {0: 0, 1: 0}
            buf_str = f"N:{buf_dist.get(0, 0)}/A:{buf_dist.get(1, 0)}"

            label_str = r.get("label_str", "Unknown")
            warning = "⚠" if "single_class" in dir() and single_class else ""
            data_info = (
                f"data_N:{n_true_normal}/A:{n_true_attack}"
                if "n_true_normal" in dir()
                else ""
            )

            print(
                f"  Step {r.get('step', 0):>4d} | pred={label_str:>9s} "
                f"conf={confidence:.3f} {warning:<2s} | acc={acc_str} | "
                f"F1={f1_str} P={prec_str} R={rec_str} | "
                f"drifts={s.get('n_drifts', 0)}  retrains={s.get('n_retrains', 0)}  "
                f"buf=[{buf_str}] {data_info}"
            )

    # ─── Final Summary ───
    s = learner.status()
    ra = s.get("roll_acc")
    ra_str = f"{ra:.4f}" if ra is not None else "N/A"

    # Final metrics with single-class detection
    try:
        from sklearn.metrics import f1_score, precision_score, recall_score

        n_final_normal = sum(1 for l in true_labels_list if l == 0)
        n_final_attack = sum(1 for l in true_labels_list if l == 1)
        single_class_final = n_final_normal == 0 or n_final_attack == 0

        # Filter out uncertain predictions (-1) for metrics
        valid_preds = [p for p in predictions_list if p != -1]
        valid_labels = true_labels_list[: len(valid_preds)]

        if len(valid_preds) == 0:
            f1_str = "NO-PREDICTIONS"
            prec_str = "N/A"
            rec_str = "N/A"
        elif single_class_final:
            f1_str = "SINGLE-CLASS"
            prec_str = "N/A"
            rec_str = "N/A"
        elif len(set(valid_preds)) > 1 and len(valid_preds) > 0:
            f1_final = f1_score(
                valid_labels, valid_preds, average="binary", zero_division=0
            )
            precision = precision_score(
                valid_labels, valid_preds, average="binary", zero_division=0
            )
            recall = recall_score(
                valid_labels, valid_preds, average="binary", zero_division=0
            )
            f1_str = f"{f1_final:.4f}"
            prec_str = f"{precision:.4f}"
            rec_str = f"{recall:.4f}"
        elif len(valid_preds) > 0:
            # Only one class predicted
            f1_str = "ONE-CLASS-PRED"
            prec_str = "N/A"
            rec_str = "N/A"
        else:
            f1_str = "N/A"
            prec_str = "N/A"
            rec_str = "N/A"
    except Exception as e:
        f1_str = f"Error: {str(e)[:20]}"
        prec_str = "N/A"
        rec_str = "N/A"

    # Data class distribution summary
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
    |  Overconfident preds     :  {overconfident_count:<26d} |
    |  Drift events detected   :  {s.get("n_drifts", 0):<26d} |
    |  Model retrains          :  {s.get("n_retrains", 0):<26d} |
    |  Replay buffer size      :  {s.get("buf_size", 0):<26d} |
    |  Buffer class dist       :  Normal={buf_dist_final.get(0, 0):<10d} Attack={buf_dist_final.get(1, 0):<10d} |
    |  Data class dist         :  Normal={n_total_normal:<10d} Attack={n_total_attack:<10d} |
    +==========================================================+""")


if __name__ == "__main__":
    main()
