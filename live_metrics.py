"""Live evaluation demo: loads the SAVED models and measures them on data they never trained on.

Show this to the examiner. Nothing is hard-coded: every number below is computed
in front of you from the saved models and the held-out test split.

Run from the project folder (with the virtual environment active)::

    python live_metrics.py                 # all four models on the test split
    python live_metrics.py --per-patient   # also list every test patient: true vs predicted
    python live_metrics.py --per-class     # per-disease precision / recall / F1 for the MLP
    python live_metrics.py --robustness    # SAVED official robustness results (from reports/)
    python live_metrics.py --recompute     # re-run the official robustness evaluation, then show it
    python live_metrics.py --stress        # quick live noisy-input test (fresh random run)
    python live_metrics.py --plot          # save the confusion matrix picture
    python live_metrics.py --missing-demo  # remove one patient's symptoms step by step, live
    python live_metrics.py --missing-demo --patient 7   # choose which test patient
    python live_metrics.py --split val     # use the validation split instead
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so "src" imports work from here

from sklearn.metrics import (  # noqa: E402
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score,
)

from src import config  # noqa: E402
from src.calibration import expected_calibration_error  # noqa: E402
from src.evaluate import per_class_auc, plot_confusion, top_k_accuracy  # noqa: E402
from src.models import BASELINE_LABELS, BASELINE_NAMES, load_mlp, mlp_logits, softmax  # noqa: E402
from src.preprocess import load_split, load_vocab, remove_fraction  # noqa: E402
from src.train_baselines import BASELINE_DIR  # noqa: E402

warnings.filterwarnings("ignore")
LINE = "=" * 78


def banner(text: str) -> None:
    """Print a section heading."""
    print(f"\n{LINE}\n{text}\n{LINE}")


def load_models():
    """Load the saved MLP (with its temperature) and the three baselines. No training happens here."""
    predictors = {}
    for name in BASELINE_NAMES:
        path = BASELINE_DIR / f"{name}.joblib"
        if not path.exists():
            sys.exit(f"Missing {path}. Train first:  python -m src.train_baselines")
        predictors[BASELINE_LABELS[name]] = joblib.load(path).predict_proba
    model, temperature, _ = load_mlp()
    predictors["MLP (calibrated)"] = lambda X: softmax(mlp_logits(model, X), temperature)
    return predictors, temperature


def metrics_row(y: np.ndarray, proba: np.ndarray, n_classes: int) -> dict[str, float]:
    """Compute every headline metric for one model."""
    pred = proba.argmax(1)
    auc = per_class_auc(y, proba, n_classes)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="macro", zero_division=0),
        "Recall": recall_score(y, pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y, pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y, pred, average="weighted", zero_division=0),
        "Top-3 acc": top_k_accuracy(y, proba, 3),
        "ROC-AUC": float(np.nanmean(auc)),
        "ECE": expected_calibration_error(proba, y),
    }


def print_table(rows: dict[str, dict[str, float]]) -> None:
    """Print a model-by-metric table."""
    cols = list(next(iter(rows.values())))
    print(f"{'Model':<22}" + "".join(f"{c:>12}" for c in cols))
    print("-" * (22 + 12 * len(cols)))
    for name, r in rows.items():
        cells = "".join(f"{r[c] * 100:>11.1f}%" if c in ("Accuracy", "Top-3 acc") else f"{r[c]:>12.3f}" for c in cols)
        print(f"{name:<22}{cells}")


def stress_test(predictors, X, y, reps: int = 30, seed: int = config.SEED) -> None:
    """Harder test: drop symptoms, or drop 30% then add 2 WRONG symptoms (random repeats)."""
    rng = np.random.default_rng(seed)
    print("Accuracy when the input is made worse (mean of random repeats):\n")
    print(f"{'Model':<22}{'clean':>10}{'30% removed':>14}{'50% removed':>14}{'30% rem + 2 wrong':>20}")
    print("-" * 80)
    for name, fn in predictors.items():
        clean = float((fn(X).argmax(1) == y).mean())
        res = {}
        for label, frac, wrong in (("30", 0.3, 0), ("50", 0.5, 0), ("w", 0.3, 2)):
            accs = []
            for _ in range(reps):
                Xn = remove_fraction(X, frac, rng)
                for i in range(len(Xn)):  # add `wrong` random symptoms the patient did not have
                    if wrong:
                        absent = np.flatnonzero(Xn[i] == 0)
                        Xn[i, rng.choice(absent, size=wrong, replace=False)] = 1.0
                accs.append(float((fn(Xn).argmax(1) == y).mean()))
            res[label] = np.mean(accs)
        print(f"{name:<22}{clean * 100:>9.1f}%{res['30'] * 100:>13.1f}%{res['50'] * 100:>13.1f}%{res['w'] * 100:>19.1f}%")


def missing_demo(predictors, X, y, classes, symptoms, patient: int, seed: int = config.SEED) -> None:
    """Take ONE real test patient and remove symptoms one by one, showing what the MLP says each time."""
    i = (patient - 1) % len(y)
    present = np.flatnonzero(X[i] == 1)
    order = np.random.default_rng(seed).permutation(present)  # random order of removal, repeatable
    fn = predictors["MLP (calibrated)"]
    print(f"Patient #{i + 1}  |  true disease: {classes[y[i]]}  |  symptoms given: {len(present)}\n")
    print(f"{'Symptoms left':>13}  {'Top-1 prediction':<30}{'Conf.':>7}   {'Top-2':<26}{'Status'}")
    print("-" * 100)
    cur = X[i].copy()
    for step in range(len(order) + 1):
        p = fn(cur[None, :])[0]
        top = np.argsort(-p)[:2]
        unsure = p[top[0]] < config.CONFIDENCE_THRESHOLD or (p[top[0]] - p[top[1]]) < config.TOP2_GAP_THRESHOLD or int(cur.sum()) < config.MIN_SYMPTOMS_FOR_CONFIDENCE
        status = "UNSURE: consult a doctor" if unsure else ("correct" if top[0] == y[i] else "WRONG")
        print(f"{int(cur.sum()):>13}  {classes[top[0]]:<30}{p[top[0]]:>7.2f}   {classes[top[1]]:<26}{status}")
        if step < len(order):
            cur[order[step]] = 0.0
            print(f"{'':>13}  -> now removing: {symptoms[order[step]]}")
    print("\nReading this table honestly: with all or most symptoms the answer is stable. As symptoms")
    print("disappear the prediction can change, and it may still look confident for a few steps")
    print("before the 'unsure' warning appears. The warning is triggered by low confidence, a small")
    print("gap between the top two diseases, or fewer than 3 symptoms. Showing this limit openly")
    print("is part of the project: the model is a learning demo, not a diagnosis tool.")


def show_saved_robustness() -> None:
    """Print the official robustness tables saved in reports/ (computed by src.evaluate / src.evaluate_hard)."""
    names = {"logreg": "Logistic Regression", "random_forest": "Random Forest", "xgboost": "XGBoost", "mlp": "MLP (calibrated)"}
    order = [names[k] for k in ("logreg", "random_forest", "xgboost", "mlp")]
    reports = config.PROJECT_ROOT / "reports"

    def table(path: Path, index: str, title: str, index_label: str, fmt) -> None:
        if not path.exists():
            print(f"{path.name} not found. Create it with:  python -m src.evaluate --skip-cv   "
                  "(or python -m src.evaluate_hard)")
            return
        df = pd.read_csv(path)
        df["model"] = df["model"].map(names)
        mean = df.pivot(index=index, columns="model", values="accuracy_mean")[order]
        std = df.pivot(index=index, columns="model", values="accuracy_std")[order]
        print(title)
        print(f"\n{index_label:<26}" + "".join(f"{c:>22}" for c in order))
        print("-" * (26 + 22 * len(order)))
        for idx in mean.index:
            cells = "".join(f"{mean.loc[idx, c] * 100:>15.1f}% +-{std.loc[idx, c] * 100:>3.1f}" for c in order)
            print(f"{fmt(idx):<26}{cells}")

    table(reports / "robustness.csv", "fraction_removed",
          "A) Accuracy when a fraction of each patient's symptoms is REMOVED", "Symptoms removed",
          lambda v: f"{v * 100:.0f}%")
    print()
    table(reports / "hard_eval.csv", "wrong_symptoms_added",
          "B) Accuracy when 30% of symptoms are removed AND wrong symptoms are ADDED", "Wrong symptoms added",
          lambda v: f"{int(v)}")
    print("\nValues are mean +- standard deviation over random repeats (fixed seed), saved by the evaluation scripts.")


def main() -> int:
    """Run the live evaluation."""
    ap = argparse.ArgumentParser(description="Live accuracy and metrics of the saved RogMitra.AI models.")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"], help="data split (default: test)")
    ap.add_argument("--per-patient", action="store_true", help="list every patient: true vs predicted")
    ap.add_argument("--per-class", action="store_true", help="per-disease report for the MLP")
    ap.add_argument("--stress", action="store_true", help="quick live noisy-input test (fresh random run)")
    ap.add_argument("--robustness", action="store_true", help="show the SAVED official robustness results")
    ap.add_argument("--recompute", action="store_true", help="re-run the official robustness evaluation first")
    ap.add_argument("--missing-demo", action="store_true", help="remove one patient's symptoms step by step")
    ap.add_argument("--patient", type=int, default=1, help="test patient number for --missing-demo (default 1)")
    ap.add_argument("--plot", action="store_true", help="save the MLP confusion matrix image")
    args = ap.parse_args()

    t0 = time.time()
    symptoms, classes = load_vocab()
    X, y = load_split(args.split)
    predictors, temperature = load_models()

    banner("RogMitra.AI  |  LIVE EVALUATION OF SAVED MODELS")
    print(f"Split used        : {args.split}  (data the models were NOT trained on)" if args.split != "train"
          else "Split used        : train (models HAVE seen this data)")
    print(f"Patients          : {len(y)}")
    print(f"Symptoms (inputs) : {X.shape[1]}")
    print(f"Diseases (classes): {len(classes)}")
    print(f"MLP temperature   : T = {temperature:.4f}  (learned on validation data)")

    banner("1. METRICS FOR ALL MODELS  (computed now)")
    rows = {name: metrics_row(y, fn(X), len(classes)) for name, fn in predictors.items()}
    print_table(rows)
    print("\nPrecision, Recall, F1 and ROC-AUC are macro averages over all diseases.")

    banner("2. HOW THE ACCURACY IS CALCULATED  (MLP)")
    proba = predictors["MLP (calibrated)"](X)
    pred = proba.argmax(1)
    correct = int((pred == y).sum())
    print(f"Correct predictions : {correct}")
    print(f"Total patients      : {len(y)}")
    print(f"Accuracy = correct / total = {correct} / {len(y)} = {correct / len(y) * 100:.2f}%")
    print(f"One wrong patient would change accuracy by {100 / len(y):.1f} percentage points.")
    wrong_idx = np.flatnonzero(pred != y)
    if len(wrong_idx) == 0:
        print("Misclassified patients: none")
    else:
        print(f"Misclassified patients: {len(wrong_idx)}")
        for i in wrong_idx:
            print(f"  true = {classes[y[i]]:<28} predicted = {classes[pred[i]]:<28} confidence = {proba[i].max():.2f}")

    banner("3. CONFUSION MATRIX SUMMARY  (MLP)")
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    print(f"Diagonal (correct) total : {int(np.trace(cm))}")
    print(f"Off-diagonal (mistakes)  : {int(cm.sum() - np.trace(cm))}")
    off = [(cm[i, j], classes[i], classes[j]) for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j]]
    for n, a, b in sorted(off, reverse=True)[:5]:
        print(f"  {n} x  true '{a}' predicted as '{b}'")

    if args.per_class:
        banner("4. PER-DISEASE REPORT  (MLP)")
        present = sorted(set(y) | set(pred))
        print(classification_report(y, pred, labels=present, target_names=[classes[i] for i in present], zero_division=0))

    if args.per_patient:
        banner("PER-PATIENT RESULTS  (MLP)")
        print(f"{'#':>3}  {'True disease':<30}{'Predicted':<30}{'Conf.':>7}  OK?")
        for i in range(len(y)):
            ok = "yes" if pred[i] == y[i] else "NO"
            print(f"{i + 1:>3}  {classes[y[i]]:<30}{classes[pred[i]]:<30}{proba[i].max():>7.2f}  {ok}")

    if args.recompute:
        banner("RE-RUNNING THE OFFICIAL ROBUSTNESS EVALUATION (takes a little while)")
        from src import evaluate_hard
        evaluate_hard.main([])
        args.robustness = True

    if args.robustness:
        banner("ROBUSTNESS RESULTS  (official, saved in reports/)")
        show_saved_robustness()

    if args.stress:
        banner("HARDER TEST  (noisy and incomplete input)")
        stress_test(predictors, X, y)
        print("\nClean data is easy because the dataset is simple; accuracy drops as input gets worse,")
        print("which is the honest picture of how the models behave on less ideal input.")

    if args.missing_demo:
        banner("LIVE DEMO: SYMPTOMS GOING MISSING  (MLP)")
        missing_demo(predictors, X, y, classes, symptoms, args.patient)

    if args.plot:
        out = config.PROJECT_ROOT / "reports" / "figures" / "live_confusion_matrix.png"
        plot_confusion(y, pred, classes, out)
        print(f"\nConfusion matrix image saved to: {out}")

    print(f"\nFinished in {time.time() - t0:.1f} seconds. Educational project; not a medical device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
