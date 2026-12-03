"""Page 3: Model Performance - robustness to missing and wrong symptoms.

Loads the files written by ``python -m src.evaluate`` (robustness.csv) and ``python -m src.evaluate_hard``
(hard_eval.json / hard_eval.csv). The other evaluation outputs (baselines, calibration, cross-validation,
SHAP) are still produced in ``reports/`` and can be shown live with ``python live_metrics.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import charts  # noqa: E402
import theme  # noqa: E402
from common import STRETCH, current_mode, setup_page  # noqa: E402
from src import config  # noqa: E402
from src.models import BASELINE_LABELS  # noqa: E402
from src.utils import load_json  # noqa: E402

setup_page("Model Performance", "performance")
mode = current_mode()
esc = theme.esc
stamp = charts._stamp()
MODELS = ("logreg", "random_forest", "xgboost", "mlp")

theme.html_block(theme.page_head("Model Performance",
                                 "How well the models cope when symptoms are missing or wrong, as they are for real users."))


def image_card(key: str, title: str, icon_name: str, png: bytes | None, caption: str = "") -> None:
    """A card with a heading, a themed chart and an optional caption."""
    with st.container(key=f"card_{key}"):
        theme.html_block(theme.card_title(title, icon_name))
        if png:
            st.image(png, **STRETCH)
        else:
            st.caption("Not available yet: run the corresponding script.")
        if caption:
            theme.html_block(f'<div class="edx-note">{caption}</div>')


# ---------------------------------------------------------------- Missing symptoms
rob_path = config.REPORTS_DIR / "robustness.csv"
if rob_path.exists():
    image_card("rob", "Accuracy vs. fraction of symptoms removed", "bars", charts.robustness_png(mode, stamp),
               "Each test patient loses a random share of symptoms (20 repeats; shaded band = one standard deviation). "
               "A model that has learned real symptom patterns degrades gracefully; one that memorised full symptom lists does not.")
    rob = pd.read_csv(rob_path)
    piv = rob.pivot(index="model", columns="fraction_removed", values="accuracy_mean")
    rows = [[esc(BASELINE_LABELS[n])] + [f"{piv.loc[n, f]:.1%}" for f in piv.columns] for n in MODELS if n in piv.index]
    theme.html_block(theme.card(theme.html_table(["Model"] + [f"{f:.0%} removed" for f in piv.columns], rows),
                                "Accuracy at each level of missing symptoms", "layers"))
else:
    theme.html_block(theme.notice("bad", "No robustness results yet. Run <code>python -m src.evaluate</code> first."))

# ---------------------------------------------------------------- Overfitting check and stricter tests
hard_path = config.REPORTS_DIR / "hard_eval.json"
if hard_path.exists() and (config.REPORTS_DIR / "hard_eval.csv").exists():
    hard = load_json(hard_path)
    gap, novel, noisy = hard["generalisation_gap"], hard["novel_pattern_accuracy"], hard["noisy_accuracy"]
    n_nov, n_te, k_wrong = hard["n_novel_pattern_test"], hard["n_test"], "2"
    theme.html_block(theme.notice(
        "info", "<b>Is the high accuracy overfitting?</b> Train, validation and test scores are compared below, together with two stricter "
                f"tests: <b>novel patterns</b> (only the {n_nov} of {n_te} test patients that are not near-copies of a training patient) and "
                "<b>noisy input</b> (30% of real symptoms removed and wrong symptoms added)."))
    hrows = [[esc(BASELINE_LABELS[n]), f"{gap[n]['train']:.1%}", f"{gap[n]['val']:.1%}", f"{gap[n]['test']:.1%}",
              f"{novel[n]:.1%}", f"{noisy[n][k_wrong]:.1%}"] for n in MODELS if n in gap]
    theme.html_block(theme.card(theme.html_table(
        ["Model", "Train", "Validation", "Test", f"Novel patterns (n={n_nov})", "Noisy input (+2 wrong)"], hrows),
        "Generalisation gap and stricter tests", "shield"))
    image_card("hard", "Accuracy with missing and wrong symptoms", "bars", charts.hard_png(mode, stamp),
               "Each test patient loses 30% of the real symptoms and receives 0 to 4 unrelated symptoms (30 repeats; shaded band = one "
               "standard deviation). Accuracy falling gradually, not suddenly, shows the models rely on the overall symptom pattern. "
               "The novel-pattern column uses a small number of patients, so read it as an indication, not a precise estimate.")
else:
    st.caption("Stricter tests not found; run python -m src.evaluate_hard.")
