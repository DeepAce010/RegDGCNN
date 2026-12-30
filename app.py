"""Test trained models on unseen AirfRANS airfoils, or on your own airfoil.

    streamlit run app.py

Models are read from checkpoints/, test cases from data/test_cases/.
"""
import hashlib
import json
import random
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from airfrans.naca_generator import naca_generator
from matplotlib.tri import Triangulation

from src.data import TASKS
from src.predict import (ANGLES, SPEEDS, load_airfoil, load_model, mesh_nodes, node_inputs,
                         predict_nodes, surface_cp)

ROOT = Path(__file__).parent
MODELS_DIR, CASES_DIR = ROOT / "checkpoints", ROOT / "data" / "test_cases"
FIELDS = ("x velocity", "y velocity", "pressure")
VIEW = (-0.4, 1.6, -0.6, 0.6)
COLOURS = ("#1F5FA8", "#D1495B", "#2E8B57", "#8A5FBF", "#C77D0A")

st.set_page_config("Airfoil flow model tester", "✈", layout="wide")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


# ---------- backend ----------

@st.cache_resource
def get_model(path, modified):
    return load_model(path)


def open_model(path):
    return get_model(path, Path(path).stat().st_mtime)


def parse_case(name):
    """Speed, angle of attack and NACA parameters from an AirfRANS case name."""
    parts = [float(v) for v in name.split("_")[2:]]
    return parts[0], parts[1], tuple(parts[2:])


def case_label(name):
    speed, aoa, digits = parse_case(name)
    return f"{len(digits) + 1}-digit, {digits[-1]:.1f}% thick · {speed:.1f} m/s · {aoa:+.1f}°"


@st.cache_data
def test_case_names():
    if not (CASES_DIR / "manifest.json").exists():
        return [], {}
    manifest = json.loads((CASES_DIR / "manifest.json").read_text())
    return sorted(p.stem for p in CASES_DIR.glob("*.npz")), manifest


def unseen_by(paths):
    """Test cases that none of these models had for training or validation."""
    names, manifest = test_case_names()
    used = {n for p in paths for n in manifest.get(TASKS[open_model(p)[2]["task"]][0], [])}
    return [n for n in names if n not in used]


@st.cache_data(max_entries=8)
def load_case(name, full):
    with np.load(CASES_DIR / f"{name}.npz") as z:
        x, y, wall = z["x"], z["y"], z["wall"]
    if not full:
        keep = np.random.default_rng(42).permutation(len(x))[:8000]
        x, y, wall = x[keep], y[keep], wall[keep]
    return x, y, wall


@st.cache_data(max_entries=200, show_spinner=False)
def predict_case(path, modified, name, full):
    model, stats, cfg = open_model(path)
    return predict_nodes(model, load_case(name, full)[0], stats, cfg["n_points"], cfg["k"])


@st.cache_data(max_entries=8, show_spinner="Placing nodes around the airfoil")
def new_airfoil(text, digits, speed, aoa):
    if text is None:
        outline = load_airfoil(digits)
    else:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "airfoil.dat"
            path.write_text(text)
            outline = load_airfoil(str(path))
    nodes, n_wall = mesh_nodes(outline, aoa)
    return outline, node_inputs(nodes, outline, speed, aoa), n_wall


@st.cache_data(max_entries=50, show_spinner=False)
def predict_new(path, modified, text, digits, speed, aoa):
    model, stats, cfg = open_model(path)
    return predict_nodes(model, new_airfoil(text, digits, speed, aoa)[1], stats, cfg["n_points"], cfg["k"])


def scores(pred, true):
    sse = ((pred - true) ** 2).sum(0)
    return 1 - sse / ((true - true.mean(0)) ** 2).sum(0), np.sqrt(sse / (true ** 2).sum(0))


# ---------- pictures ----------

def quantity(fields, speed, name):
    if name == "Pressure coefficient":
        return fields[:, 2] / (0.5 * speed ** 2)
    if name == "Speed / inlet speed":
        return np.hypot(fields[:, 0], fields[:, 1]) / speed
    return fields[:, ("x velocity / inlet speed", "y velocity / inlet speed").index(name)] / speed


SCALES = {"Pressure coefficient": (-1.5, 1.5, "RdBu_r"), "Speed / inlet speed": (0, 1.6, "viridis"),
          "x velocity / inlet speed": (0, 1.6, "viridis"), "y velocity / inlet speed": (-0.6, 0.6, "RdBu_r")}


def field_figure(nodes, outline, speed, name, rows, true=None):
    """One row per model. With a CFD answer, also show it and the error."""
    x0, x1, y0, y1 = VIEW
    near = ((nodes[:, 0] > x0 - 0.2) & (nodes[:, 0] < x1 + 0.2)
            & (nodes[:, 1] > y0 - 0.2) & (nodes[:, 1] < y1 + 0.2))
    tri = Triangulation(nodes[near, 0], nodes[near, 1])
    low, high, cmap = SCALES[name]
    columns = 3 if true is not None else 1
    width = 12 if columns == 3 else 7
    fig, axes = plt.subplots(len(rows), columns, squeeze=False, layout="constrained",
                             figsize=(width, len(rows) * width / columns * 0.62))
    for line, (label, pred) in zip(axes, rows.items()):
        panels = [(label, quantity(pred, speed, name), low, high, cmap)]
        if true is not None:
            answer = quantity(true, speed, name)
            panels = [("CFD", answer, low, high, cmap), *panels,
                      ("Model minus CFD", panels[0][1] - answer, -0.3, 0.3, "PuOr_r")]
        for ax, (title, value, a, b, colours) in zip(line, panels):
            im = ax.tricontourf(tri, value[near], np.linspace(a, b, 41), cmap=colours, extend="both")
            ax.fill(*outline.T, color="white", ec="black", lw=0.8)
            ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", title=title, xticks=[0, 0.5, 1, 1.5],
                   yticks=[-0.5, 0, 0.5])
            fig.colorbar(im, ax=ax, shrink=0.8, ticks=np.linspace(a, b, 5))
    return fig


def cp_figure(curves):
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    colours = ("black", *COLOURS) if "CFD" in curves else COLOURS
    for (label, (wall, cp, _)), colour in zip(curves.items(), colours):
        ax.plot(wall[:, 0], cp, lw=1.8 if label == "CFD" else 1.1, color=colour, label=label,
                ls="--" if label == "CFD" else "-")
    ax.invert_yaxis()
    ax.set(xlabel="x / chord", ylabel="Pressure coefficient (negative up)")
    ax.legend(frameon=False)
    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------- page ----------

st.title("Airfoil flow model tester")

with st.sidebar:
    st.header("Models")
    upload = st.file_uploader("Add a trained model (.pt)", type="pt")
    if upload:
        data = upload.getvalue()  # training always writes best.pt, so add a fingerprint
        target = MODELS_DIR / "uploaded" / f"{Path(upload.name).stem}_{hashlib.sha1(data).hexdigest()[:6]}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    found = {str(p.relative_to(MODELS_DIR).with_suffix("")).replace("\\", "/"): str(p)
             for p in sorted(MODELS_DIR.rglob("*.pt")) if p.stem != "last"}
    if not found:
        st.warning("Put trained models in the checkpoints folder, or add one here.")
        st.stop()
    picked = st.multiselect("Models to test", list(found), default=list(found)[-1:], max_selections=5)
    chosen = {}
    for label in picked:
        try:
            _, stats, cfg = open_model(found[label])
        except Exception as error:  # a checkpoint from other code cannot be read
            st.error(f"{label} does not fit this code. {str(error)[:200]}")
            continue
        chosen[label] = found[label]
        st.caption(f"**{label}**: {cfg['model']}, trained on `{cfg['task']}`, seed {cfg['seed']}, "
                   f"epoch {cfg['epoch']}, {cfg['n_points']:,} nodes")
    if chosen:
        st.caption(f"Running on {'the GPU' if stats['x_std'].is_cuda else 'the CPU'}")

if not chosen:
    st.info("Choose at least one model in the sidebar.")
    st.stop()


def run(function, *args):
    """Predictions of every chosen model, with a progress line."""
    out = {}
    for label, path in chosen.items():
        with st.spinner(f"Running {label}"):
            out[label] = function(path, Path(path).stat().st_mtime, *args)
    return out


unseen_tab, own_tab, compare_tab = st.tabs(["Unseen AirfRANS airfoil", "My airfoil", "Compare over many airfoils"])
cases = unseen_by(chosen.values())
NO_CASES = ("No test cases found. Put the exported AirfRANS cases and manifest.json in "
            "`data/test_cases`. See data/README.md.")

with unseen_tab:
    if not cases:
        st.info(NO_CASES)
    else:
        left, middle, right = st.columns([4, 1, 2], vertical_alignment="bottom")
        if middle.button("Random", width="stretch"):
            st.session_state["case"] = random.choice(cases)
        if st.session_state.get("case") not in cases:
            st.session_state["case"] = cases[0]
        case = left.selectbox(f"Airfoil ({len(cases)} never used in training or validation)", cases,
                              key="case", format_func=case_label)
        full = right.toggle("Full mesh", True, help="Off: 8,000 random nodes, faster, no lift.")
        speed, aoa, digits = parse_case(case)
        outline = naca_generator(digits, nb_samples=2000, verbose=False)
        x, true, wall = load_case(case, full)
        preds = run(predict_case, case, full)

        curves = {}
        if full:
            curves = {label: surface_cp(outline, x[wall, :2], f[wall, 2], speed, aoa)
                      for label, f in {"CFD": true, **preds}.items()}
        rows = []
        for label, pred in preds.items():
            r2, rel = scores(pred, true)
            row = {"Model": label, **{f"R² {f}": v for f, v in zip(FIELDS, r2)},
                   **{f"RMSE {f}": v for f, v in zip(FIELDS, rel)}}
            if full:
                model_lift, cfd_lift = curves[label][2], curves["CFD"][2]
                row |= {"Lift, model": model_lift, "Lift, CFD": cfd_lift,
                        "Lift error": abs(model_lift / cfd_lift - 1)}
            rows.append(row)
        table = pd.DataFrame(rows).set_index("Model")
        percent = [c for c in table if c.startswith("RMSE") or c == "Lift error"]
        st.dataframe(table.style.format("{:.3f}").format("{:.1%}", subset=percent))
        st.caption(f"Scores for this airfoil over {len(x):,} nodes. RMSE is a percentage of the RMS of the CFD field. "
                   "Lift counts surface pressure only.")

        name = st.selectbox("Show", list(SCALES), key="unseen_field")
        show(field_figure(x[:, :2], outline, speed, name, preds, true))
        if full:
            show(cp_figure(curves))

with own_tab:
    left, right = st.columns(2)
    file = left.file_uploader("Airfoil coordinates (.dat, Selig format)", type=["dat", "txt", "csv"])
    code = left.text_input("or a 4-digit NACA airfoil", "2412", max_chars=4, disabled=file is not None)
    speed = right.number_input("Airspeed (m/s, for a 1 m chord)", 1.0, 340.0, 60.0, 1.0)
    aoa = right.number_input("Angle of attack (degrees)", -30.0, 30.0, 5.0, 0.5)
    right.caption(f"Reynolds number {speed / 1.56e-5 / 1e6:.1f} million")
    if not (SPEEDS[0] <= speed <= SPEEDS[1] and ANGLES[0] <= aoa <= ANGLES[1]):
        st.warning(f"Outside the training range ({SPEEDS[0]:.0f} to {SPEEDS[1]:.0f} m/s, "
                   f"{ANGLES[0]:.0f} to {ANGLES[1]:.0f} degrees). Do not trust this prediction.")
    if st.button("Predict", type="primary"):
        st.session_state["own"] = (file.getvalue().decode(errors="ignore") if file else None, code, speed, aoa)
    if "own" in st.session_state:
        try:
            outline, x, n_wall = new_airfoil(*st.session_state["own"])
        except (ValueError, OSError) as error:
            st.error(f"Could not read this airfoil. {error}")
        else:
            _, _, speed, aoa = st.session_state["own"]
            preds = run(predict_new, *st.session_state["own"])
            curves = {label: surface_cp(outline, x[:n_wall, :2], f[:n_wall, 2], speed, aoa)
                      for label, f in preds.items()}
            st.caption(f"Result for {speed:g} m/s and {aoa:g} degrees, {len(x):,} nodes. "
                       "There is no CFD answer here, so accuracy is unknown.")
            for column, (label, curve) in zip(st.columns(5), curves.items()):
                column.metric(f"Lift, {label}", f"{curve[2]:.3f}")
            name = st.selectbox("Show", list(SCALES), key="own_field")
            left, right = st.columns(2)
            with left:
                show(field_figure(x[:, :2], outline, speed, name, preds))
            with right:
                show(cp_figure(curves))
            for label, pred in preds.items():
                data = pd.DataFrame(np.column_stack([x[:, :2], x[:, 4], pred]),
                                    columns=["x", "y", "wall_distance", "ux", "uy", "p"])
                st.download_button(f"Download the field from {label} (CSV)", data.to_csv(index=False),
                                   f"{label.replace('/', '_')}.csv", key=f"csv_{label}")

with compare_tab:
    if not cases:
        st.info(NO_CASES)
    else:
        left, middle, right = st.columns([4, 2, 1], vertical_alignment="bottom")
        count = left.slider("Number of unseen airfoils", 1, len(cases), min(20, len(cases)))
        full = middle.toggle("Full mesh", False, key="compare_full", help="Slower. Adds lift.")
        if right.button("Run", type="primary", width="stretch"):
            sample = sorted(random.Random(0).sample(cases, count))
            bar, rows, totals = st.progress(0.0), [], []
            for i, (label, path) in enumerate(chosen.items()):
                total = np.zeros((4, 3))
                for j, case in enumerate(sample):
                    x, true, wall = load_case(case, full)
                    pred = predict_case(path, Path(path).stat().st_mtime, case, full)
                    y = true.astype(np.float64)
                    total += [((pred - y) ** 2).sum(0), y.sum(0), (y ** 2).sum(0), np.full(3, len(y))]
                    speed, aoa, digits = parse_case(case)
                    row = {"Model": label, "case": case, "Angle of attack": aoa, "Speed": speed,
                           **{f"RMSE {f}": v for f, v in zip(FIELDS, scores(pred, true)[1])}}
                    if full:
                        outline = naca_generator(digits, nb_samples=2000, verbose=False)
                        row |= {f"Lift, {who}": surface_cp(outline, x[wall, :2], f[wall, 2], speed, aoa)[2]
                                for who, f in (("model", pred), ("CFD", true))}
                    rows.append(row)
                    bar.progress((i * count + j + 1) / (len(chosen) * count), f"{label}: {j + 1} of {count}")
                sse, s, ss, n = total
                totals.append({"Model": label, **{f"R² {f}": v for f, v in zip(FIELDS, 1 - sse / (ss - s ** 2 / n))}})
            bar.empty()
            st.session_state["compare"] = pd.DataFrame(totals).set_index("Model"), pd.DataFrame(rows)
        if "compare" in st.session_state:
            totals, rows = st.session_state["compare"]
            errors = [f"RMSE {f}" for f in FIELDS]
            table = totals.join(rows.groupby("Model")[errors].mean())
            if "Lift, CFD" in rows:
                gap = (rows["Lift, model"] - rows["Lift, CFD"]).abs()
                table["Mean lift error (absolute)"] = gap.groupby(rows["Model"]).mean()
                table["Median lift error"] = (gap / rows["Lift, CFD"].abs()).groupby(rows["Model"]).median()
                errors.append("Median lift error")
            st.dataframe(table.style.format("{:.3f}").format("{:.1%}", subset=errors))
            st.caption(f"{rows['case'].nunique()} airfoils, the same ones for every model. R² pools all nodes. "
                       "RMSE is a percentage of the RMS of the CFD field, averaged over airfoils.")
            st.scatter_chart(rows, x="Angle of attack", y="RMSE pressure", color="Model", height=320)
            st.download_button("Download scores per airfoil (CSV)", rows.to_csv(index=False), "scores.csv")
