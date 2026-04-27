from __future__ import annotations

import argparse
import html
import sys
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


COLORS = {
    "bg": "#FAFBFC",
    "line": "#334155",
    "lung": "#00B8D9",
    "regional": "#36B37E",
    "airway": "#57D9A3",
    "artery": "#FF8B00",
    "vein": "#C6538C",
    "nodule": "#FF5630",
    "deform": "#6554C0",
    "collapse": "#FFAB00",
    "qc": "#42526E",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create DE-CollapseNet graphical abstract assets.")
    parser.add_argument("--out_dir", default="DE_CollapseNet_Overnight/publication_figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drawio_path = out_dir / "DE-CollapseNet_graphical_abstract.drawio"
    png_path = out_dir / "fig1_graphical_abstract.png"
    write_drawio(drawio_path)
    write_png(png_path)
    print(f"Graphical abstract written: {drawio_path}")
    print(f"PNG preview written: {png_path}")


def write_png(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
    ax.set_facecolor(COLORS["bg"])
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_xlim(0, 1920)
    ax.set_ylim(0, 1080)
    ax.axis("off")
    ax.text(70, 1010, "DE-CollapseNet: QC-gated anatomy-aware pulmonary collapse modeling", fontsize=26, weight="bold", color="#172B4D")
    ax.text(72, 974, "From inflated-lung CT to collapsed-anatomy deformation fields for thoracic surgical navigation", fontsize=15, color="#42526E")
    x_positions = [60, 355, 655, 955, 1255, 1555]
    widths = [255, 255, 255, 255, 255, 300]
    titles = [
        "1. Paired CT states",
        "2. Anatomy label bank",
        "3. QC-gated permission",
        "4. Network core",
        "5. Collapse outputs",
        "6. Surgical interpretation",
    ]
    for x, w, title in zip(x_positions, widths, titles):
        rounded(ax, x, 155, w, 760, "#FFFFFF", COLORS["line"], title)
    add_input_panel(ax, x_positions[0])
    add_label_bank(ax, x_positions[1])
    add_permission_ladder(ax, x_positions[2])
    add_network(ax, x_positions[3])
    add_outputs(ax, x_positions[4])
    add_surgical(ax, x_positions[5])
    for x in [315, 615, 915, 1215, 1515]:
        arrow(ax, x, 535, x + 35, 535)
    strip = FancyBboxPatch((60, 42), 1800, 68, boxstyle="round,pad=0.018,rounding_size=16", facecolor="#F4F5F7", edgecolor="#DFE1E6", linewidth=1.4)
    ax.add_patch(strip)
    ax.text(92, 80, "Current regional-aware run:", fontsize=14, weight="bold", color="#172B4D", va="center")
    ax.text(322, 80, "Dice = 0.958  |  Negative Jacobian = 0.0079  |  Mode = regional-aware  |  Full anatomy-aware v0 under development", fontsize=14, color="#172B4D", va="center")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def rounded(ax, x, y, w, h, fill, stroke, title):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=22", facecolor=fill, edgecolor=stroke, linewidth=2)
    ax.add_patch(patch)
    ax.text(x + 18, y + h - 38, title, fontsize=15, weight="bold", color="#172B4D")


def card(ax, x, y, w, h, text, color="#FFFFFF", edge="#DFE1E6", fontsize=11):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=12", facecolor=color, edgecolor=edge, linewidth=1.5)
    ax.add_patch(patch)
    ax.text(x + 12, y + h / 2, text, fontsize=fontsize, color="#172B4D", va="center")


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, linewidth=2, color=COLORS["line"]))


def add_input_panel(ax, x):
    for y, label, sub in [(700, "Inflated-lung CT", "Inspiratory / planning state"), (515, "Low-volume CT", "Expiratory / collapsed surrogate")]:
        card(ax, x + 25, y, 205, 118, "", "#F4F5F7")
        ax.add_patch(Rectangle((x + 45, y + 22), 62, 74, facecolor="#D6DCE5", edgecolor="#7A869A"))
        ax.add_patch(Rectangle((x + 119, y + 22), 62, 74, facecolor="#EBECF0", edgecolor="#7A869A"))
        ax.text(x + 25, y - 24, label, fontsize=12, weight="bold", color="#172B4D")
        ax.text(x + 25, y - 46, sub, fontsize=10, color="#42526E")
    ax.text(x + 25, 335, "Problem:", fontsize=12, weight="bold", color=COLORS["nodule"])
    ax.text(x + 25, 305, "preoperative 3D anatomy\ndrifts after lung collapse", fontsize=12, color="#172B4D")


def add_label_bank(ax, x):
    labels = [
        ("Lung mask", "Strong", COLORS["lung"]),
        ("Regional proxy", "Weak", COLORS["regional"]),
        ("Lobe mask", "QC-pass", "#A7F3D0"),
        ("Airway candidate", "Visual", COLORS["airway"]),
        ("Artery candidate", "Candidate", COLORS["artery"]),
        ("Vein candidate", "Candidate", COLORS["vein"]),
        ("Nodule point / mask", "Missing/manual", COLORS["nodule"]),
    ]
    y = 790
    for text, tag, color in labels:
        card(ax, x + 22, y, 210, 62, text, "#FFFFFF", color, fontsize=10.5)
        ax.text(x + 154, y + 39, tag, fontsize=8.5, color=color, weight="bold")
        y -= 76
    ax.text(x + 24, 235, "Labels are activated by\nsource, confidence, and QC.", fontsize=11, color="#42526E")


def add_permission_ladder(ax, x):
    levels = ["Registration-only", "Regional-aware", "Lobe-aware", "Vessel-visual", "Nodule-relation", "Full anatomy-aware"]
    y = 270
    for idx, name in enumerate(levels):
        color = COLORS["regional"] if name == "Regional-aware" else "#EBECF0"
        card(ax, x + 25 + idx * 10, y + idx * 82, 180, 48, name, color if idx == 1 else "#FFFFFF", COLORS["qc"], fontsize=10)
    ax.text(x + 28, 790, "No all-or-none blocking", fontsize=12, weight="bold", color="#172B4D")
    ax.text(x + 28, 742, "Automatic downgrade\nwhen labels fail QC", fontsize=11, color="#42526E")


def add_network(ax, x):
    card(ax, x + 40, 735, 170, 60, "Shared 3D encoder", "#F4F5F7", COLORS["deform"])
    arrow(ax, x + 125, 728, x + 125, 675)
    card(ax, x + 40, 615, 170, 60, "Deformation decoder", "#F4F5F7", COLORS["deform"])
    arrow(ax, x + 125, 608, x + 125, 555)
    card(ax, x + 40, 495, 170, 60, "Spatial transformer", "#F4F5F7", COLORS["deform"])
    arrow(ax, x + 125, 488, x + 125, 435)
    card(ax, x + 40, 375, 170, 60, "Dense displacement field", "#F4F5F7", COLORS["deform"])
    card(ax, x + 23, 210, 215, 110, "Loss router\nmasked loss + confidence weighting\nOnly QC-permitted labels contribute", "#F7F5FF", COLORS["deform"], fontsize=9.5)


def add_outputs(ax, x):
    outputs = [("Registered CT / mask", COLORS["lung"]), ("Displacement field", COLORS["deform"]), ("Jacobian map", "#DE350B"), ("Compression / collapse map", COLORS["collapse"])]
    y = 725
    for text, color in outputs:
        card(ax, x + 28, y, 205, 72, text, "#FFFFFF", color, fontsize=10.5)
        y -= 105
    card(ax, x + 28, 260, 205, 112, "3D collapse surface\nwith surface heatmap", "#FFF7E6", COLORS["collapse"], fontsize=11)


def add_surgical(ax, x):
    items = [
        "Regional collapse quantification",
        "Nodule-centered deformation context",
        "Bronchovascular spatial relation",
        "Dynamic biological margin analysis",
    ]
    y = 720
    for item in items:
        card(ax, x + 28, y, 244, 70, item, "#FFFFFF", COLORS["qc"], fontsize=11)
        y -= 98
    card(ax, x + 28, 280, 244, 120, "Toward dynamic biological margin\nand navigation compensation", "#EAE6FF", COLORS["deform"], fontsize=12)


def write_drawio(path: Path) -> None:
    cells = [
        mx_cell("0"),
        mx_cell("1", parent="0"),
    ]
    cells.extend(drawio_box(60, 70, 1800, 70, "DE-CollapseNet: QC-gated anatomy-aware pulmonary collapse modeling<br><font style='font-size:14px'>From inflated-lung CT to collapsed-anatomy deformation fields for thoracic surgical navigation</font>", "#FAFBFC", "#FAFBFC", "26"))
    modules = [
        (60, 170, 255, 730, "1. Paired CT states<br><br>Inflated-lung CT<br><font style='font-size:10px'>Inspiratory / planning state</font><br><br>Low-volume CT<br><font style='font-size:10px'>Expiratory / collapsed surrogate</font><br><br><font color='#FF5630'>Problem:</font><br>preoperative 3D anatomy drifts after lung collapse"),
        (355, 170, 255, 730, "2. Anatomy label bank<br><br>Lung mask — Strong<br>Regional proxy — Weak<br>Lobe mask — QC-pass<br>Airway candidate — Visual<br>Artery candidate — Candidate<br>Vein candidate — Candidate<br>Nodule point / mask — Missing/manual<br><br><font style='font-size:10px'>Labels are activated according to source, confidence, and QC status.</font>"),
        (655, 170, 255, 730, "3. QC-gated training permission<br><br>Registration-only<br>Regional-aware<br>Lobe-aware<br>Vessel-visual<br>Nodule-relation<br>Full anatomy-aware<br><br><font style='font-size:10px'>No all-or-none blocking<br>Automatic downgrade when labels fail QC</font>"),
        (955, 170, 255, 730, "4. Anatomy-aware deformable network<br><br>Shared 3D encoder<br>↓<br>Deformation decoder<br>↓<br>Spatial transformer<br>↓<br>Dense displacement field<br><br><b>Loss router</b><br>masked loss + confidence weighting<br><font style='font-size:10px'>Only available and QC-permitted labels contribute to loss.</font>"),
        (1255, 170, 255, 730, "5. Deformation and collapse outputs<br><br>Registered CT / mask<br>Displacement field<br>Jacobian map<br>Compression / collapse map<br><br>3D collapse surface"),
        (1555, 170, 300, 730, "6. Surgical interpretation<br><br>Regional collapse quantification<br>Nodule-centered deformation context<br>Bronchovascular spatial relation<br>Dynamic biological margin analysis<br><br><b>Toward dynamic biological margin and navigation compensation</b>"),
    ]
    for x, y, w, h, text in modules:
        cells.extend(drawio_box(x, y, w, h, text, "#FFFFFF", COLORS["line"], "14"))
    for x in [315, 615, 915, 1215, 1515]:
        cells.append(drawio_arrow(x, 535, x + 35, 535))
    cells.extend(drawio_box(60, 935, 1800, 70, "Current regional-aware run: Dice = 0.958 | Negative Jacobian = 0.0079 | Mode = regional-aware | Full anatomy-aware v0 under development", "#F4F5F7", "#DFE1E6", "14"))
    xml = "<?xml version='1.0' encoding='UTF-8'?><mxfile host='app.diagrams.net'><diagram name='DE-CollapseNet graphical abstract'><mxGraphModel dx='1920' dy='1080' grid='1' gridSize='10' guides='1' tooltips='1' connect='1' arrows='1' fold='1' page='1' pageScale='1' pageWidth='1920' pageHeight='1080' math='0' shadow='0'><root>"
    xml += "".join(cells)
    xml += "</root></mxGraphModel></diagram></mxfile>"
    path.write_text(xml, encoding="utf-8")


def mx_cell(cell_id: str, parent: str | None = None) -> str:
    return f"<mxCell id='{cell_id}'" + (f" parent='{parent}'" if parent else "") + "/>"


def drawio_box(x, y, w, h, text, fill, stroke, font_size):
    cell_id = str(uuid.uuid4())
    style = f"rounded=1;whiteSpace=wrap;html=1;arcSize=12;fillColor={fill};strokeColor={stroke};strokeWidth=2;fontFamily=Arial;fontSize={font_size};align=left;verticalAlign=top;spacing=16;"
    value = html.escape(text, quote=True)
    return [
        f"<mxCell id='{cell_id}' value='{value}' style='{style}' vertex='1' parent='1'><mxGeometry x='{x}' y='{y}' width='{w}' height='{h}' as='geometry'/></mxCell>"
    ]


def drawio_arrow(x1, y1, x2, y2):
    cell_id = str(uuid.uuid4())
    return f"<mxCell id='{cell_id}' value='' style='endArrow=block;html=1;rounded=0;strokeColor={COLORS['line']};strokeWidth=2;' edge='1' parent='1'><mxGeometry width='50' height='50' relative='1' as='geometry'><mxPoint x='{x1}' y='{y1}' as='sourcePoint'/><mxPoint x='{x2}' y='{y2}' as='targetPoint'/></mxGeometry></mxCell>"


if __name__ == "__main__":
    main()

