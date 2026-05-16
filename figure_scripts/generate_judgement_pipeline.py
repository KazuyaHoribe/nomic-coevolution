"""Generate the per-turn judgement pipeline figure for the GECCO/NPJ paper.

Produces: figures_used/judgement_pipeline.png

Horizontal (left-to-right) layout designed for a two-column-spanning
figure* environment at ~7 inches width, 300 DPI.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# ---------------------------------------------------------------------------
# Style constants (academic palette: muted blue/green/gray/red)
# ---------------------------------------------------------------------------
COLOR_MAIN_BOX = "#D6E4F0"       # light steel blue -- main pipeline stages
COLOR_BRANCH_BOX = "#F2DEDE"     # light rose -- rejection / invalid
COLOR_SUCCESS_BOX = "#D5E8D4"    # light green -- adoption / state update
COLOR_EDGE = "#444444"           # dark gray for borders
COLOR_ARROW = "#555555"          # medium gray for arrows
COLOR_NOTE = "#F5F0E1"           # pale cream for annotation box
COLOR_TEXT = "#1A1A1A"           # near-black

# ---------------------------------------------------------------------------
# Font-size hierarchy (unified for Nature-class 2-column figure)
#
# The figure is rendered at ~15 in native width and placed at ~7 in
# (\textwidth) in the paper, giving a scale factor of ~0.47.
# Effective printed sizes after scaling:
#   Level 1 – main stage names:  14pt source -> ~6.5pt printed
#   Level 2 – sub-annotations:   12pt source -> ~5.6pt printed
#   Level 3 – branch labels:     11pt source -> ~5.2pt printed
#   Level 4 – footnotes:         10pt source -> ~4.7pt printed
#
# These are consistent with Nature figure conventions (6-8pt in figures).
# The key improvement: all text elements follow a strict 4-level hierarchy
# instead of ad-hoc sizes (previously 5.5/6.0/6.0/7.0).
# ---------------------------------------------------------------------------
FONT_MAIN = 14.0   # main pipeline box labels
FONT_SMALL = 12.0  # rejection boxes, move-type annotation
FONT_LABEL = 11.0  # branch / edge labels
FONT_ANNOT = 10.0  # above-box annotations, footnotes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def draw_box(ax, cx, cy, w, h, text, color=COLOR_MAIN_BOX,
             fontsize=FONT_MAIN, bold=False, linewidth=0.8,
             edgecolor=COLOR_EDGE, text_color=COLOR_TEXT, zorder=2):
    """Draw a rounded rectangle centred at (cx, cy)."""
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.04",
        facecolor=color, edgecolor=edgecolor,
        linewidth=linewidth, zorder=zorder,
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, color=text_color,
            zorder=zorder + 1, linespacing=1.2)
    return box


def draw_arrow(ax, x0, y0, x1, y1, color=COLOR_ARROW, lw=1.0, style="->"):
    """Draw a simple arrow."""
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                        connectionstyle="arc3,rad=0"),
        zorder=1,
    )


# ---------------------------------------------------------------------------
# Main figure -- horizontal layout (left to right)
# ---------------------------------------------------------------------------

def main():
    # Centralised font settings (consistent with figure_style.apply_paper_style)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
    })

    fig, ax = plt.subplots()

    # Coordinate system determined after content is placed; set_aspect removed
    # so that bbox_inches='tight' can crop effectively.
    ax.axis("off")

    # -------------------------------------------------------------------
    # Layout parameters
    # The figure native width is set to match the paper's \textwidth
    # (~7 in for 2-column spanning) so that font sizes in pt render
    # at their true printed size.  We decouple the data coordinate
    # system from the figure inches via set_size_inches at the end.
    # -------------------------------------------------------------------
    bw = 1.60        # main box width (scaled for 14pt text)
    bh = 0.68        # main box height
    bw_rej = 1.40    # rejection box width
    bh_rej = 0.55    # rejection box height
    gap_x = 2.05     # horizontal gap between box centres

    cy_main = 2.40                # centre y for main pipeline
    cy_rej = cy_main - 1.20      # centre y for rejection boxes (below)

    # Left margin: enough room so first box is well inside the figure
    x_start = 1.50

    stages = [
        ("Proposal\nGeneration", "proposal"),
        ("Parser\nNormalization", "parser"),
        ("Validator", "validator"),
        ("Voting\n(Social Stage)", "voting"),
        ("Application\n(Transactional)", "application"),
        ("Post-vote\nEffects", "postvote"),
        ("Victory\nCheck", "victory"),
    ]

    # Compute x positions
    x_positions = {}
    for i, (_, key) in enumerate(stages):
        x_positions[key] = x_start + i * gap_x

    # -------------------------------------------------------------------
    # Draw main pipeline boxes
    # -------------------------------------------------------------------
    for label, key in stages:
        color = COLOR_SUCCESS_BOX if key == "victory" else COLOR_MAIN_BOX
        draw_box(ax, x_positions[key], cy_main, bw, bh, label,
                 color=color, bold=True)

    # -------------------------------------------------------------------
    # Horizontal arrows between main pipeline boxes
    # -------------------------------------------------------------------
    keys = [k for _, k in stages]
    for i in range(len(keys) - 1):
        x_from = x_positions[keys[i]] + bw / 2
        x_to = x_positions[keys[i + 1]] - bw / 2
        draw_arrow(ax, x_from, cy_main, x_to, cy_main, lw=1.1)

    # -------------------------------------------------------------------
    # "adopted" label between voting -> application
    # -------------------------------------------------------------------
    mid_x_adopt = (x_positions["voting"] + x_positions["application"]) / 2
    ax.text(mid_x_adopt, cy_main + 0.12, "adopted",
            ha="center", va="bottom",
            fontsize=FONT_LABEL, color="#2A9D8F", fontstyle="italic")

    # -------------------------------------------------------------------
    # Annotations ABOVE main boxes
    # -------------------------------------------------------------------
    y_annot = cy_main + bh / 2 + 0.12

    annotations = {
        "proposal": "acting player",
        "parser": "typed move +\nENGINE_PATCH",
        "validator": "rule existence /\nimmutability / bounds",
        "voting": "Rule 203\nthreshold",
        "application": "rollback\non failure",
        "postvote": "dissent bonus /\npenalty / dice",
    }
    for key, text in annotations.items():
        ax.text(x_positions[key], y_annot, text,
                ha="center", va="bottom", fontsize=FONT_ANNOT,
                color="#666666", fontstyle="italic", linespacing=1.15)

    # -------------------------------------------------------------------
    # Move-type annotation box (above proposal box, top-right area)
    # -------------------------------------------------------------------
    annot_x = (x_positions["proposal"] + x_positions["parser"]) / 2
    annot_y = cy_main + bh / 2 + 0.95
    ax.text(annot_x, annot_y,
            "ADD / AMEND / REPEAL / TRANSMUTE",
            ha="center", va="center", fontsize=FONT_SMALL, color="#444444",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=COLOR_NOTE,
                      edgecolor="#CCCCCC", linewidth=0.5),
            zorder=3)

    # -------------------------------------------------------------------
    # Rejection / invalid branches (downward)
    # -------------------------------------------------------------------

    def draw_rejection_branch(key, box_text, label_text, label_color):
        """Draw a downward rejection branch from a main pipeline box."""
        x = x_positions[key]
        # Rejection box below
        draw_box(ax, x, cy_rej, bw_rej, bh_rej, box_text,
                 color=COLOR_BRANCH_BOX, fontsize=FONT_SMALL,
                 bold=False, linewidth=0.7)
        # Vertical arrow from main box to rejection box
        draw_arrow(ax,
                   x, cy_main - bh / 2,
                   x, cy_rej + bh_rej / 2,
                   color=label_color, lw=0.9)
        # Label beside arrow
        ax.text(x + 0.08, (cy_main - bh / 2 + cy_rej + bh_rej / 2) / 2,
                label_text,
                ha="left", va="center", fontsize=FONT_LABEL,
                color=label_color, fontstyle="italic", zorder=3)

    # Parser -> Judge-invalid (malformed)
    draw_rejection_branch("parser", "Judge-invalid\n(malformed)",
                          "malformed", "#BC4749")

    # Validator -> Judge-invalid (constitutional)
    draw_rejection_branch("validator", "Judge-invalid\n(constitutional)",
                          "invalid", "#BC4749")

    # Voting -> Vote-rejected
    draw_rejection_branch("voting", "Vote-rejected",
                          "rejected", "#C68642")

    # -------------------------------------------------------------------
    # Rule 212 annotation (bottom-right area)
    # -------------------------------------------------------------------
    note_x = (x_positions["application"] + x_positions["victory"]) / 2
    note_y = cy_rej - 0.10
    ax.text(
        note_x, note_y,
        "Rule 212 (Judge): declarative role only; failure classification\n"
        "is performed in-line by the validator + rule engine.",
        ha="center", va="top",
        fontsize=FONT_ANNOT, color="#777777", fontstyle="italic",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F8F8",
                  edgecolor="#CCCCCC", linewidth=0.5, alpha=0.85),
        zorder=3,
    )

    # -------------------------------------------------------------------
    # Tighten coordinate limits to actual content extent + small padding
    # -------------------------------------------------------------------
    x_min = x_positions["proposal"] - bw / 2 - 0.30
    x_max = x_positions["victory"] + bw / 2 + 0.30
    y_min = note_y - 0.60   # room for Rule 212 note text (va="top", 2 lines)
    y_max = annot_y + 0.30  # room above move-type box
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    # Set figure size so data coordinates map ~1:1 to inches
    content_w = x_max - x_min
    content_h = y_max - y_min
    fig.set_size_inches(content_w, content_h)
    ax.set_position([0, 0, 1, 1])  # axes fills entire figure

    # -------------------------------------------------------------------
    # Save as PNG, then auto-crop whitespace with Pillow
    # -------------------------------------------------------------------
    from PIL import Image
    import numpy as np

    from pathlib import Path as _Path
    _fig_dir = _Path(__file__).resolve().parent.parent / "figures"
    _fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(_fig_dir / "fig6_judgement_pipeline.png")
    dpi = 300
    fig.savefig(out_path, dpi=dpi, facecolor="white", edgecolor="none")
    print(f"Saved (pre-crop): {out_path}")
    plt.close(fig)

    # Auto-crop: find content bounding box and add uniform padding
    img = Image.open(out_path)
    arr = np.array(img.convert("L"))
    nonwhite = arr < 250
    rows = np.any(nonwhite, axis=1)
    cols = np.any(nonwhite, axis=0)
    top = int(np.argmax(rows))
    bottom = int(len(rows) - 1 - np.argmax(rows[::-1]))
    left = int(np.argmax(cols))
    right = int(len(cols) - 1 - np.argmax(cols[::-1]))
    h, w = arr.shape

    # Add uniform padding (~3% of content dimensions, minimum 15px)
    pad_x = max(15, int((right - left) * 0.03))
    pad_y = max(15, int((bottom - top) * 0.03))
    crop_left = max(0, left - pad_x)
    crop_top = max(0, top - pad_y)
    crop_right = min(w, right + pad_x + 1)
    crop_bottom = min(h, bottom + pad_y + 1)

    img_cropped = img.crop((crop_left, crop_top, crop_right, crop_bottom))
    img_cropped.save(out_path)

    # -------------------------------------------------------------------
    # Verify output dimensions and margins
    # -------------------------------------------------------------------
    final_arr = np.array(img_cropped.convert("L"))
    fh, fw = final_arr.shape
    print(f"Dimensions (final): {fw} x {fh} px")

    nonwhite2 = final_arr < 250
    rows2 = np.any(nonwhite2, axis=1)
    cols2 = np.any(nonwhite2, axis=0)
    t2 = int(np.argmax(rows2))
    b2 = int(fh - 1 - np.argmax(rows2[::-1]))
    l2 = int(np.argmax(cols2))
    r2 = int(fw - 1 - np.argmax(cols2[::-1]))
    print(f"Margins: L={l2/fw*100:.1f}%, R={(fw-1-r2)/fw*100:.1f}%, "
          f"T={t2/fh*100:.1f}%, B={(fh-1-b2)/fh*100:.1f}%")
    print(f"Content area: {(r2-l2)/fw*100:.1f}% x {(b2-t2)/fh*100:.1f}%")

    # Edge check: no content within 5px of border
    border = 5
    arr_rgb = np.array(img_cropped.convert("RGB"))
    edges = [
        arr_rgb[:border, :, :], arr_rgb[-border:, :, :],
        arr_rgb[:, :border, :], arr_rgb[:, -border:, :],
    ]
    edge_names = ["top", "bottom", "left", "right"]
    all_clear = True
    for name, edge in zip(edge_names, edges):
        non_white = (edge < 250).any(axis=-1).sum()
        if non_white > 0:
            print(f"WARNING: {non_white} non-white pixels in {name} 5px border")
            all_clear = False
    if all_clear:
        print("Edge check PASSED: no content within 5px of image border")


if __name__ == "__main__":
    main()
