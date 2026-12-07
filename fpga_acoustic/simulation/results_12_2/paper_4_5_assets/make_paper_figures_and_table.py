"""Create publication figures and an editable Word table from paired simulations.

Run the plotting and table commands with environments that provide matplotlib and
python-docx, respectively. Both outputs read the same SNR summary CSV.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
AZIMUTH_CSV = RESULTS / "azimuth" / "doa_sim_summary.csv"
SNR_CSV = RESULTS / "snr" / "doa_sim_summary_by_snr.csv"

METHODS = (
    ("cnn_srp_phat", "CNN-SRP-PHAT", "#1f77b4", "o", "-"),
    ("srp_phat", "SRP-PHAT", "#ff7f0e", "s", "--"),
    ("ico_doa", "IcoCNN", "#9467bd", "D", "-"),
    ("tdoa_gcc_phat", "TDOA-GCC-PHAT", "#2ca02c", "^", "-."),
)
SNRS = (-20, -15, -10, -5, 0, 5)


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
        stream.seek(0)
        delimiter = "\t" if "\t" in header else ","
        reader = csv.DictReader(stream, delimiter=delimiter)
        required = {"method", "snr_db", "rmse_ang_deg", "mae_ang_deg", "p95_ang_deg"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing required columns {sorted(missing)}; found {reader.fieldnames}")
        rows = list(reader)
        for row in rows:
            if row["method"] == "ico_cnn":
                row["method"] = "ico_doa"
        return rows


def validate_data(azimuth_rows: list[dict], snr_rows: list[dict]) -> None:
    names = {item[0] for item in METHODS}
    azimuth_keys = {(r["method"], float(r["az_true_deg"])) for r in azimuth_rows}
    azimuth_values = {float(r["az_true_deg"]) for r in azimuth_rows}
    snr_keys = {(r["method"], float(r["snr_db"])) for r in snr_rows}
    expected_azimuth = {(m, az) for m in names for az in azimuth_values}
    expected_snr = {(m, float(snr)) for m in names for snr in SNRS}
    if azimuth_keys != expected_azimuth or len(azimuth_rows) != len(expected_azimuth):
        raise ValueError("Azimuth summary must have one row per method and azimuth")
    if snr_keys != expected_snr or len(snr_rows) != len(expected_snr):
        raise ValueError("SNR summary must have one row per method and SNR")
    if {float(r["snr_db"]) for r in azimuth_rows} != {10.0}:
        raise ValueError("Expected azimuth experiment at 10 dB SNR")
    if {float(r["el_true_deg"]) for r in azimuth_rows} != {30.0}:
        raise ValueError("Expected azimuth experiment at 30 degree elevation")


def make_plots(azimuth_rows: list[dict], snr_rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, FixedLocator

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 11,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Angular RMSE is the same metric used in the Word table.
    fig, ax = plt.subplots(figsize=(9.1, 4.65))
    lines = []
    for key, label, color, marker, linestyle in METHODS:
        rows = sorted((r for r in azimuth_rows if r["method"] == key),
                      key=lambda r: float(r["az_true_deg"]))
        line, = ax.plot(
            [float(r["az_true_deg"]) for r in rows],
            [float(r["rmse_ang_deg"]) for r in rows],
            label=label, color=color, marker=marker, linestyle=linestyle,
            markersize=3.3, linewidth=1.45,
        )
        lines.append(line)
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("DOA RMSE (deg)")
    ax.set_xlim(-185, 175)
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(-180, 181, 30))
    ax.grid(True, color="#d9d9d9", linestyle="--", linewidth=0.65, alpha=0.8)
    ax.set_axisbelow(True)
    fig.legend(lines, [item[1] for item in METHODS], loc="upper center",
               bbox_to_anchor=(0.5, 0.985), ncol=4, frameon=True,
               borderaxespad=0.0, columnspacing=1.6, handlelength=2.2)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.84, bottom=0.15)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"azimuth_doa_rmse_four_methods.{extension}",
                    dpi=400, facecolor="white")
    plt.close(fig)

    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2, figsize=(10.7, 4.65),
        gridspec_kw={"width_ratios": (1.55, 1), "wspace": 0.22},
    )
    lines = []
    for key, label, color, marker, linestyle in METHODS:
        rows = sorted((r for r in snr_rows if r["method"] == key),
                      key=lambda r: float(r["snr_db"]))
        xs = [float(r["snr_db"]) for r in rows]
        ys = [float(r["rmse_ang_deg"]) for r in rows]
        line, = ax_full.plot(xs, ys, label=label, color=color, marker=marker,
                             linestyle=linestyle, markersize=4.2, linewidth=1.55)
        ax_zoom.plot(xs[-3:], ys[-3:], color=color, marker=marker,
                     linestyle=linestyle, markersize=4.2, linewidth=1.55)
        lines.append(line)
    ax_full.set_title("(a) Full SNR range", loc="left")
    ax_full.set_xlabel("SNR (dB)")
    ax_full.set_ylabel("DOA RMSE (deg)")
    ax_full.set_xticks(SNRS)
    ax_full.set_xlim(-21, 6)
    ax_full.set_ylim(0, 72)
    ax_full.grid(True, color="#d9d9d9", linestyle="--", linewidth=0.65, alpha=0.8)
    ax_full.set_axisbelow(True)
    ax_zoom.set_title("(b) Detail: −5 to 5 dB", loc="left")
    ax_zoom.set_xlabel("SNR (dB)")
    ax_zoom.set_ylabel("DOA RMSE (deg, log scale)")
    ax_zoom.set_xticks((-5, 0, 5))
    ax_zoom.set_xlim(-5.6, 5.6)
    ax_zoom.set_yscale("log")
    ax_zoom.set_ylim(0.15, 60)
    ax_zoom.yaxis.set_major_locator(FixedLocator((0.2, 0.5, 1, 2, 5, 10, 20, 50)))
    ax_zoom.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax_zoom.grid(True, which="major", color="#d9d9d9", linestyle="--",
                 linewidth=0.65, alpha=0.8)
    ax_zoom.set_axisbelow(True)
    fig.legend(lines, [item[1] for item in METHODS], loc="upper center",
               bbox_to_anchor=(0.5, 0.985), ncol=4, frameon=False,
               borderaxespad=0.0, columnspacing=2.0, handlelength=2.4)
    fig.subplots_adjust(left=0.076, right=0.985, top=0.79, bottom=0.16)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"snr_doa_rmse_full_and_detail_four_methods.{extension}",
                    dpi=400, facecolor="white")
    plt.close(fig)


def make_word_table(snr_rows: list[dict]) -> None:
    from docx import Document
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    by_key = {(r["method"], float(r["snr_db"])): r for r in snr_rows}
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin = sec.bottom_margin = Inches(0.65)
    sec.left_margin = sec.right_margin = Inches(0.72)
    sec.header_distance = sec.footer_distance = Inches(0.3)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.5)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0
    doc.styles["Title"].font.color.rgb = RGBColor(0, 0, 0)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(8)
    run = title.add_run("不同信噪比下的声源定位性能")
    run.font.name = "Microsoft YaHei"
    run.font.size = Pt(15)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0, 0, 0)

    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_after = Pt(7)
    cap = caption.add_run("表 8  不同信噪比下四种方法的三维 DOA 定位误差")
    cap.font.name = "Microsoft YaHei"
    cap.font.size = Pt(10)

    table = doc.add_table(rows=1 + len(SNRS) * len(METHODS), cols=5)
    table.autofit = False
    widths = (2.08, 0.75, 1.22, 1.22, 1.22)
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    def set_cell_text(cell, value, bold=False):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        r = p.add_run(value)
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)
        r.font.bold = bold

    for cell, label in zip(table.rows[0].cells,
                           ("Algorithm", "SNR/dB", "MAE/°", "RMSE/°", "P95 Error/°")):
        set_cell_text(cell, label, bold=True)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

    for group, snr in enumerate(SNRS):
        start = 1 + group * len(METHODS)
        for offset, (key, label, *_style) in enumerate(METHODS):
            row = table.rows[start + offset]
            data = by_key[(key, float(snr))]
            values = (label, str(snr) if offset == 0 else "",
                      f"{float(data['mae_ang_deg']):.3f}",
                      f"{float(data['rmse_ang_deg']):.3f}",
                      f"{float(data['p95_ang_deg']):.3f}")
            for cell, value in zip(row.cells, values):
                set_cell_text(cell, value)
        # One centered SNR value for the four corresponding algorithm rows.
        merged_snr = table.cell(start, 1).merge(table.cell(start + len(METHODS) - 1, 1))
        set_cell_text(merged_snr, str(snr))

    # Three-line table: top, header divider, bottom, plus subtle SNR group rules.
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        elem = OxmlElement(f"w:{edge}")
        elem.set(qn("w:val"), "single")
        elem.set(qn("w:sz"), "9")
        elem.set(qn("w:color"), "000000")
        borders.append(elem)
    tbl_pr.append(borders)

    def set_bottom_rule(row, size, color):
        for cell in row.cells:
            tc_pr = cell._tc.get_or_add_tcPr()
            cell_borders = tc_pr.find(qn("w:tcBorders"))
            if cell_borders is None:
                cell_borders = OxmlElement("w:tcBorders")
                tc_pr.append(cell_borders)
            edge = OxmlElement("w:bottom")
            edge.set(qn("w:val"), "single")
            edge.set(qn("w:sz"), str(size))
            edge.set(qn("w:color"), color)
            cell_borders.append(edge)

    set_bottom_rule(table.rows[0], 8, "000000")
    for group in range(len(SNRS) - 1):
        set_bottom_rule(table.rows[4 + group * 4], 4, "B8B8B8")

    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(8)
    text = note.add_run(
        "注：MAE、RMSE 和 P95 Error 均基于三维 DOA 角误差；每个信噪比、每种方法包含 200 次仿真。"
    )
    text.font.name = "Microsoft YaHei"
    text.font.size = Pt(8.5)
    doc.save(HERE / "table_8_four_methods_word_ready.docx")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    if not args.plots and not args.table:
        parser.error("Select --plots or --table")
    azimuth_rows = read_rows(AZIMUTH_CSV)
    snr_rows = read_rows(SNR_CSV)
    validate_data(azimuth_rows, snr_rows)
    HERE.mkdir(parents=True, exist_ok=True)
    if args.plots:
        make_plots(azimuth_rows, snr_rows)
    if args.table:
        make_word_table(snr_rows)
    print(f"Created outputs in {HERE}")


if __name__ == "__main__":
    main()
