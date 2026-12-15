import csv
from datetime import datetime
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


class ShiftReportColors:
  # Page & card surfaces
  BG_WINDOW = "#F5F7F9"
  BG_CARD = "#FFFFFF"
  BG_SOFT_CELL = "#F8FAFC"

  # Light gray for box borders/edges and secondary/muted text
  LIGHT_GRAY_BORDER = "#D8DEE6"
  LIGHT_GRAY_TEXT = "#64748B"

  # Dark gray for bold headings, KPI values, and primary labels
  DARK_GRAY_BOLD = "#1E293B"

  # Dark blue for primary accents
  DARK_BLUE_GRAPH = "#1D4ED8"

  # Green for passed status text ("✓ PASSED", "Closed")
  GREEN_PASSED = "#16A34A"

  # Dark red for fail status and alerts
  DARK_RED_FAIL = "#DC2626"
  DARK_RED_GRAPH = "#B91C1C"

  # Orange for warning / open action items ("Open", "Amber")
  ORANGE_ACCENT = "#EA580C"

  # Second green for secondary positive / target pass indicators
  GREEN_SECONDARY = "#15803D"


def _analyze_inspection_csv(csv_path: str) -> dict:
  """Parses the inspection CSV and computes all automated report metrics."""
  with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

  if not rows:
    raise ValueError("The selected CSV file is empty.")

  total = len(rows)
  ok_count = 0
  def_count = 0

  tp = fn = fp = tn = 0
  audited_count = 0

  latencies = []
  cycles = []
  failed_rejects = 0
  first_date = ""

  for idx, row in enumerate(rows):
    ts = (row.get("timestamp") or "").strip()
    if idx == 0 and ts:
      first_date = ts.split(" ")[0].split("T")[0]

    decision = (row.get("decision") or "").strip().upper()
    true_label = (row.get("true_label") or "").strip().upper()
    reject_exec = (row.get("reject_executed") or "").strip().upper()

    is_def = decision in ("DEF", "DEF_FRONT", "FAIL", "1")
    if is_def:
      def_count += 1
      if reject_exec in ("N", "NO", "FALSE", "0"):
        failed_rejects += 1
    else:
      ok_count += 1

    # Confusion matrix where ground truth is available
    if true_label:
      audited_count += 1
      actual_def = true_label in ("DEF", "DEF_FRONT", "FAIL", "1")
      if actual_def and is_def:
        tp += 1
      elif actual_def and not is_def:
        fn += 1
      elif not actual_def and is_def:
        fp += 1
      else:
        tn += 1

    try:
      if row.get("latency_ms") not in (None, ""):
        latencies.append(float(row["latency_ms"]))
    except ValueError:
      pass

    try:
      if row.get("robot_cycle_s") not in (None, ""):
        cycles.append(float(row["robot_cycle_s"]))
    except ValueError:
      pass

  reject_rate = (def_count / total * 100.0) if total else 0.0
  fpy = (ok_count / total * 100.0) if total else 0.0
  ppm = round((def_count / total) * 1_000_000) if total else 0

  avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
  avg_cycle = (sum(cycles) / len(cycles)) if cycles else 0.0

  recall = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
  specificity = (tn / (tn + fp) * 100.0) if (tn + fp) else 0.0
  accuracy = ((tp + tn) / audited_count * 100.0) if audited_count else 0.0
  missed_defect_rate = (fn / audited_count * 100.0) if audited_count else 0.0

  return {
      "csv_date": first_date,
      "total_produced": total,
      "accepted_ok": ok_count,
      "rejected_def": def_count,
      "reject_rate": reject_rate,
      "fpy": fpy,
      "ppm": ppm,
      "avg_latency": avg_latency,
      "avg_cycle": avg_cycle,
      "failed_rejects": failed_rejects,
      "audited_count": audited_count,
      "tp": tp,
      "fn": fn,
      "fp": fp,
      "tn": tn,
      "recall": recall,
      "specificity": specificity,
      "accuracy": accuracy,
      "missed_defect_rate": missed_defect_rate,
  }


def _build_report_pdf(output_path: str, user_data: dict, metrics: dict) -> None:
  """Generates the End-of-Shift Quality Inspection Report PDF without graphics."""
  c = ShiftReportColors

  doc = SimpleDocTemplate(
      output_path,
      pagesize=A4,
      leftMargin=14 * mm,
      rightMargin=14 * mm,
      topMargin=12 * mm,
      bottomMargin=12 * mm,
  )

  styles = getSampleStyleSheet()
  title_style = ParagraphStyle(
      "ReportTitle",
      parent=styles["Heading1"],
      fontName="Helvetica-Bold",
      fontSize=15,
      textColor=colors.HexColor(c.DARK_GRAY_BOLD),
      spaceAfter=8,
  )
  section_style = ParagraphStyle(
      "SectionHeader",
      parent=styles["Heading3"],
      fontName="Helvetica-Bold",
      fontSize=9.5,
      textColor=colors.HexColor(c.DARK_GRAY_BOLD),
      spaceBefore=2,
      spaceAfter=5,
  )
  muted_lbl = ParagraphStyle(
      "MutedLabel",
      parent=styles["Normal"],
      fontName="Helvetica",
      fontSize=7.5,
      textColor=colors.HexColor(c.LIGHT_GRAY_TEXT),
      leading=9.5,
  )
  bold_val = ParagraphStyle(
      "BoldVal",
      parent=styles["Normal"],
      fontName="Helvetica-Bold",
      fontSize=8.8,
      textColor=colors.HexColor(c.DARK_GRAY_BOLD),
      leading=11,
  )
  kpi_val = ParagraphStyle(
      "KpiVal",
      parent=styles["Normal"],
      fontName="Helvetica-Bold",
      fontSize=12.5,
      textColor=colors.HexColor(c.DARK_GRAY_BOLD),
      leading=15,
  )
  body_text = ParagraphStyle(
      "BodyTextCustom",
      parent=styles["Normal"],
      fontName="Helvetica",
      fontSize=8.2,
      textColor=colors.HexColor(c.DARK_GRAY_BOLD),
      leading=11.5,
  )

  border_col = colors.HexColor(c.LIGHT_GRAY_BORDER)
  card_bg = colors.HexColor(c.BG_CARD)
  soft_bg = colors.HexColor(c.BG_SOFT_CELL)

  story = []
  story.append(
      Paragraph("END-OF-SHIFT QUALITY INSPECTION REPORT", title_style)
  )

  # 1. Header Metadata Box
  calib_passed = user_data["calibration"].upper() == "PASSED"
  calib_color = c.GREEN_PASSED if calib_passed else c.DARK_RED_FAIL
  calib_symbol = "✓ PASSED" if calib_passed else f"✕ {user_data['calibration']}"

  meta_data = [
      [
          Paragraph("Date", muted_lbl),
          Paragraph("Shift", muted_lbl),
          Paragraph("Line", muted_lbl),
          Paragraph("Batch / Lot ID", muted_lbl),
      ],
      [
          Paragraph(
              user_data["date"] or metrics["csv_date"] or "—", bold_val
          ),
          Paragraph(user_data["shift"] or "—", bold_val),
          Paragraph(user_data["line"] or "—", bold_val),
          Paragraph(user_data["batch_id"] or "—", bold_val),
      ],
      [
          Paragraph("Part Code", muted_lbl),
          Paragraph("Operator", muted_lbl),
          Paragraph("AI Model", muted_lbl),
          Paragraph("Calibration Check", muted_lbl),
      ],
      [
          Paragraph(user_data["part_code"] or "—", bold_val),
          Paragraph(user_data["operator"] or "—", bold_val),
          Paragraph(user_data["ai_model"] or "—", bold_val),
          Paragraph(
              f'<font color="{calib_color}"><b>{calib_symbol}</b></font>',
              bold_val,
          ),
      ],
  ]
  meta_table = Table(meta_data, colWidths=[45.5 * mm] * 4)
  meta_table.setStyle(
      TableStyle([
          ("BOX", (0, 0), (-1, -1), 0.8, border_col),
          ("BACKGROUND", (0, 0), (-1, -1), card_bg),
          ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 8),
          ("RIGHTPADDING", (0, 0), (-1, -1), 8),
          ("TOPPADDING", (0, 2), (-1, 2), 6),
      ])
  )
  story.append(meta_table)
  story.append(Spacer(1, 7))

  # 2. Six KPI Summary Boxes
  target_rej = user_data["target_reject_rate"]
  rej_exceeded = False
  try:
    rej_exceeded = metrics["reject_rate"] > float(target_rej)
  except ValueError:
    pass

  rej_color = c.DARK_RED_FAIL if rej_exceeded else c.DARK_GRAY_BOLD
  fpy_color = c.GREEN_SECONDARY if not rej_exceeded else c.DARK_GRAY_BOLD

  kpi_cells = [
      [
          Paragraph("Total Produced", muted_lbl),
          Paragraph("Accepted / OK", muted_lbl),
          Paragraph("Rejected / DEF", muted_lbl),
          Paragraph("Reject Rate", muted_lbl),
          Paragraph("FPY", muted_lbl),
          Paragraph("Defect Level", muted_lbl),
      ],
      [
          Paragraph(f"{metrics['total_produced']:,}", kpi_val),
          Paragraph(
              f'<font color="{c.GREEN_PASSED}">{metrics["accepted_ok"]:,}</font>',
              kpi_val,
          ),
          Paragraph(
              f'<font color="{c.DARK_RED_FAIL}">{metrics["rejected_def"]:,}</font>',
              kpi_val,
          ),
          Paragraph(
              f'<font color="{rej_color}">{metrics["reject_rate"]:.2f}%</font>',
              kpi_val,
          ),
          Paragraph(
              f'<font color="{fpy_color}">{metrics["fpy"]:.2f}%</font>',
              kpi_val,
          ),
          Paragraph(f"{metrics['ppm']:,}", kpi_val),
      ],
      [
          Paragraph("", muted_lbl),
          Paragraph("", muted_lbl),
          Paragraph("", muted_lbl),
          Paragraph(f"Target ≤{target_rej}%", muted_lbl),
          Paragraph("", muted_lbl),
          Paragraph("PPM", muted_lbl),
      ],
  ]
  kpi_table = Table(kpi_cells, colWidths=[30.33 * mm] * 6)
  kpi_table.setStyle(
      TableStyle([
          ("GRID", (0, 0), (-1, -1), 0.8, border_col),
          ("LINEABOVE", (0, 1), (-1, 2), 0, card_bg),
          ("LINEBELOW", (0, 0), (-1, 1), 0, card_bg),
          ("BACKGROUND", (0, 0), (-1, -1), card_bg),
          ("LEFTPADDING", (0, 0), (-1, -1), 6),
          ("RIGHTPADDING", (0, 0), (-1, -1), 6),
          ("TOPPADDING", (0, 0), (-1, 0), 5),
          ("BOTTOMPADDING", (0, 2), (-1, 2), 5),
      ])
  )
  story.append(kpi_table)
  story.append(Spacer(1, 7))

  # 3. System Reliability Card (Full width since graphics are excluded)
  amber_cnt = user_data["amber_alarms"] or "0"
  red_cnt = user_data["red_alarms"] or "0"
  rel_lines = [
      Paragraph("System Reliability", section_style),
      Paragraph(
          f"Avg latency: <b>{metrics['avg_latency']:.1f} ms</b> (limit"
          f" {user_data['latency_limit']} ms)",
          body_text,
      ),
      Paragraph(
          f"Avg robot cycle: <b>{metrics['avg_cycle']:.2f} s</b> (limit"
          f" {user_data['cycle_limit']} s)",
          body_text,
      ),
      Paragraph(
          "Failed rejects (reject_executed = N):"
          f" <b>{metrics['failed_rejects']} parts</b>",
          body_text,
      ),
      Paragraph(
          f"Quality downtime: <b>{user_data['downtime_min']} min</b>", body_text
      ),
      Paragraph(
          "Alarms:"
          f' <b><font color="{c.ORANGE_ACCENT}">{amber_cnt} Amber</font> /'
          f' <font color="{c.DARK_RED_FAIL}">{red_cnt} Red</font></b>',
          body_text,
      ),
  ]
  rel_table = Table([[item] for item in rel_lines], colWidths=[182 * mm])
  rel_table.setStyle(
      TableStyle([
          ("BOX", (0, 0), (-1, -1), 0.8, border_col),
          ("BACKGROUND", (0, 0), (-1, -1), card_bg),
          ("LEFTPADDING", (0, 0), (-1, -1), 10),
          ("RIGHTPADDING", (0, 0), (-1, -1), 10),
          ("TOPPADDING", (0, 0), (-1, 0), 6),
          ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
          ("TOPPADDING", (0, 1), (-1, -1), 1.5),
          ("BOTTOMPADDING", (0, 0), (-1, -2), 1.5),
      ])
  )
  story.append(rel_table)
  story.append(Spacer(1, 7))

  # 4. Two-Column Row: Validation Sample Confusion Matrix + Cost of Poor Quality (COPQ)
  subgroup_txt = user_data["subgroup_info"] or "audited rows"
  cm_inner = Table(
      [
          [
              "",
              Paragraph("<b>System: DEF</b>", body_text),
              Paragraph("<b>System: OK</b>", body_text),
          ],
          [
              Paragraph("<b>Actual DEF</b>", body_text),
              Paragraph(f"<b>TP = {metrics['tp']}</b>", body_text),
              Paragraph(
                  f"<b>FN = {metrics['fn']}</b> (Type II miss)", body_text
              ),
          ],
          [
              Paragraph("<b>Actual OK</b>", body_text),
              Paragraph(
                  f"<b>FP = {metrics['fp']}</b> (Type I false alarm)",
                  body_text,
              ),
              Paragraph(f"<b>TN = {metrics['tn']}</b>", body_text),
          ],
      ],
      colWidths=[24 * mm, 33 * mm, 33 * mm],
  )
  cm_inner.setStyle(
      TableStyle([
          ("BACKGROUND", (1, 0), (2, 0), soft_bg),
          ("BACKGROUND", (1, 1), (2, 2), soft_bg),
          ("GRID", (1, 0), (2, 2), 1.2, card_bg),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 4),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
          ("LEFTPADDING", (0, 0), (-1, -1), 5),
      ])
  )

  left_box = Table(
      [
          [
              Paragraph(
                  "Validation Sample · Confusion Matrix"
                  f" (n = {metrics['audited_count']} audited, {subgroup_txt})",
                  section_style,
              )
          ],
          [cm_inner],
          [
              Paragraph(
                  f"<b>Recall: {metrics['recall']:.1f}% | Specificity:"
                  f" {metrics['specificity']:.1f}% | Accuracy:"
                  f" {metrics['accuracy']:.1f}% | Est. Missed Defect Rate:"
                  f" {metrics['missed_defect_rate']:.1f}%</b>",
                  body_text,
              )
          ],
      ],
      colWidths=[94 * mm],
  )
  left_box.setStyle(
      TableStyle([
          ("BOX", (0, 0), (-1, -1), 0.8, border_col),
          ("BACKGROUND", (0, 0), (-1, -1), card_bg),
          ("LEFTPADDING", (0, 0), (-1, -1), 8),
          ("RIGHTPADDING", (0, 0), (-1, -1), 8),
          ("TOPPADDING", (0, 0), (-1, -1), 6),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
      ])
  )

  c1 = float(user_data["type1_cost"] or 0)
  c2 = float(user_data["type2_cost"] or 0)
  total_t1 = metrics["fp"] * c1
  total_t2 = metrics["fn"] * c2
  total_copq = total_t1 + total_t2
  per_part_copq = (
      (total_copq / metrics["audited_count"]) if metrics["audited_count"] else 0.0
  )

  right_box = Table(
      [
          [Paragraph("Cost of Poor Quality (COPQ)", section_style)],
          [Paragraph("Unit costs from the ROI model:", body_text)],
          [
              Paragraph(
                  f"Type I (scrap/rework): {metrics['fp']} × €{c1:g} ="
                  f" <b>€{total_t1:,.2f}</b>",
                  body_text,
              )
          ],
          [
              Paragraph(
                  f"Type II (warranty/escape): {metrics['fn']} × €{c2:g} ="
                  f" <b>€{total_t2:,.2f}</b>",
                  body_text,
              )
          ],
          [
              Paragraph(
                  f"Audit-sample COPQ: <b>€{total_copq:,.2f}</b>"
                  f" (≈ €{per_part_copq:.2f} / part)",
                  body_text,
              )
          ],
      ],
      colWidths=[84 * mm],
  )
  right_box.setStyle(
      TableStyle([
          ("BOX", (0, 0), (-1, -1), 0.8, border_col),
          ("BACKGROUND", (0, 0), (-1, -1), card_bg),
          ("LEFTPADDING", (0, 0), (-1, -1), 8),
          ("RIGHTPADDING", (0, 0), (-1, -1), 8),
          ("TOPPADDING", (0, 0), (-1, 0), 6),
          ("BOTTOMPADDING", (0, -1), (-1, -1), 6),
          ("TOPPADDING", (0, 1), (-1, -1), 2.5),
          ("BOTTOMPADDING", (0, 0), (-1, -2), 2.5),
      ])
  )

  two_col = Table([[left_box, "", right_box]], colWidths=[94 * mm, 4 * mm, 84 * mm])
  two_col.setStyle(
      TableStyle([
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 0),
          ("RIGHTPADDING", (0, 0), (-1, -1), 0),
          ("TOPPADDING", (0, 0), (-1, -1), 0),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
      ])
  )
  story.append(two_col)
  story.append(Spacer(1, 7))

  # 5. CAPA / Action Log Box
  capa_rows = [[
      Paragraph("<b>Time</b>", body_text),
      Paragraph("<b>Issue</b>", body_text),
      Paragraph("<b>Root Cause / Action</b>", body_text),
      Paragraph("<b>Owner</b>", body_text),
      Paragraph("<b>Status</b>", body_text),
  ]]
  for item in user_data["capa_entries"]:
    st = item["status"]
    st_color = (
        c.GREEN_PASSED
        if st.lower() == "closed"
        else c.ORANGE_ACCENT
    )
    capa_rows.append([
        Paragraph(item["time"] or "—", body_text),
        Paragraph(item["issue"] or "—", body_text),
        Paragraph(item["action"] or "—", body_text),
        Paragraph(item["owner"] or "—", body_text),
        Paragraph(
            f'<font color="{st_color}"><b>{st}</b></font>', body_text
        ),
    ])

  capa_table = Table(
      capa_rows, colWidths=[16 * mm, 42 * mm, 66 * mm, 30 * mm, 20 * mm]
  )
  capa_table.setStyle(
      TableStyle([
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 0),
          ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
      ])
  )

  capa_box = Table(
      [[Paragraph("CAPA / Action Log", section_style)], [capa_table]],
      colWidths=[182 * mm],
  )
  capa_box.setStyle(
      TableStyle([
          ("BOX", (0, 0), (-1, -1), 0.8, border_col),
          ("BACKGROUND", (0, 0), (-1, -1), card_bg),
          ("LEFTPADDING", (0, 0), (-1, -1), 8),
          ("RIGHTPADDING", (0, 0), (-1, -1), 8),
          ("TOPPADDING", (0, 0), (-1, -1), 6),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
      ])
  )
  story.append(capa_box)
  story.append(Spacer(1, 7))

  # 6. Sign-Off Boxes (Shift Supervisor & Quality Engineer)
  sup_box = Table(
      [
          [Paragraph("Shift Supervisor", section_style)],
          [
              Paragraph(
                  "Name: ___________________ &nbsp;&nbsp; Signature:"
                  " ________________",
                  body_text,
              )
          ],
          [Paragraph("Date: _______________", body_text)],
      ],
      colWidths=[89 * mm],
  )
  sup_box.setStyle(
      TableStyle([
          ("BOX", (0, 0), (-1, -1), 0.8, border_col),
          ("BACKGROUND", (0, 0), (-1, -1), card_bg),
          ("LEFTPADDING", (0, 0), (-1, -1), 8),
          ("RIGHTPADDING", (0, 0), (-1, -1), 8),
          ("TOPPADDING", (0, 0), (-1, 0), 6),
          ("TOPPADDING", (0, 1), (-1, 1), 3),
          ("TOPPADDING", (0, 2), (-1, 2), 4),
          ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
      ])
  )

  eng_box = Table(
      [
          [Paragraph("Quality Engineer", section_style)],
          [
              Paragraph(
                  "Name: ___________________ &nbsp;&nbsp; Signature:"
                  " ________________",
                  body_text,
              )
          ],
          [Paragraph("Date: _______________", body_text)],
      ],
      colWidths=[89 * mm],
  )
  eng_box.setStyle(
      TableStyle([
          ("BOX", (0, 0), (-1, -1), 0.8, border_col),
          ("BACKGROUND", (0, 0), (-1, -1), card_bg),
          ("LEFTPADDING", (0, 0), (-1, -1), 8),
          ("RIGHTPADDING", (0, 0), (-1, -1), 8),
          ("TOPPADDING", (0, 0), (-1, 0), 6),
          ("TOPPADDING", (0, 1), (-1, 1), 3),
          ("TOPPADDING", (0, 2), (-1, 2), 4),
          ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
      ])
  )

  sign_row = Table([[sup_box, "", eng_box]], colWidths=[89 * mm, 4 * mm, 89 * mm])
  sign_row.setStyle(
      TableStyle([
          ("LEFTPADDING", (0, 0), (-1, -1), 0),
          ("RIGHTPADDING", (0, 0), (-1, -1), 0),
          ("TOPPADDING", (0, 0), (-1, -1), 0),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
      ])
  )
  story.append(sign_row)
  story.append(Spacer(1, 6))

  # 7. Footer Note
  story.append(
      Paragraph(
          f"Data source ({os.path.basename(user_data['csv_path'])}): timestamp,"
          " part_id, true_label, decision, confidence_score, latency_ms,"
          " reject_executed, robot_cycle_s",
          muted_lbl,
      )
  )

  doc.build(story)


def generate_shift_report(parent: tk.Misc | None = None) -> None:
  """Opens a Tkinter form to collect manual report inputs and CSV path,

  analyzes the CSV file, and exports the End-of-Shift Quality Inspection
  Report PDF.
  """
  c = ShiftReportColors
  win = tk.Toplevel(parent) if parent else tk.Tk()
  win.title("End-of-Shift Quality Inspection Report Generator")
  win.configure(bg=c.BG_WINDOW)
  win.geometry("760x720")

  # Scrollable container
  outer = tk.Frame(win, bg=c.BG_WINDOW)
  outer.pack(fill=tk.BOTH, expand=True)

  canvas = tk.Canvas(outer, bg=c.BG_WINDOW, highlightthickness=0)
  scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
  form_frame = tk.Frame(canvas, bg=c.BG_WINDOW, padx=16, pady=12)

  form_frame.bind(
      "<Configure>",
      lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
  )
  canvas.create_window((0, 0), window=form_frame, anchor="nw")
  canvas.configure(yscrollcommand=scrollbar.set)

  canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
  scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

  tk.Label(
      form_frame,
      text="END-OF-SHIFT QUALITY INSPECTION REPORT",
      font=("Segoe UI", 13, "bold"),
      fg=c.DARK_GRAY_BOLD,
      bg=c.BG_WINDOW,
  ).pack(anchor="w", pady=(0, 10))

  def make_card(title: str) -> tk.Frame:
    card = tk.Frame(
        form_frame,
        bg=c.BG_CARD,
        highlightbackground=c.LIGHT_GRAY_BORDER,
        highlightthickness=1,
        padx=12,
        pady=10,
    )
    card.pack(fill=tk.X, pady=(0, 10))
    tk.Label(
        card,
        text=title,
        font=("Segoe UI", 10, "bold"),
        fg=c.DARK_GRAY_BOLD,
        bg=c.BG_CARD,
    ).pack(anchor="w", pady=(0, 6))
    body = tk.Frame(card, bg=c.BG_CARD)
    body.pack(fill=tk.X)
    return body

  def add_field(parent_grid, row, col, label, default=""):
    tk.Label(
        parent_grid,
        text=label,
        font=("Segoe UI", 8),
        fg=c.LIGHT_GRAY_TEXT,
        bg=c.BG_CARD,
    ).grid(row=row * 2, column=col, sticky="w", padx=4, pady=(2, 0))
    var = tk.StringVar(value=default)
    entry = tk.Entry(
        parent_grid,
        textvariable=var,
        font=("Segoe UI", 9),
        fg=c.DARK_GRAY_BOLD,
        bg=c.BG_SOFT_CELL,
        relief="solid",
        bd=1,
        width=22,
    )
    entry.grid(row=row * 2 + 1, column=col, sticky="ew", padx=4, pady=(0, 4))
    return var

  # Card 1: Shift & Line Metadata
  meta_grid = make_card("1. Shift & Line Metadata")
  for col_i in range(4):
    meta_grid.columnconfigure(col_i, weight=1)

  v_date = add_field(
      meta_grid,
      0,
      0,
      "Date (blank = from CSV)",
      datetime.now().strftime("%Y-%m-%d"),
  )
  v_shift = add_field(meta_grid, 0, 1, "Shift", "Shift A — 8 hrs")
  v_line = add_field(meta_grid, 0, 2, "Line", "Line 1 Casting")
  v_batch = add_field(meta_grid, 0, 3, "Batch / Lot ID", "LOT-2026-1122A")

  v_part = add_field(meta_grid, 1, 0, "Part Code", "MC-402")
  v_operator = add_field(meta_grid, 1, 1, "Operator", "A. Yilmaz")
  v_model = add_field(meta_grid, 1, 2, "AI Model", "ResNet18 v1.0")

  tk.Label(
      meta_grid,
      text="Calibration Check",
      font=("Segoe UI", 8),
      fg=c.LIGHT_GRAY_TEXT,
      bg=c.BG_CARD,
  ).grid(row=2, column=3, sticky="w", padx=4, pady=(2, 0))
  v_calib = tk.StringVar(value="PASSED")
  calib_box = ttk.Combobox(
      meta_grid,
      textvariable=v_calib,
      values=["PASSED", "FAILED"],
      state="readonly",
      width=19,
  )
  calib_box.grid(row=3, column=3, sticky="ew", padx=4, pady=(0, 4))

  # Card 2: Thresholds, Reliability & COPQ Parameters
  param_grid = make_card("2. Targets, System Limits & COPQ Unit Costs")
  for col_i in range(4):
    param_grid.columnconfigure(col_i, weight=1)

  v_target_rej = add_field(param_grid, 0, 0, "Target Reject Rate (%)", "6.8")
  v_lat_lim = add_field(param_grid, 0, 1, "Latency Limit (ms)", "40")
  v_cyc_lim = add_field(param_grid, 0, 2, "Robot Cycle Limit (s)", "0.83")
  v_downtime = add_field(param_grid, 0, 3, "Quality Downtime (min)", "12")

  v_amber = add_field(param_grid, 1, 0, "Amber Alarms Count", "1")
  v_red = add_field(param_grid, 1, 1, "Red Alarms Count", "0")
  v_t1_cost = add_field(param_grid, 1, 2, "Type I Cost (€/part)", "3")
  v_t2_cost = add_field(param_grid, 1, 3, "Type II Cost (€/part)", "30")

  v_subgroups = add_field(
      param_grid, 2, 0, "Audit Subgroup Info", "20 subgroups × 25"
  )

  # Card 3: CAPA / Action Log Entries
  capa_frame = make_card("3. CAPA / Action Log")
  capa_rows_widgets = []

  headers = ["Time", "Issue", "Root Cause / Action", "Owner", "Status"]
  hdr_row = tk.Frame(capa_frame, bg=c.BG_CARD)
  hdr_row.pack(fill=tk.X)
  for idx, h_text in enumerate(headers):
    tk.Label(
        hdr_row,
        text=h_text,
        font=("Segoe UI", 8, "bold"),
        fg=c.LIGHT_GRAY_TEXT,
        bg=c.BG_CARD,
        width=[8, 22, 32, 14, 10][idx],
        anchor="w",
    ).pack(side=tk.LEFT, padx=2)

  rows_container = tk.Frame(capa_frame, bg=c.BG_CARD)
  rows_container.pack(fill=tk.X)

  def add_capa_row(t="", iss="", act="", own="", st="Open"):
    r_frame = tk.Frame(rows_container, bg=c.BG_CARD)
    r_frame.pack(fill=tk.X, pady=2)
    vt = tk.StringVar(value=t)
    vi = tk.StringVar(value=iss)
    va = tk.StringVar(value=act)
    vo = tk.StringVar(value=own)
    vs = tk.StringVar(value=st)

    for var, w in [(vt, 8), (vi, 22), (va, 32), (vo, 14)]:
      tk.Entry(
          r_frame,
          textvariable=var,
          font=("Segoe UI", 9),
          fg=c.DARK_GRAY_BOLD,
          bg=c.BG_SOFT_CELL,
          relief="solid",
          bd=1,
          width=w,
      ).pack(side=tk.LEFT, padx=2)

    ttk.Combobox(
        r_frame,
        textvariable=vs,
        values=["Open", "Closed"],
        state="readonly",
        width=8,
    ).pack(side=tk.LEFT, padx=2)
    capa_rows_widgets.append((vt, vi, va, vo, vs))

  add_capa_row(
      "13:05",
      "Amber alert (reject rate spike)",
      "Lighting/lens check; lens cleaned, golden sample re-run",
      "Maintenance",
      "Closed",
  )
  add_capa_row(
      "14:10",
      "Porosity spike",
      "Furnace temperature check; verify melt temperature log",
      "Production",
      "Open",
  )

  tk.Button(
      capa_frame,
      text="+ Add CAPA Row",
      command=lambda: add_capa_row(),
      font=("Segoe UI", 8, "bold"),
      fg=c.DARK_BLUE_GRAPH,
      bg=c.BG_SOFT_CELL,
      relief="solid",
      bd=1,
      padx=8,
      pady=2,
  ).pack(anchor="w", pady=(6, 0))

  # Card 4: Sign-Offs
  sign_grid = make_card("4. Sign-Offs")
  for col_i in range(4):
    sign_grid.columnconfigure(col_i, weight=1)

  # Card 5: CSV File Input & Output Path
  file_frame = make_card("5. Inspection CSV Input & Report Output")
  csv_row = tk.Frame(file_frame, bg=c.BG_CARD)
  csv_row.pack(fill=tk.X, pady=2)

  v_csv_path = tk.StringVar()
  tk.Label(
      csv_row,
      text="CSV Path:",
      font=("Segoe UI", 9, "bold"),
      fg=c.DARK_GRAY_BOLD,
      bg=c.BG_CARD,
      width=11,
      anchor="w",
  ).pack(side=tk.LEFT)
  tk.Entry(
      csv_row,
      textvariable=v_csv_path,
      font=("Segoe UI", 9),
      fg=c.DARK_GRAY_BOLD,
      bg=c.BG_SOFT_CELL,
      relief="solid",
      bd=1,
  ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

  def browse_csv():
    path = filedialog.askopenfilename(
        parent=win,
        title="Select Inspection CSV File",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
    )
    if path:
      v_csv_path.set(path)

  tk.Button(
      csv_row,
      text="Browse CSV...",
      command=browse_csv,
      font=("Segoe UI", 9, "bold"),
      fg=c.DARK_GRAY_BOLD,
      bg=c.BG_SOFT_CELL,
      relief="solid",
      bd=1,
      padx=10,
  ).pack(side=tk.LEFT)

  # Submit & Generate PDF
  def on_generate():
    csv_path = v_csv_path.get().strip()
    if not csv_path or not os.path.isfile(csv_path):
      messagebox.showerror(
          "Missing CSV",
          "Please enter or browse a valid CSV file path.",
          parent=win,
      )
      return

    save_path = filedialog.asksaveasfilename(
        parent=win,
        title="Save End-of-Shift Report",
        defaultextension=".pdf",
        initialfile=f"Shift_Report_{v_batch.get().strip() or 'Output'}.pdf",
        filetypes=[("PDF Document", "*.pdf")],
    )
    if not save_path:
      return

    try:
      metrics = _analyze_inspection_csv(csv_path)
      capa_entries = [
          {
              "time": vt.get().strip(),
              "issue": vi.get().strip(),
              "action": va.get().strip(),
              "owner": vo.get().strip(),
              "status": vs.get().strip(),
          }
          for vt, vi, va, vo, vs in capa_rows_widgets
          if any(x.get().strip() for x in (vt, vi, va, vo))
      ]

      user_data = {
          "date": v_date.get().strip(),
          "shift": v_shift.get().strip(),
          "line": v_line.get().strip(),
          "batch_id": v_batch.get().strip(),
          "part_code": v_part.get().strip(),
          "operator": v_operator.get().strip(),
          "ai_model": v_model.get().strip(),
          "calibration": v_calib.get().strip(),
          "target_reject_rate": v_target_rej.get().strip() or "6.8",
          "latency_limit": v_lat_lim.get().strip() or "40",
          "cycle_limit": v_cyc_lim.get().strip() or "0.83",
          "downtime_min": v_downtime.get().strip() or "0",
          "amber_alarms": v_amber.get().strip() or "0",
          "red_alarms": v_red.get().strip() or "0",
          "type1_cost": v_t1_cost.get().strip() or "0",
          "type2_cost": v_t2_cost.get().strip() or "0",
          "subgroup_info": v_subgroups.get().strip(),
          "capa_entries": capa_entries,
          "csv_path": csv_path,
      }

      _build_report_pdf(save_path, user_data, metrics)
      messagebox.showinfo(
          "Report Generated",
          f"End-of-Shift Quality Inspection Report saved to:\n{save_path}",
          parent=win,
      )
      win.destroy()
    except Exception as exc:
      messagebox.showerror("Generation Error", str(exc), parent=win)

  tk.Button(
      form_frame,
      text="Analyze CSV & Generate Report PDF",
      command=on_generate,
      font=("Segoe UI", 10, "bold"),
      fg="#FFFFFF",
      bg=c.DARK_BLUE_GRAPH,
      activebackground=c.DARK_GRAY_BOLD,
      activeforeground="#FFFFFF",
      relief="flat",
      padx=16,
      pady=8,
  ).pack(anchor="e", pady=(4, 12))

  if parent is None:
    win.mainloop()


if __name__ == "__main__":
  generate_shift_report()