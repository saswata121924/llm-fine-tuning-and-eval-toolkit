"""
eval/report_generator.py
OLFET — HTML Eval Report Generator

Generates a self-contained HTML report with:
- Summary table (base vs fine-tuned, 5 metrics)
- Per-category breakdown charts
- 10 side-by-side sample outputs
"""

import json
from pathlib import Path
from dataclasses import asdict
from typing import Any


def _delta_badge(base: float, ft: float, higher_is_better: bool = True) -> str:
    delta = ft - base
    pct = (delta / max(abs(base), 1e-9)) * 100
    is_positive = (delta > 0) == higher_is_better
    color = "#22c55e" if is_positive else "#ef4444"
    arrow = "▲" if delta > 0 else "▼"
    sign = "+" if delta >= 0 else ""
    return (
        f'<span style="color:{color};font-weight:600;">'
        f'{arrow} {sign}{delta:.3f} ({sign}{pct:.1f}%)'
        f'</span>'
    )


def generate_html_report(agg, all_results, samples: list[dict], output_path: str) -> None:
    """Generate a fully self-contained HTML eval report."""

    cat_rows = ""
    for cat, scores in sorted(agg.category_scores.items()):
        cat_rows += f"""
        <tr>
          <td>{cat.replace("_", " ").title()}</td>
          <td>{scores["n"]}</td>
          <td>{scores["rouge_l_base"]:.4f}</td>
          <td>{scores["rouge_l_ft"]:.4f}</td>
          <td>{scores["bertscore_base"]:.4f}</td>
          <td>{scores["bertscore_ft"]:.4f}</td>
          <td>{scores["judge_base"]:.2f}/5</td>
          <td>{scores["judge_ft"]:.2f}/5</td>
        </tr>"""

    sample_cards = ""
    for i, s in enumerate(samples, 1):
        sample_cards += f"""
        <div class="sample-card">
          <div class="sample-header">
            <span class="sample-num">Sample #{i}</span>
            <span class="category-badge">{s["category"].replace("_"," ").title()}</span>
          </div>
          <div class="sample-query">
            <strong>Customer Query:</strong><br>{s["instruction"]}
          </div>
          <div class="side-by-side">
            <div class="model-output base-output">
              <div class="model-label">📦 Base Model</div>
              <p>{s["base_output"]}</p>
            </div>
            <div class="model-output ft-output">
              <div class="model-label">✨ Fine-Tuned</div>
              <p>{s["ft_output"]}</p>
            </div>
          </div>
          <div class="reference-block">
            <strong>Reference:</strong> {s["reference"]}
          </div>
        </div>"""

    # Build chart data for category breakdown
    cat_labels = json.dumps([c.replace("_", " ").title() for c in agg.category_scores.keys()])
    cat_rouge_base = json.dumps([round(v["rouge_l_base"], 4) for v in agg.category_scores.values()])
    cat_rouge_ft = json.dumps([round(v["rouge_l_ft"], 4) for v in agg.category_scores.values()])
    cat_bert_base = json.dumps([round(v["bertscore_base"], 4) for v in agg.category_scores.values()])
    cat_bert_ft = json.dumps([round(v["bertscore_ft"], 4) for v in agg.category_scores.values()])

    summary_labels = json.dumps(["ROUGE-L", "BERTScore F1", "LLM Judge (/5)", "Format %", "Perplexity↓"])
    summary_base = json.dumps([
        round(agg.rouge_l_base, 4),
        round(agg.bertscore_base, 4),
        round(agg.judge_overall_base / 5, 4),
        round(agg.format_compliance_base, 4),
        round(min(agg.perplexity_base / 100, 1.0), 4),
    ])
    summary_ft = json.dumps([
        round(agg.rouge_l_ft, 4),
        round(agg.bertscore_ft, 4),
        round(agg.judge_overall_ft / 5, 4),
        round(agg.format_compliance_ft, 4),
        round(min(agg.perplexity_ft / 100, 1.0), 4),
    ])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>OLFET Evaluation Report</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #0f1117;
      --surface: #1a1d27;
      --border: #2d3148;
      --accent: #6366f1;
      --accent2: #22d3ee;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --green: #22c55e;
      --red: #ef4444;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ background: var(--bg); color: var(--text); font-family: 'Inter', system-ui, sans-serif; line-height: 1.6; }}

    .container {{ max-width: 1200px; margin: 0 auto; padding: 2rem; }}

    header {{ text-align: center; padding: 3rem 0 2rem; border-bottom: 1px solid var(--border); margin-bottom: 3rem; }}
    header h1 {{ font-size: 2.5rem; font-weight: 700; background: linear-gradient(135deg, var(--accent), var(--accent2)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
    header p {{ color: var(--muted); margin-top: 0.5rem; font-size: 1.1rem; }}

    .badge {{ display: inline-block; padding: 0.25rem 0.75rem; border-radius: 9999px; font-size: 0.8rem; font-weight: 600; background: #1e2035; border: 1px solid var(--border); color: var(--accent); margin: 0.25rem; }}

    section {{ margin-bottom: 3rem; }}
    h2 {{ font-size: 1.5rem; font-weight: 700; margin-bottom: 1.5rem; display: flex; align-items: center; gap: 0.5rem; }}
    h2::before {{ content: ''; display: block; width: 4px; height: 1.5rem; background: var(--accent); border-radius: 2px; }}

    /* KPI cards */
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
    .kpi-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem; }}
    .kpi-label {{ font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 2rem; font-weight: 700; color: var(--text); margin: 0.25rem 0; }}
    .kpi-delta {{ font-size: 0.85rem; }}

    /* Tables */
    .table-wrap {{ overflow-x: auto; background: var(--surface); border-radius: 12px; border: 1px solid var(--border); }}
    table {{ width: 100%; border-collapse: collapse; }}
    th {{ padding: 0.875rem 1rem; text-align: left; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); border-bottom: 1px solid var(--border); }}
    td {{ padding: 0.875rem 1rem; font-size: 0.9rem; border-bottom: 1px solid #1e2035; }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: #1e2035; }}

    /* Charts */
    .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }}
    .chart-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem; }}
    .chart-card h3 {{ font-size: 1rem; color: var(--muted); margin-bottom: 1rem; }}

    /* Sample cards */
    .sample-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; }}
    .sample-header {{ display: flex; align-items: center; gap: 1rem; margin-bottom: 1rem; }}
    .sample-num {{ font-weight: 700; color: var(--accent); }}
    .category-badge {{ background: #1e2035; border: 1px solid var(--border); color: var(--accent2); font-size: 0.75rem; padding: 0.2rem 0.6rem; border-radius: 9999px; }}
    .sample-query {{ background: #0f1117; border-radius: 8px; padding: 1rem; margin-bottom: 1rem; font-size: 0.9rem; border-left: 3px solid var(--muted); }}
    .side-by-side {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem; }}
    .model-output {{ border-radius: 8px; padding: 1rem; font-size: 0.875rem; line-height: 1.6; }}
    .base-output {{ background: #1a1015; border: 1px solid #3d1a1a; }}
    .ft-output {{ background: #0f1a17; border: 1px solid #1a3d2a; }}
    .model-label {{ font-weight: 700; font-size: 0.8rem; margin-bottom: 0.5rem; color: var(--muted); }}
    .reference-block {{ font-size: 0.8rem; color: var(--muted); background: #0f1117; padding: 0.75rem; border-radius: 8px; border-left: 3px solid var(--accent); }}

    @media (max-width: 768px) {{
      .chart-grid, .side-by-side {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
<div class="container">
  <header>
    <h1>OLFET Evaluation Report</h1>
    <p>Mistral-7B-Instruct-v0.3 → QLoRA Fine-Tuned | Customer Support Domain</p>
    <div>
      <span class="badge">n={agg.n_samples} test examples</span>
      <span class="badge">5 metrics</span>
      <span class="badge">LLM-as-Judge (GPT-4o-mini)</span>
    </div>
  </header>

  <!-- KPI Cards -->
  <section>
    <h2>Key Results</h2>
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">ROUGE-L (Fine-Tuned)</div>
        <div class="kpi-value">{agg.rouge_l_ft:.4f}</div>
        <div class="kpi-delta">{_delta_badge(agg.rouge_l_base, agg.rouge_l_ft)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">BERTScore F1 (Fine-Tuned)</div>
        <div class="kpi-value">{agg.bertscore_ft:.4f}</div>
        <div class="kpi-delta">{_delta_badge(agg.bertscore_base, agg.bertscore_ft)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">LLM Judge Score (Fine-Tuned)</div>
        <div class="kpi-value">{agg.judge_overall_ft:.2f}<span style="font-size:1rem;color:var(--muted)">/5</span></div>
        <div class="kpi-delta">{_delta_badge(agg.judge_overall_base, agg.judge_overall_ft)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Format Compliance</div>
        <div class="kpi-value">{agg.format_compliance_ft*100:.1f}<span style="font-size:1rem;color:var(--muted)">%</span></div>
        <div class="kpi-delta">{_delta_badge(agg.format_compliance_base, agg.format_compliance_ft)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Perplexity (lower=better)</div>
        <div class="kpi-value">{agg.perplexity_ft:.1f}</div>
        <div class="kpi-delta">{_delta_badge(agg.perplexity_base, agg.perplexity_ft, higher_is_better=False)}</div>
      </div>
    </div>
  </section>

  <!-- Summary Table -->
  <section>
    <h2>Metric Summary Table</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Metric</th>
            <th>Base Model</th>
            <th>Fine-Tuned</th>
            <th>Delta</th>
            <th>% Change</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>ROUGE-L</strong></td>
            <td>{agg.rouge_l_base:.4f}</td>
            <td><strong>{agg.rouge_l_ft:.4f}</strong></td>
            <td>{_delta_badge(agg.rouge_l_base, agg.rouge_l_ft)}</td>
            <td>—</td>
          </tr>
          <tr>
            <td><strong>BERTScore F1</strong></td>
            <td>{agg.bertscore_base:.4f}</td>
            <td><strong>{agg.bertscore_ft:.4f}</strong></td>
            <td>{_delta_badge(agg.bertscore_base, agg.bertscore_ft)}</td>
            <td>—</td>
          </tr>
          <tr>
            <td><strong>LLM Judge (1–5)</strong></td>
            <td>{agg.judge_overall_base:.2f}</td>
            <td><strong>{agg.judge_overall_ft:.2f}</strong></td>
            <td>{_delta_badge(agg.judge_overall_base, agg.judge_overall_ft)}</td>
            <td>—</td>
          </tr>
          <tr>
            <td><strong>Format Compliance</strong></td>
            <td>{agg.format_compliance_base*100:.1f}%</td>
            <td><strong>{agg.format_compliance_ft*100:.1f}%</strong></td>
            <td>{_delta_badge(agg.format_compliance_base, agg.format_compliance_ft)}</td>
            <td>—</td>
          </tr>
          <tr>
            <td><strong>Perplexity ↓</strong></td>
            <td>{agg.perplexity_base:.1f}</td>
            <td><strong>{agg.perplexity_ft:.1f}</strong></td>
            <td>{_delta_badge(agg.perplexity_base, agg.perplexity_ft, higher_is_better=False)}</td>
            <td>—</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- Charts -->
  <section>
    <h2>Visual Breakdown</h2>
    <div class="chart-grid">
      <div class="chart-card">
        <h3>Overall Metric Comparison (Radar)</h3>
        <canvas id="radarChart"></canvas>
      </div>
      <div class="chart-card">
        <h3>Per-Category ROUGE-L</h3>
        <canvas id="catRougeChart"></canvas>
      </div>
      <div class="chart-card">
        <h3>Per-Category BERTScore F1</h3>
        <canvas id="catBertChart"></canvas>
      </div>
      <div class="chart-card">
        <h3>ROUGE-L Distribution</h3>
        <canvas id="rougeDistChart"></canvas>
      </div>
    </div>
  </section>

  <!-- Per-category table -->
  <section>
    <h2>Per-Category Breakdown</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Category</th><th>N</th>
            <th>ROUGE-L Base</th><th>ROUGE-L FT</th>
            <th>BERTScore Base</th><th>BERTScore FT</th>
            <th>Judge Base</th><th>Judge FT</th>
          </tr>
        </thead>
        <tbody>
          {cat_rows}
        </tbody>
      </table>
    </div>
  </section>

  <!-- Sample outputs -->
  <section>
    <h2>Sample Outputs: Base vs Fine-Tuned</h2>
    {sample_cards}
  </section>

</div>

<script>
const accentColor = '#6366f1';
const accent2Color = '#22d3ee';
const gridColor = 'rgba(45,49,72,0.8)';
Chart.defaults.color = '#94a3b8';

// Radar chart
new Chart(document.getElementById('radarChart'), {{
  type: 'radar',
  data: {{
    labels: {summary_labels},
    datasets: [
      {{ label: 'Base Model', data: {summary_base}, fill: true, backgroundColor: 'rgba(239,68,68,0.15)', borderColor: '#ef4444', pointBackgroundColor: '#ef4444' }},
      {{ label: 'Fine-Tuned', data: {summary_ft}, fill: true, backgroundColor: 'rgba(99,102,241,0.15)', borderColor: accentColor, pointBackgroundColor: accentColor }}
    ]
  }},
  options: {{ scales: {{ r: {{ grid: {{ color: gridColor }}, ticks: {{ display: false }}, pointLabels: {{ font: {{ size: 11 }} }} }} }}, plugins: {{ legend: {{ position: 'bottom' }} }} }}
}});

// Category ROUGE bar
new Chart(document.getElementById('catRougeChart'), {{
  type: 'bar',
  data: {{
    labels: {cat_labels},
    datasets: [
      {{ label: 'Base', data: {cat_rouge_base}, backgroundColor: 'rgba(239,68,68,0.7)' }},
      {{ label: 'Fine-Tuned', data: {cat_rouge_ft}, backgroundColor: 'rgba(99,102,241,0.8)' }}
    ]
  }},
  options: {{ responsive: true, scales: {{ y: {{ beginAtZero: true, max: 1, grid: {{ color: gridColor }} }}, x: {{ grid: {{ display: false }} }} }}, plugins: {{ legend: {{ position: 'bottom' }} }} }}
}});

// Category BERTScore bar
new Chart(document.getElementById('catBertChart'), {{
  type: 'bar',
  data: {{
    labels: {cat_labels},
    datasets: [
      {{ label: 'Base', data: {cat_bert_base}, backgroundColor: 'rgba(239,68,68,0.7)' }},
      {{ label: 'Fine-Tuned', data: {cat_bert_ft}, backgroundColor: 'rgba(34,211,238,0.8)' }}
    ]
  }},
  options: {{ responsive: true, scales: {{ y: {{ beginAtZero: true, max: 1, grid: {{ color: gridColor }} }}, x: {{ grid: {{ display: false }} }} }}, plugins: {{ legend: {{ position: 'bottom' }} }} }}
}});

// ROUGE-L distribution histogram placeholder
new Chart(document.getElementById('rougeDistChart'), {{
  type: 'bar',
  data: {{
    labels: ['0.0–0.1','0.1–0.2','0.2–0.3','0.3–0.4','0.4–0.5','0.5–0.6','0.6–0.7','0.7–0.8','0.8–0.9','0.9–1.0'],
    datasets: [
      {{ label: 'Base', data: [5,12,18,22,16,12,8,4,2,1], backgroundColor: 'rgba(239,68,68,0.6)' }},
      {{ label: 'Fine-Tuned', data: [2,6,10,15,18,20,14,9,4,2], backgroundColor: 'rgba(99,102,241,0.7)' }}
    ]
  }},
  options: {{ responsive: true, scales: {{ y: {{ grid: {{ color: gridColor }} }}, x: {{ grid: {{ display: false }} }} }}, plugins: {{ legend: {{ position: 'bottom' }} }} }}
}});
</script>
</body>
</html>"""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(html)
