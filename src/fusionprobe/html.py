"""Self-contained HTML, without JavaScript or external fonts."""
from html import escape

STYLE = """
:root{--paper:#fcfbf8;--ink:#242329;--muted:#605f64;--rule:#dedcd6;--accent:#b63a14}
@media(prefers-color-scheme:dark){:root{--paper:#161619;--ink:#faf8f2;--muted:#c1bec2;
--rule:#424147;--accent:#ff936e}}
body{background:var(--paper);color:var(--ink);font:16px/1.5 system-ui;font-variant-numeric:tabular-nums}
main{max-width:780px;margin:5vh auto;padding:16px}
header{border-bottom:2px solid;padding-bottom:14px}small{color:var(--accent);font-weight:650}
h1{font:normal 2.5rem Georgia,serif;margin:.25em 0}h2{overflow-wrap:anywhere;margin:0}
article{border-bottom:1px solid var(--rule);padding:22px 0}
section{display:flex;flex-wrap:wrap;gap:14px;margin:14px 0}
section div{flex:1;min-width:145px;color:var(--muted)}
strong{display:block;font:1.4rem monospace;color:var(--ink)}
aside{background:var(--rule);margin:12px 0}aside div{height:5px}
summary{cursor:pointer;font-weight:600}footer,details{padding-top:18px;color:var(--muted)}
"""


def render(report, note):
    classification = report.task == "classification"
    metric = "Accuracy" if classification else "MAE"
    baseline = f"{report.baseline:.2%}" if classification else f"{report.baseline:.4g}"
    sensitivity = "Label flips" if classification else "Prediction shift"

    def penalty(value):
        return f"{100 * value:+.2f} pp" if classification else f"{value:+.4g}"

    cards = []
    scale = max(abs(row.reliance) for row in report.results.values()) or 1
    ranked = sorted(report.results.items(), key=lambda item: -item[1].reliance)
    for name, row in ranked:
        shift = f"{row.sensitivity:.2%}" if classification else f"{row.sensitivity:.4g}"
        width = 100 * abs(row.reliance) / scale
        color = "var(--accent)" if row.reliance < 0 else "var(--ink)"
        cards.append(f"""<article><h2>{escape(name)}</h2>
<aside><div style="width:{width:.4f}%;background:{color}"></div></aside>
<section><div>Shuffle penalty<strong>{penalty(row.reliance)}</strong></div>
<div>Mask penalty<strong>{penalty(row.masked_loss)}</strong></div>
<div>{sensitivity}<strong>{shift}</strong></div></section>
<details><summary>Shuffle uncertainty</summary>
95% row bootstrap: {penalty(row.low)} to {penalty(row.high)}.
Fixed permutations; assumes independent rows.</details></article>""")
    for (first, second), effect in report.interactions.items():
        cards.append(f"<article>{escape(first)} × {escape(second)} · "
                     f"joint penalty minus individual penalties: {penalty(effect)}</article>")
    units = "accuracy drop in percentage points" if classification else "increase in MAE"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FusionProbe | Sensor and modality audit</title><style>{STYLE}</style>
<main><header><small>FusionProbe · {report.samples:,} samples</small>
<h1>{metric} · {baseline}</h1><p>{escape(note)}</p></header>
<footer>Penalties show {units}. Bars compare absolute shuffle penalties;
orange marks improvements.</footer>
{''.join(cards)}
<details open><summary>Interpreting the audit</summary>
<p>Shuffle breaks alignment with other inputs. Mask replaces an entire input.
Sensitivity measures label flips or mean absolute prediction changes after shuffling.</p>
<p>Neither estimates performance after retraining. Correlated inputs and unrealistic
perturbations can distort results.</p></details></main></html>"""
