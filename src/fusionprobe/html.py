"""Offline reports. Only the sample explorer needs JavaScript."""

import json
from html import escape

from .export import runs

STYLE = """
:root{--ink:#29262e;--rust:#b43d18;--line:#d8d4cb;--grey:#645f64}
body{background:#fdfcf9;color:var(--ink);font:16px/1.5 system-ui;font-variant-numeric:tabular-nums;margin:0}
main{max-width:930px;margin:3em auto;padding:0 4vw}
header{border-top:3px solid;padding-top:12px}
small,b{color:var(--rust)}small{font-weight:bold;letter-spacing:.07em}
h1,h2{font:normal 2em Georgia,serif;margin:.55em 0;overflow-wrap:anywhere}h1{font-size:clamp(28px,5vw,46px)}
article,footer{margin-top:32px;border-top:1px solid var(--line)}
p,summary{color:var(--grey)}p{max-width:80ch}summary{cursor:pointer;margin:.7em 0}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid var(--line);padding:9px 12px}
th:first-child,td:first-child{text-align:left;padding-left:0}th{font-size:.88em}
aside{height:3px;background:var(--line)}aside div{height:100%;background:var(--ink)}
svg{width:100%;max-width:620px;display:block;margin:16px auto;font:14px system-ui}
input,select,button{padding:.45em;font:inherit;border:1px solid #aaa599;background:white;color:inherit;border-radius:4px;margin:4px 0}
button{cursor:pointer}button:disabled{opacity:.4;cursor:default}
@media print{main{margin:0}article{break-inside:avoid}#explorer{display:none}}
"""

SCRIPT = """
const el = id => document.getElementById(id);
const data = JSON.parse(el("observations").textContent);
let offset = 0, matches = [];
function draw(){
  const body=el("rows");
  body.replaceChildren();
  for(const i of matches.slice(offset,offset+15)){
    const tr=body.insertRow();
    tr.insertCell().textContent=data.ids[i];
    const values=data.sets.map(set=>set[el("sensor").value][i][+el("measure").value]);
    if(values.length===2) values.push(values[1]-values[0]);
    for(const value of values) tr.insertCell().textContent=value.toFixed(4);
  }
  el("status").textContent=matches.length ? (offset+1)+"–"+Math.min(offset+15,matches.length)+" of "+matches.length : "No matches";
  el("prev").disabled=offset===0;
  el("next").disabled=offset+15>=matches.length;
}
function update(){
  const query=el("query").value.toLowerCase();
  const column=+el("measure").value;
  const sets=data.sets.map(set=>set[el("sensor").value]);
  const values=sets[0].map((row,i)=>sets.length===1 ? row[column] : sets[1][i][column]-row[column]);
  matches=data.ids.map((_,i)=>i).filter(i=>data.ids[i].toLowerCase().includes(query));
  const direction=+el("direction").value;
  matches.sort((a,b)=>direction*(values[a]-values[b]));
  offset=0;
  draw();
}
for(const id of ["query","sensor","measure","direction"]) el(id).oninput=update;
el("next").onclick=()=>{offset+=15;draw()};
el("prev").onclick=()=>{offset-=15;draw()};
update();
"""


def explorer(items):
    report = items[0][1]
    if not report.per_sample:
        return ""
    names = list(report.results)
    sets = [
        [
            [
                [
                    s.error_change,
                    s.masked_error_change,
                    s.sensitivity,
                    s.confidence_shift,
                ]
                for s in run.per_sample[name]
            ]
            for name in names
        ]
        for _, run in items
    ]
    data = json.dumps(
        {"ids": report.sample_ids, "sets": sets}, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    options = "".join(
        f'<option value="{i}">{escape(n)}</option>' for i, n in enumerate(names)
    )
    headings = (
        "<th>Before</th><th>After</th><th>Change</th>"
        if len(items) > 1
        else "<th>Value</th>"
    )
    unit = (
        "classification error" if report.task == "classification" else "absolute error"
    )
    shift = '<option value="3">Confidence shift</option>' if report.scores else ""
    sort = "change (after minus before)" if len(items) > 1 else "value"
    return f"""<article id="explorer"><h2>Individual samples</h2>
<p>Penalties use {unit} per row. Values use raw units, sorted by {sort}.</p>
<select aria-label="Input" id="sensor">{options}</select>
<select aria-label="Diagnostic" id="measure"><option value="0">Shuffle penalty</option>
<option value="1">Mask penalty</option><option value="2">Sensitivity</option>{shift}</select>
<select aria-label="Sort" id="direction"><option value="-1">Highest first</option><option value="1">Lowest first</option></select>
<input type="search" aria-label="Sample ID" placeholder="Find sample ID" id="query">
<div class="scroll"><table><thead><tr><th>Sample</th>{headings}</tr></thead><tbody id="rows"></tbody></table></div>
<button id="prev">Previous</button> <button id="next">Next</button> <span id="status" aria-live="polite"></span>
<noscript>Enable JavaScript to explore samples.</noscript></article>
<script type="application/json" id="observations">{data}</script><script type="module">{SCRIPT}</script>"""


def curve(items, name, percent):
    if not all(name in r.curves for _, r in items):
        return ""
    series = [
        (
            label,
            [
                (x, r.baseline - y if r.greater_is_better else r.baseline + y)
                for x, y in r.curves[name].items()
            ],
        )
        for label, r in items
    ]
    values = [v for _, points in series for _, v in points]
    low, high = (0.0, 1.0) if percent else (min(values), max(values))
    if high == low:
        low -= 0.01
        high += 0.01

    def fmt(v):
        return f"{v:.2%}" if percent else f"{v:.4g}"

    parts = [
        '<svg viewBox="0 0 610 228" role="img" aria-label="Score by fraction masked">'
    ]
    for i in range(5):
        y = 22 + i * 40
        parts.append(
            f'<path d="M96 {y}H585" stroke="#dedbd5"/><text x="88" y="{y + 5}" text-anchor="end">{fmt(high - (high - low) * i / 4)}</text><text x="{96 + 122 * i}" y="209" text-anchor="middle">{i * 25}%</text>'
        )
    for (label, points), color in zip(series, ["#332e39", "#b43d18"]):
        coords = [
            (96 + 488 * x, 22 + 160 * (high - v) / (high - low)) for x, v in points
        ]
        line = " ".join(f"{x},{y}" for x, y in coords)
        parts.append(
            f'<polyline points="{line}" stroke="{color}" stroke-width="3" fill="none"/>'
        )
        for (x, y), (fraction, v) in zip(coords, points):
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"><title>{label} · {fraction:.1%} masked · {fmt(v)}</title></circle>'
            )
    legend = " · Before in charcoal, <b>after in orange</b>" if len(items) > 1 else ""
    return (
        "<p>Score by fraction of samples masked"
        + legend
        + "</p>"
        + "".join(parts)
        + "</svg>"
    )


def render(item, note):
    items = runs(item)
    report = items[0][1]
    classification = report.task == "classification"
    percent = classification and report.metric is None

    def penalty(v):
        return f"{v * 100:+.2f} pp" if percent else f"{v:+.4g}"

    def score(v):
        return f"{v:.2%}" if percent else f"{v:.4g}"

    title = " → ".join(score(r.baseline) for _, r in items)
    scale = max(abs(row.reliance) for _, r in items for row in r.results.values()) or 1
    cards = []
    for name in sorted(report.results, key=lambda n: -report.results[n].reliance):
        width = 100 * max(abs(r.results[name].reliance) for _, r in items) / scale
        rows = [r.results[name] for _, r in items]
        columns = [
            ("Shuffle", "reliance", penalty),
            ("Mask", "masked_loss", penalty),
            (
                "Label flips" if classification else "Prediction shift",
                "sensitivity",
                lambda v: f"{v:.2%}" if classification else f"{v:.4g}",
            ),
        ]
        if report.scores:
            columns.append(
                ("Confidence shift", "confidence_shift", lambda v: f"{v:.2%}")
            )
        heads = "".join(f"<th>{label}</th>" for label, _, _ in columns)
        body = ""
        intervals = []
        for (label, _), row in zip(items, rows):
            body += (
                f"<tr><th>{label}</th>"
                + "".join(f"<td>{fmt(getattr(row, k))}</td>" for _, k, fmt in columns)
                + "</tr>"
            )
            if row.low is not None:
                intervals.append(f"{label} · {penalty(row.low)} to {penalty(row.high)}")
        if len(rows) == 2:
            cells = []
            for _, key, _ in columns:
                diff = getattr(rows[1], key) - getattr(rows[0], key)
                value = (
                    f"{100 * diff:+.2f} pp"
                    if classification and key in ("sensitivity", "confidence_shift")
                    else penalty(diff)
                )
                cells.append(f"<td>{value}</td>")
            body += "<tr><th>Change</th>" + "".join(cells) + "</tr>"
        ci = (
            (
                "<details><summary>95% shuffle intervals</summary>"
                + "<br>".join(intervals)
                + "<p>Row bootstrap with fixed permutations. Assumes independent rows.</p></details>"
            )
            if intervals
            else ""
        )
        cards.append(f"""<article><h2>{escape(name)}</h2><aside><div style="width:{width:.4f}%"></div></aside>
<div class="scroll"><table><thead><tr><th>Run</th>{heads}</tr></thead><tbody>{body}</tbody></table></div>
{ci}{curve(items, name, percent)}</article>""")
    for label, r in items:
        for (a, b), v in r.interactions.items():
            cards.append(
                f"<p>{label} · {escape(a)} × {escape(b)} · excess joint penalty {penalty(v)}</p>"
            )
    shift = (
        " Confidence shift measures the mean absolute probability change for the original winning class after shuffling."
        if report.scores
        else ""
    )
    direction = "drop" if report.greater_is_better else "increase"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FusionProbe · {escape(report.metric_name)}</title><style>{STYLE}</style>
<main><header><small>FusionProbe &nbsp; / &nbsp; {report.samples:,} samples</small>
<h1>{escape(report.metric_name)} &nbsp; {title}</h1>{escape(note)}</header>
<p>Shuffle and mask columns show the score {direction}. Positive penalties mean worse performance.
Bars scale to the largest absolute shuffle penalty per input.{" Changes are after minus before." if len(items) > 1 else ""}{shift}</p>
{"".join(cards)}{explorer(items)}
<footer><p>Shuffling breaks alignment. Masking substitutes a fallback. Either can create unfamiliar inputs. These tests describe the fitted model.</p></footer></main></html>"""
