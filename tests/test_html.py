import pytest

from fusionprobe.report import Report, Result


@pytest.mark.parametrize("task, expected", [
    ("classification", "-12.50 pp"),
    ("regression", "-0.125"),
])
def test_signed_units_and_escaping(tmp_path, task, expected):
    row = Result(-0.125, -0.2, 0, 0.25, 0)
    report = Report(task, 12, 0.75, {"<input>": row}, {("<input>", "text"): 0})
    path = tmp_path / "report.html"
    report.to_html(path, note="<script>alert(1)</script>")
    page = path.read_text(encoding="utf-8")
    assert expected in page
    assert "<script>" not in page
    assert page.count("&lt;input&gt;") == 2
    assert "width:100.0000%" in page
