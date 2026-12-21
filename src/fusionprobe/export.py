import csv
from dataclasses import asdict

from .report import Report


def runs(item):
    if isinstance(item, Report):
        return [("Audit", item)]
    return [("Before", item.before), ("After", item.after)]


def payload(item):
    def pack(report):
        data = asdict(report)
        data["interactions"] = [
            {"first": a, "second": b, "excess": v}
            for (a, b), v in report.interactions.items()
        ]
        data["metric"] = report.metric_name
        return data

    if isinstance(item, Report):
        return pack(item)
    return {
        "before": pack(item.before),
        "after": pack(item.after),
        "changes": item.changes,
    }


def _records(item, table):
    for run, report in runs(item):
        base = {"run": run, "metric": report.metric_name, "baseline": report.baseline}
        if table == "interactions":
            for (a, b), effect in report.interactions.items():
                yield dict(base, first=a, second=b, excess=effect)
        for name, row in report.results.items():
            if table == "summary":
                yield dict(base, modality=name, **asdict(row))
            elif table == "samples":
                for key, sample in zip(report.sample_ids, report.per_sample[name]):
                    yield dict(run=run, modality=name, sample_id=key, **asdict(sample))
            elif table == "curves":
                for fraction, penalty in report.curves.get(name, {}).items():
                    yield dict(base, modality=name, fraction=fraction, penalty=penalty)


def _cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def csv_table(item, path, table):
    records = _records(item, table)
    first = next(records, None)
    if first is None:
        raise ValueError(f"No data for table {table!r}")
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(first)
        writer.writerow(map(_cell, first.values()))
        for row in records:
            writer.writerow(map(_cell, row.values()))
