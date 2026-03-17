"""Render the two README figures from measured scores."""
from matplotlib import pyplot as plt


def figure_pair(name, title, subtitle, rows, ticks, unit, reference):
    for dark in (False, True):
        paper, ink, muted, line, accent = (
            ("#161619", "#faf8f2", "#c1bec2", "#424147", "#ff936e") if dark else
            ("#fcfbf8", "#242329", "#605f64", "#dedcd6", "#b63a14")
        )
        figure = plt.figure(figsize=(10, 4.3), facecolor=paper)
        axis = figure.add_axes([0.04, 0.03, 0.92, 0.94])
        axis.set(xlim=(0, 1), ylim=(0, 1))
        axis.set_axis_off()

        def label(left, top, text, size=12, color=ink, axis=axis, **options):
            axis.text(left, top, text, va="center", color=color, fontsize=size, **options)

        def position(value):
            return .35 + .48 * (value - ticks[0]) / (ticks[-1] - ticks[0])

        label(0, .92, title, 19, family="DejaVu Serif")
        label(0, .82, subtitle, 11, muted)
        axis.axhline(.75, color=ink, linewidth=1)
        label(0, .68, "Experiment", 10, muted)
        label(.995, .68, unit, 10, muted, ha="right")
        for tick in ticks:
            left = position(tick)
            label(left, .68, str(tick), 10, muted, ha="center")
            axis.plot([left, left], [.05, .61], color=muted if tick == reference else line,
                      linewidth=.9)
        for index, (description, value, highlight) in enumerate(rows):
            height = .54 - index * .14
            color = accent if highlight else ink
            label(0, height, description, color=color)
            axis.plot([position(reference), position(value)], [height, height],
                      color=color, linewidth=2)
            axis.scatter(position(value), height, s=85, color=color, zorder=3)
            number = f"{value:+.2f}" if reference == 0 else f"{value:.2f}%"
            label(.995, height, number, 12, color, ha="right", family="DejaVu Sans Mono")
        suffix = "-dark" if dark else ""
        figure.savefig(f"{name}{suffix}.png", dpi=180)
        plt.close(figure)
