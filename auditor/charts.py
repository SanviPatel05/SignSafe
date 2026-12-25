import matplotlib

matplotlib.use("Agg")

from django.conf import settings
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

COLORS = ["#15803D", "#B45309", "#B91C1C"]


def chart_path(report_id: int):
    return settings.BASE_DIR / "static" / "charts" / f"report_{report_id}.png"


def generate_summary_chart(report) -> None:
    # Figure is used directly because pyplot's global state is not thread-safe.
    figure = Figure(figsize=(7, 2.6), dpi=160, facecolor="white")
    axes = figure.subplots()
    counts = [report.safe_count, report.caution_count, report.red_flag_count]
    bars = axes.barh(["Safe", "Caution", "Red Flag"], counts, color=COLORS, height=0.6)
    axes.bar_label(bars, padding=4, fontsize=10)
    axes.invert_yaxis()
    axes.set_xlabel("Clauses")
    axes.set_xlim(0, max(counts) * 1.12 or 1)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()

    target = chart_path(report.pk)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target)