from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "person_cls_patch_lab_matplotlib"))

import matplotlib.pyplot as plt
from IPython.display import clear_output, display


@dataclass
class LiveMetricPlot:
    title: str
    series: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    steps: list[int] = field(default_factory=list)

    def update(self, step: int, metrics: dict[str, float]) -> None:
        self.steps.append(int(step))
        for name, value in metrics.items():
            self.series[name].append(float(value))
        self.render()

    def render(self) -> None:
        clear_output(wait=True)
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, values in self.series.items():
            if not values:
                continue
            xs = self.steps[-len(values) :]
            ax.plot(xs, values, marker="o", linewidth=1.6, markersize=3, label=name)
        ax.set_title(self.title)
        ax.set_xlabel("step")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        display(fig)
        plt.close(fig)


def make_live_plot(title: str, series: Iterable[str] | None = None) -> LiveMetricPlot:
    plot = LiveMetricPlot(title=title)
    if series is not None:
        for name in series:
            plot.series[str(name)] = []
    return plot
