"""Dark-theme figures written by the tests"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from popsim.modules.transport_predictor.evals import BACKGROUND_COLOR, FACE_COLOR, TEXT_COLOR

# Bright colors that read on the dark background, for the series of a test figure
COLOR_GIVEN = "#FFD166"
COLOR_RESULT = "#4CC9F0"
COLOR_REFERENCE = "#06D6A0"
COLOR_WRONG = "#EF476F"


def save_dark_figure(fig: Figure, path: Path) -> None:
    """Apply the dark theme to every axis, legend, and title of a figure, save it, and close it"""
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    if fig.get_suptitle():
        fig.suptitle(fig.get_suptitle(), color=TEXT_COLOR)
    for ax in fig.axes:
        ax.set_facecolor(FACE_COLOR)
        ax.tick_params(colors=TEXT_COLOR, which="both")
        ax.title.set_color(TEXT_COLOR)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_edgecolor(TEXT_COLOR)
        ax.grid(True, alpha=0.2, color=TEXT_COLOR)
        legend = ax.get_legend()
        if legend is not None:
            legend_frame = legend.get_frame()
            legend_frame.set_facecolor(BACKGROUND_COLOR)
            legend_frame.set_edgecolor(TEXT_COLOR)
            for legend_text in legend.get_texts():
                legend_text.set_color(TEXT_COLOR)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
