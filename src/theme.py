"""Shared colours for the app and saved figures."""

BACKGROUND = "#000000"
PANEL = "#1C1C1E"
RAISED = "#2C2C2E"
BORDER = "#38383A"
TEXT = "#F5F5F7"
SECONDARY_TEXT = "#8E8E93"
ACCENT = "#0A84FF"
POSITIVE = ACCENT
NEUTRAL = "#8E8E93"
NEGATIVE = "#D1D1D6"
SENTIMENT_COLOURS = [POSITIVE, NEUTRAL, NEGATIVE]


def apply_dark_style():
    """Apply the project chart style to the current Matplotlib session."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": PANEL,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": TEXT,
            "xtick.color": SECONDARY_TEXT,
            "ytick.color": SECONDARY_TEXT,
            "text.color": TEXT,
            "font.family": "sans-serif",
        }
    )
