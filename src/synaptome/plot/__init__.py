"""
Plots of values and results, reached through `study.plot` (DESIGN.md section 10). Data views (by variable
name) are in step 14a; result views in 14b. `set_style` / `style` set the font size and palette of every
figure.
"""

from .accessor import PlotAccessor
from .figure import Plot
from .style import colors, set_style, style

__all__ = ["Plot", "PlotAccessor", "colors", "set_style", "style"]
