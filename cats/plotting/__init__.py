"""Generic plotting: spectrogram and trace panels on holoviews, the panel builders the result plots share
(`panels`), direct matplotlib rendering of layouts, and saving many windows to files."""

from .elements import spectrogram_element, decimate_minmax
from .figures import FigureBuilder, figure_from_layout
from .traces import plot_traces
from .segments import save_windows_to_file
