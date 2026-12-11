"""Extra views in their own dashboard tab. Each extra is one module in this folder.

A module is an extra when it has TITLE, ORDER and show(selection). See settings.py
for switching the tab or single extras off.
"""

from extras.page import extra_tab_names, show_extras

__all__ = ["extra_tab_names", "show_extras"]
