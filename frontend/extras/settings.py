"""Switches for the Extras tab.

The tab is shown by default. To hide it for one visit, add ?extras=off to the
dashboard address. To hide it everywhere, set EXTRAS_ON to False; ?extras=on then
still shows it.
"""

EXTRAS_ON = True

# Module names of extras to hide, for example {"replay"}.
HIDDEN: set[str] = set()
