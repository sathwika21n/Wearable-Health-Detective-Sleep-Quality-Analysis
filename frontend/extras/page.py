"""The Extras tab: a picker, then the one extra that was picked."""

from __future__ import annotations

import pkgutil
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pandas as pd
import streamlit as st

from extras import settings


TAB_NAME = "Extras"
NOT_EXTRAS = {"page", "nights", "settings"}  # shared modules in this folder


@dataclass(frozen=True)
class Selection:
    """What is currently picked in the dashboard's sidebar."""

    participant: str
    night: str
    window: str
    data: pd.DataFrame  # this participant's rows for this window
    project_data: bool  # False when the person uploaded their own file


def all_extras() -> dict[str, ModuleType]:
    """Every extra in this folder, by module name, in picker order."""
    found = []
    for info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if info.name in NOT_EXTRAS:
            continue
        module = import_module(f"extras.{info.name}")
        if all(hasattr(module, name) for name in ("TITLE", "ORDER", "show")):
            found.append((module.ORDER, module.TITLE, info.name, module))
    return {name: module for _, _, name, module in sorted(found)}


def active_extras() -> dict[str, ModuleType]:
    return {name: module for name, module in all_extras().items() if name not in settings.HIDDEN}


def extras_on() -> bool:
    asked = st.query_params.get("extras")
    if asked in {"on", "off"}:
        return asked == "on"
    return settings.EXTRAS_ON


def extra_tab_names() -> list[str]:
    """One tab name when extras are on, otherwise nothing."""
    return [TAB_NAME] if extras_on() and active_extras() else []


def show_extras(participant: str, night: str, window: str, data: pd.DataFrame, project_data: bool) -> None:
    extras = active_extras()
    names = list(extras)
    picked = st.pills(
        "Choose an extra", names, default=names[0], key="extras_pick",
        format_func=lambda name: extras[name].TITLE,
    )
    if picked is None:
        st.info("Choose an extra above.")
        return
    extras[picked].show(Selection(participant, str(night), window, data, project_data))
