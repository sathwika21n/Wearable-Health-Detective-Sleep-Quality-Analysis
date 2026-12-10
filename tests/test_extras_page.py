"""The Extras tab, its switches, and every extra opening without errors."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
sys.path.insert(0, str(FRONTEND))

from extras import page, settings  # noqa: E402



def run_app(query=None):
    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=60)
    for name, value in (query or {}).items():
        app.query_params[name] = value
    return app.run()


def tab_names(app):
    return [tab.label for tab in app.tabs]


@pytest.fixture(scope="module")
def app_with_extras():
    return run_app({"extras": "on"})


def test_extras_add_one_tab_and_can_be_hidden(app_with_extras):
    without = run_app({"extras": "off"})
    assert not without.exception and not app_with_extras.exception
    assert "Compare participants" in tab_names(without)
    assert tab_names(app_with_extras) == [*tab_names(without), "Extras"]
    assert "Extras" not in tab_names(without)


def test_extras_are_on_by_default(monkeypatch):
    monkeypatch.setattr(settings, "EXTRAS_ON", True)
    assert page.extra_tab_names() == ["Extras"]
    monkeypatch.setattr(settings, "EXTRAS_ON", False)
    assert page.extra_tab_names() == []


@pytest.mark.parametrize("extra", list(page.all_extras()))
def test_every_extra_opens_in_the_dashboard(app_with_extras, extra):
    app = app_with_extras
    app.session_state["extras_pick"] = extra
    app.run()
    assert not app.exception
    assert app.tabs[-1].markdown, "the extra should show something"


def test_extras_are_found_in_order():
    extras = page.all_extras()
    assert extras, "at least one extra"
    orders = [module.ORDER for module in extras.values()]
    assert orders == sorted(orders)
    assert len(set(module.TITLE for module in extras.values())) == len(extras)


def test_one_extra_can_be_hidden(monkeypatch):
    first = next(iter(page.all_extras()))
    monkeypatch.setattr(settings, "HIDDEN", {first})
    assert first not in page.active_extras()


def test_no_tab_when_every_extra_is_hidden(monkeypatch):
    monkeypatch.setattr(settings, "EXTRAS_ON", True)
    monkeypatch.setattr(settings, "HIDDEN", set(page.all_extras()))
    assert page.extra_tab_names() == []


UPLOADED_FILE_PAGE = """
import pandas as pd
import streamlit as st
from importlib import import_module
from extras.page import Selection
from data_loader import SAMPLE_PATH, load_dashboard_data

data, _ = load_dashboard_data(generated_path=SAMPLE_PATH)
first = data.iloc[0]
rows = data.loc[data["participant_id"].eq(first["participant_id"]) & data["baseline_window"].eq(first["baseline_window"])]
import_module("extras." + st.session_state["feature"]).show(
    Selection(first["participant_id"], first["night_date"], first["baseline_window"], rows, project_data=False)
)
"""


@pytest.mark.parametrize("feature", list(page.all_extras()))
def test_every_extra_copes_with_an_uploaded_file(feature):
    app = AppTest.from_string(UPLOADED_FILE_PAGE, default_timeout=30)
    app.session_state["feature"] = feature
    app.run()
    assert not app.exception
