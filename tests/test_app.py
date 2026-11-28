"""Smoke test: the Streamlit app runs end to end without exceptions."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs():
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 6


def test_app_controls():
    """Exercise the sidebar: other input set, stress overrides, turnover limit."""
    at = AppTest.from_file(APP, default_timeout=900)
    at.run()
    at.sidebar.selectbox[0].set_value("Vanguard VCMM returns (Sep 2026)")
    at.sidebar.checkbox[0].check()          # stock-bond override
    at.sidebar.checkbox[1].check()          # de-smooth alternatives
    at.sidebar.select_slider[0].set_value("20%")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.warning, [w.value for w in at.warning]
    at.selectbox(key="risk_pick").set_value("Mean-variance @ target vol")
    at.run()
    assert not at.exception
