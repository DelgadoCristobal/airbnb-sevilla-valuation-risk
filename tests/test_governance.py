"""Governance and anti-regression tests across src/, app.py, and utils.py."""

import re

from src.config import BASE_DIR


def test_no_hardcoded_district_income_dictionaries():
    pattern = re.compile(r'"Los Remedios"\s*:\s*\d')
    targets = list((BASE_DIR / "src").rglob("*.py")) + [
        BASE_DIR / "app.py",
        BASE_DIR / "utils.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert not pattern.search(text), f"Hardcoded income constant found in {path}"


def test_app_has_no_sklearn_import_and_no_inherited_heuristic_band():
    app_text = (BASE_DIR / "app.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(?:import|from)\s+sklearn\b", app_text, re.MULTILINE)
    assert "0.85" not in app_text
    assert "1.15" not in app_text
