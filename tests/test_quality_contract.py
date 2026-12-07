"""Layer 3 documentation, authorship credit, and contract guards."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import pydaltoolboxdp as dp

REPO_ROOT = Path(__file__).resolve().parents[1]
R_SIBLING = REPO_ROOT.parent / "daltoolboxdp"
R_UTILITY_FILES = {
    "autoenc-utils.R",
    "globals.R",
    "python-backend.R",
    "skcla_utils.R",
}


@pytest.mark.parametrize("name", dp.__all__)
def test_exported_class_has_references_and_porting(name: str):
    cls = getattr(dp, name)
    doc = cls.__doc__ or ""
    assert "References:" in doc, f"{name} docstring missing References:"
    assert "Porting:" in doc, f"{name} docstring missing Porting:"
    lower = doc.lower()
    assert "backport" not in lower, f"{name} docstring contains prohibited term 'backport'"
    assert "canonical" not in lower, f"{name} docstring contains prohibited term 'canonical'"


def test_readme_has_no_hardcoded_versions_and_no_docx():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.findall(r"\b1\.\d+\.\d+\b", readme), "README.md contains hardcoded version"
    assert not list(REPO_ROOT.rglob("*.docx")), "Repository contains .docx files"


@pytest.mark.skipif(
    not (R_SIBLING / "R").is_dir(),
    reason="Sibling daltoolboxdp checkout not present in this environment",
)
def test_r_sibling_models_have_references():
    missing = []
    for path in sorted((R_SIBLING / "R").glob("*.R")):
        if path.name in R_UTILITY_FILES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "@references" not in text:
            missing.append(path.name)
    assert not missing, f"daltoolboxdp R files missing @references: {missing}"
