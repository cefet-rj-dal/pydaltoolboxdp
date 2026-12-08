"""Layer 3 documentation, authorship credit, and contract guards."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

import pydaltoolboxdp as dp

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "pydaltoolboxdp"
R_SIBLING = REPO_ROOT.parent / "daltoolboxdp"
HARBINGER_SIBLING = REPO_ROOT.parent / "harbinger"
R_UTILITY_FILES = {
    "autoenc-utils.R",
    "globals.R",
    "python-backend.R",
    "skcla_utils.R",
}
FORBIDDEN_DOCSTRING_PHRASES = (
    "native implementation",
    "not a wrapper",
    "no external dependency",
    "zero external dependency",
    "canonical implementation",
    "backport",
)


def _r_sibling_readable() -> bool:
    r_dir = R_SIBLING / "R"
    if not r_dir.is_dir():
        return False
    probe = next(r_dir.glob("*.R"), None)
    return probe is not None and os.access(probe, os.R_OK)


def test_public_all_is_unique_and_complete():
    assert len(dp.__all__) == len(set(dp.__all__)), "__all__ contains duplicate entries"
    for name in dp.__all__:
        assert hasattr(dp, name), f"{name} listed in __all__ is not importable"


@pytest.mark.parametrize("name", dp.__all__)
def test_exported_class_has_parameters_references_and_porting(name: str):
    cls = getattr(dp, name)
    doc = cls.__doc__ or ""
    assert "Parameters:" in doc, f"{name} docstring missing Parameters:"
    assert "References:" in doc, f"{name} docstring missing References:"
    assert "Porting:" in doc, f"{name} docstring missing Porting:"
    lower = doc.lower()
    for phrase in FORBIDDEN_DOCSTRING_PHRASES:
        assert phrase not in lower, f"{name} docstring contains prohibited phrase {phrase!r}"
    assert "canonical" not in lower, f"{name} docstring contains prohibited term 'canonical'"


def test_src_has_no_forbidden_phrases_or_legacy_institution():
    offenders = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        lower = path.read_text(encoding="utf-8").lower()
        for phrase in FORBIDDEN_DOCSTRING_PHRASES:
            if phrase in lower:
                offenders.append((path.name, phrase))
        if "cefet/rj" in lower:
            offenders.append((path.name, "cefet/rj"))
    assert not offenders, f"Prohibited phrases found in src/: {offenders}"


def test_readme_has_no_hardcoded_versions_and_no_docx():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.findall(r"\b1\.\d+\.\d+\b", readme), "README.md contains hardcoded version"
    assert "cefet/rj" not in readme.lower(), "README.md contains legacy institution name 'CEFET/RJ'"
    assert not list(REPO_ROOT.rglob("*.docx")), "Repository contains .docx files"


def test_examples_match_notebooks_without_tracebacks_or_broken_links():
    notebooks_root = REPO_ROOT / "notebooks"
    examples_root = REPO_ROOT / "examples"
    nb_files = {p.relative_to(notebooks_root) for p in notebooks_root.rglob("*.md")}
    ex_files = {p.relative_to(examples_root) for p in examples_root.rglob("*.md")}
    assert nb_files == ex_files, (
        f"notebooks/ and examples/ mismatch: only_nb={nb_files - ex_files}, "
        f"only_ex={ex_files - nb_files}"
    )

    tracebacks = []
    broken_refs = []
    for path in sorted(examples_root.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        if "Traceback (most recent call last)" in text:
            tracebacks.append(str(path.relative_to(REPO_ROOT)))
        for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
            target = match.group(1).split("#")[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (path.parent / target).exists():
                broken_refs.append((str(path.relative_to(REPO_ROOT)), target))

    assert not tracebacks, f"Rendered examples contain tracebacks: {tracebacks}"
    assert not broken_refs, f"Rendered examples contain broken links/images: {broken_refs}"


@pytest.mark.skipif(
    not _r_sibling_readable(),
    reason="Sibling daltoolboxdp checkout not readable in this environment",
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


@pytest.mark.skipif(
    not _r_sibling_readable(),
    reason="Sibling daltoolboxdp checkout not readable in this environment",
)
def test_porting_r_citations_exist_in_siblings():
    missing = []
    for name in dp.__all__:
        doc = getattr(dp, name).__doc__ or ""
        match = re.search(r"Porting:(.*)", doc, re.DOTALL)
        port_text = match.group(1) if match else ""
        r_files = re.findall(r"[\w-]+\.R", port_text)
        if not r_files:
            missing.append((name, "no .R file cited"))
            continue
        for r_file in r_files:
            in_dp = (R_SIBLING / "R" / r_file).exists()
            in_hb = (HARBINGER_SIBLING / "R" / r_file).exists()
            if not (in_dp or in_hb):
                missing.append((name, r_file))
    assert not missing, f"Porting .R citations missing in sibling repos: {missing}"


@pytest.mark.skipif(
    not _r_sibling_readable(),
    reason="Sibling daltoolboxdp checkout not readable in this environment",
)
def test_r_sibling_references_match_python():
    mismatches = []
    for name in dp.__all__:
        doc = getattr(dp, name).__doc__ or ""
        port_match = re.search(r"Porting:(.*)", doc, re.DOTALL)
        r_files = re.findall(r"[\w-]+\.R", port_match.group(1) if port_match else "")
        dp_files = [f for f in r_files if (R_SIBLING / "R" / f).exists()]
        if not dp_files:
            continue
        ref_match = re.search(r"References:\s*(.*?)(?:\n\s*Porting:|\Z)", doc, re.DOTALL)
        py_ref = " ".join(ref_match.group(1).split()) if ref_match else ""

        r_lines = (R_SIBLING / "R" / dp_files[0]).read_text(encoding="utf-8").splitlines()
        r_chunks = []
        in_ref = False
        for line in r_lines:
            stripped = line.strip()
            if re.match(r"^#'\s*@references\b", stripped):
                in_ref = True
                rest = re.sub(r"^#'\s*@references\s*", "", stripped)
                if rest:
                    r_chunks.append(rest)
            elif in_ref:
                if re.match(r"^#'\s*@", stripped) or not stripped.startswith("#'"):
                    in_ref = False
                else:
                    r_chunks.append(stripped[2:].strip())
        r_ref = " ".join(" ".join(r_chunks).split())
        if py_ref != r_ref:
            mismatches.append((name, dp_files[0]))
    assert not mismatches, f"Python References: vs R @references mismatch: {mismatches}"
