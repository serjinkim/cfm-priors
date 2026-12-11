"""Table writer (CSV plus LaTeX booktabs), figure style, and the record of a report's inputs and
outputs.

Every table is written twice: NAME.csv with the source numbers at full precision (str(float)
round-trips, so a CSV value equals its source JSON value exactly) and NAME.tex, a booktabs table
with the same rows at four significant digits. Every output carries a role (ROLES): what the
pre-registration calls it.

One --out holds one run's outputs: the report's .tex files are included
into the report, so a table left over from an earlier run would be typeset silently. A run first
removes the outputs an existing OUT/manifest.json lists (a complete or a failed run's), refuses
any other .csv, .tex or .pdf in OUT unless clean=True (--clean), which removes them, and
finish() lists every .csv, .tex or .pdf in OUT that this run did not write as "stale" and
refuses. A run that stops early writes a manifest with status "failed" and what it wrote, so the
next run clears those files.
"""

import csv
import hashlib
import importlib.util
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
# "diagnostic": the collapse diagnostic, reported for every run and never used to drop one
# "interim": an interim analysis under an amendment (not registered), never read as registered
# or confirmatory
ROLES = ("confirmatory", "descriptive", "exploratory", "sensitivity", "provenance", "diagnostic",
         "interim")  # fmt: skip
REPORT_SUFFIXES = (".csv", ".tex", ".pdf")  # what the report writes, and what a run may clear

# Caption tags: every caption, in the manifest and in the LaTeX, starts with
# whether the output is registered or descriptive. The tag follows the role; exploratory outputs
# (a hypothesis written as exploratory, e.g. not the registered statement) are descriptive.
ROLE_TAGS = {"confirmatory": "[registered]", "sensitivity": "[registered, sensitivity]",
             "diagnostic": "[registered, diagnostic]", "descriptive": "[descriptive]",
             "exploratory": "[descriptive]",
             "interim": "[interim (amended, not registered)]"}  # fmt: skip
# provenance tables that record a registered rule's input or outcome; other provenance tables
# (b1_provenance: the summary's inputs and versions) are descriptive
REGISTERED_PROVENANCE = ("b1_h2_power", "b1_seed_rule", "b1_coverage", "b1_registered_complete",
                         "b2_deadline", "b3_p10_check", "b4_lr_pick", "b4_lr_pick_figure")  # fmt: skip
# O2 (b1_estimates, role descriptive) is a registered estimate with CIs, not a test
REGISTERED_ESTIMATES = ("b1_estimates",)
TAGS = ("[registered]", "[registered, sensitivity]", "[registered, diagnostic]",
        "[registered, estimate]", "[descriptive]", "[interim (amended, not registered)]")  # fmt: skip


def caption_tag(name, role):
    """The tag that starts the caption of output NAME (its file stem) with role ROLE."""
    if role == "provenance":
        return "[registered]" if name in REGISTERED_PROVENANCE else "[descriptive]"
    if role == "descriptive" and name in REGISTERED_ESTIMATES:
        return "[registered, estimate]"
    return ROLE_TAGS[role]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_analysis(name):
    """An analysis/ script as a module (analysis/ is not a package), loaded once."""
    import sys

    key = f"_report_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ANALYSIS / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[key] = mod
    return sys.modules[key]


# Formatting --------------------------------------------------------------------------------------

_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "<": r"\textless{}", ">": r"\textgreater{}"}  # fmt: skip
_TEX_RE = re.compile("|".join(re.escape(k) for k in _TEX))


def tex_escape(s):
    return _TEX_RE.sub(lambda m: _TEX[m.group(0)], str(s))


def fmt(x, digits=4):
    """A cell for LaTeX: None as --, booleans as yes/no, numbers in math mode at `digits`
    significant digits (powers of ten written out), anything else escaped."""
    if x is None or x == "":
        return "--"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"${x}$"
    if isinstance(x, float):
        if math.isnan(x):
            return "--"
        s = f"{x:#.{digits}g}".rstrip(".")  # trailing zeros kept: 0.5000, not 0.5
        if "e" in s:
            m, e = s.split("e")
            m = m.rstrip(".")
            s = rf"{m}\times10^{{{int(e)}}}"
        return f"${s}$"
    return tex_escape(x)


def csv_cell(x):
    if x is None:
        return ""
    if isinstance(x, (list, tuple)):
        return "; ".join(map(str, x))
    return str(x)


@dataclass
class Col:
    """A table column: key in the row dicts (and the CSV header), its LaTeX header (math
    allowed), whether the LaTeX table shows it (CSV always does), and an optional LaTeX
    renderer of its values (else fmt at `digits` significant digits)."""

    key: str
    tex: str | None = None
    show: bool = True
    render: object = None  # value -> LaTeX cell, in place of fmt
    digits: int = 4  # significant digits of numbers in the LaTeX table


# The output record ------------------------------------------------------------------------------


class Report:
    """Writes tables and figures under out and records each with its role and source."""

    def __init__(self, out, clean=False):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.outputs, self.skipped, self.inputs, self.not_formatted = [], [], {}, []
        self.warnings = []
        self.cleared = self._clear(clean)

    def _report_files(self):
        return sorted(p.name for p in self.out.iterdir()
                      if p.is_file() and p.suffix in REPORT_SUFFIXES)  # fmt: skip

    def _clear(self, clean):
        """Removes the outputs an earlier manifest lists; any other report file is refused, or
        removed with clean. Returns the names removed (manifest's "cleared")."""
        listed = set()
        man = self.out / "manifest.json"
        if man.exists():
            try:
                old = json.loads(man.read_text())
                listed = {o["path"] for o in old.get("outputs", [])}
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                raise SystemExit(f"{man} cannot be read ({e}); remove it or choose another --out")
        present = self._report_files()
        foreign = [n for n in present if n not in listed]
        if foreign and not clean:
            raise SystemExit(f"--out {self.out} holds report files that no earlier manifest.json "
                             f"lists: {', '.join(foreign)}. Pass --clean to remove them, or "
                             "choose an empty --out")  # fmt: skip
        cleared = [n for n in present if n in listed or clean]
        for n in cleared:
            (self.out / n).unlink()
        man.unlink(missing_ok=True)
        return cleared

    # inputs
    def input_file(self, name, path):
        path = Path(path)
        self.inputs[name] = {"path": str(path), "sha256": sha256(path)}
        return path

    def input_dir_file(self, name, root, path):
        """A file read from an input directory: recorded under inputs[name]["files"]."""
        entry = self.inputs.setdefault(name, {"path": str(root), "files": {}})
        entry["files"][str(path)] = sha256(path)
        return path

    def read_json(self, name, path, root=None):
        path = Path(path)
        if root is None:
            self.input_file(name, path)
        else:
            self.input_dir_file(name, root, path)
        return json.loads(path.read_text())

    def skip(self, block, reason):
        self.skipped.append({"block": block, "reason": reason})

    def warn(self, message):
        """A finding the reader must see before quoting a table (manifest's warnings)."""
        self.warnings.append(message)

    def _record(self, path, kind, role, source, caption):
        if role not in ROLES:
            raise ValueError(f"role {role!r} is not one of {ROLES}")
        caption = f"{caption_tag(path.stem, role)} {caption}"
        self.outputs.append({"path": path.name, "kind": kind, "role": role, "source": source,
                             "caption": caption})  # fmt: skip

    # tables
    def table(self, name, cols, rows, *, caption, role, source, notes=(), placement="ht"):
        """NAME.csv (every column, full precision) and NAME.tex (the shown columns); placement is
        the float's ("htbp" lets a tall table go on a float page)."""
        path = self.out / f"{name}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow([c.key for c in cols])
            for r in rows:
                w.writerow([csv_cell(r.get(c.key)) for c in cols])
        self._record(path, "table", role, source, caption)
        shown = [c for c in cols if c.show]
        align = "".join("r" if _numeric(rows, c.key) else "l" for c in shown)
        lines = [
            f"% Generated by analysis/make_report.py from {tex_escape(source)}; do not edit.",
            f"\\begin{{table}}[{placement}]",
            "\\centering",
            "\\footnotesize",
            f"\\caption{{{tex_escape(f'{caption_tag(name, role)} {caption}')}}}",
            f"\\label{{tab:{name}}}",
            f"\\begin{{tabular}}{{{align}}}",
            "\\toprule",
            " & ".join(c.tex if c.tex is not None else tex_escape(c.key) for c in shown) + r" \\",
            "\\midrule",
        ]
        for r in rows:
            lines.append(
                " & ".join(
                    (c.render(r.get(c.key)) if c.render else fmt(r.get(c.key), c.digits))
                    for c in shown
                )
                + r" \\"
            )
        lines += ["\\bottomrule", "\\end{tabular}"]
        if notes:
            lines.append("\\par\\smallskip")
            lines += [f"{{\\scriptsize {tex_escape(n)}}}\\par" for n in notes]
        lines.append("\\end{table}")
        tex = self.out / f"{name}.tex"
        tex.write_text("\n".join(lines) + "\n")
        self._record(tex, "table", role, source, caption)

    # other files: e.g. LaTeX macros the report's text reads
    def text(self, name, content, *, kind, caption, role, source):
        """NAME (with its suffix) written as given and recorded with its kind."""
        path = self.out / name
        path.write_text(content)
        self._record(path, kind, role, source, caption)

    # figures
    def figure(self, name, draw, *, caption, role, source):
        """draw(path) writes the PDF; the record follows."""
        path = self.out / f"{name}.pdf"
        draw(path)
        self._record(path, "figure", role, source, caption)

    def _manifest(self, extra, status, **more):
        for o in self.outputs:
            if (self.out / o["path"]).exists():
                o["sha256"] = sha256(self.out / o["path"])
        man = {**extra, "status": status, **more, "inputs": self.inputs, "skipped": self.skipped,
               "not_formatted": sorted(self.not_formatted), "warnings": self.warnings,
               "cleared": self.cleared, "outputs": self.outputs}  # fmt: skip
        (self.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
        return man

    def finish(self, extra):
        """The manifest of a complete run. A .csv, .tex or .pdf in OUT that this run did not
        write is listed as stale, and the run is refused."""
        written = {o["path"] for o in self.outputs}
        stale = [n for n in self._report_files() if n not in written]
        man = self._manifest(extra, "stale" if stale else "complete", stale=stale)
        if stale:
            raise SystemExit(f"{self.out} holds report files this run did not write: "
                             f"{', '.join(stale)} (manifest.json 'stale'); remove them or re-run "
                             "with --clean")  # fmt: skip
        return man

    def fail(self, extra, error):
        """The manifest of a run that stopped early: what it wrote, so the next run clears it."""
        return self._manifest(extra, "failed", error=str(error))


def _numeric(rows, key):
    vals = [r.get(key) for r in rows if r.get(key) is not None]
    return bool(vals) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)


# Figure style (analysis/fig_b0.py's tokens) ------------------------------------------------------


def style():
    """fig_b0's palette tokens and axis style, with the categorical slots in fixed order: slot 1
    the per-unit series, slot 2 the summary series (validated for colour-vision deficiency with
    the reference palette's validator: all checks pass; slot 3's contrast warning is covered by
    each figure's CSV table)."""
    fb = load_analysis("fig_b0")
    cats = [v[1] for v in fb.KINDS.values()]  # scale, direction, concentration colours
    return fb, cats


def rc():
    return {"font.size": 7, "pdf.fonttype": 42, "axes.edgecolor": "#52514e",
            "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
            "text.color": "#0b0b0b"}  # fmt: skip
