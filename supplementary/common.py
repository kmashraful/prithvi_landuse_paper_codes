"""Shared helpers for the supplementary tables: access to ../main and number formatting."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "main"))
import config as C  # noqa: E402

REP = ["embedding", "statistics", "tile"]
SPACE = {"embedding": "emb", "statistics": "desc24", "tile": "spec1024"}


def num(v, signed=False, digits=3):
    t = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    return f"{0:.{digits}f}" if t.lstrip("+-") == f"{0:.{digits}f}" else t


def ci(r, signed=False):
    """Estimate [lower, upper]; an estimate that rounds to zero is unsigned, bounds keep their sign."""
    b = (lambda v: f"{v:+.3f}") if signed else (lambda v: f"{v:.3f}")
    return f"{num(r.estimate, signed)} [{b(r.lo95)}, {b(r.hi95)}]"


def pc(v):
    t = f"{v:.0%}"
    return "0%" if t == "-0%" else t


def pct(r):
    return f"{pc(r.estimate)} [{pc(r.lo95)}, {pc(r.hi95)}]"


def get(B, cond, flav, q):
    s = B[(B.condition == cond) & (B.flavour == flav) & (B.quantity == q)]
    assert len(s) == 1, (cond, flav, q, len(s))
    return s.iloc[0]


class Report:
    """Collects markdown lines, prints them, and writes them to config.OUT_DIR."""

    def __init__(self, name):
        self.path = os.path.join(C.OUT_DIR, name)
        self.lines = []

    def __call__(self, s=""):
        print(s)
        self.lines.append(s)

    def table(self, header, rows):
        self("| " + " | ".join(header) + " |")
        self("|" + "---|" * len(header))
        for r in rows:
            self("| " + " | ".join(str(x) for x in r) + " |")
        self()

    def write(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.lines) + "\n")
        print("->", self.path)
