"""Shared, version-independent machinery: the estimators and the theory.

Deliberately NOT frozen per polygon version. A fix here SHOULD move the numbers
of older versions — that is what a measuring rig is for. What must not happen is
the move going unnoticed, so every version carries expected.json and
`run.py --verify` reports drift against it, tagged with this core version.
"""
import os

VERSION = open(os.path.join(os.path.dirname(__file__), "VERSION")).read().strip()
