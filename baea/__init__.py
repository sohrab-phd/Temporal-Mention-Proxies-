"""Temporal evidence selection under passage budgets.

Optional model dependencies are loaded only when their components are used.
"""

from .allocation import METHODS, WEIGHTS, SelectionStep, select
from .data import SelectionQuery
from .pools import Candidate

__all__ = ["Candidate", "METHODS", "SelectionQuery", "SelectionStep", "WEIGHTS", "select"]
