"""Evaluation diagnosis toolkit for the OpenCompass GSM8K baseline.

Stage 1 scope (see JD_ALIGNMENT_AUDIT.md):
  - scorer audit: was the extracted answer wrong, or was the model answer wrong?
  - error taxonomy with an explicit evidence field
  - paired comparison between two runs, including a paired test

Nothing here re-runs a model. Everything works on artifacts already on disk.
"""

__version__ = '0.1.0'
