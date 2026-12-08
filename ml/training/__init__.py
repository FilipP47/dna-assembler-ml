"""Training, evaluation and export of junction models.

- :mod:`training.train`: ``main.py train``.
- :mod:`training.trainer`: training loop and checkpoints.
- :mod:`training.metrics`: pair and junction metrics, training history.
- :mod:`training.evaluate`: ``main.py evaluate``.
- :mod:`training.predictions`: per-junction predictions and the max-coverage baseline.
- :mod:`training.export`: ``main.py export`` to ONNX.
- :mod:`training.golden`: golden inputs for the Rust and ONNX Runtime tests.
- :mod:`training.provenance`: git commit, dirty flag and config of a run.
- :mod:`training.device`: ``--device`` resolution.
"""
