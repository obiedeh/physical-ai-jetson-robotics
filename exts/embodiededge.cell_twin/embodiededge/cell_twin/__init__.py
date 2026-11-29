"""Synria cell twin: layout variants and validator, plus a Kit panel.

``twin`` holds the rules and runs with plain OpenUSD. The panel in
``extension`` loads only inside Kit, where ``omni.ext`` exists.
"""

try:
    import omni.ext  # noqa: F401
except ImportError:  # plain Python: the validator is still importable
    pass
else:
    from .extension import CellTwinExtension, get_instance  # noqa: F401
