"""Kit panel for the Synria cell twin.

The panel opens the layered cell stage, lists the ``layout`` and ``lighting``
variants, selects one of each (in the session layer, so files stay clean)
and runs :func:`embodiededge.cell_twin.twin.validate_stage`, showing pass or
fail per check. :meth:`CellTwinExtension.validate` is also the entry point a
script calls after enabling the extension.
"""

from __future__ import annotations

from pathlib import Path

import omni.ext
import omni.kit.app
import omni.usd

from . import twin

_INSTANCE: CellTwinExtension | None = None


def get_instance() -> CellTwinExtension | None:
    """Return the running extension instance, or None before startup."""
    return _INSTANCE


class CellTwinExtension(omni.ext.IExt):
    """Cell twin panel and validator entry point."""

    def on_startup(self, ext_id: str) -> None:
        """Locate the cell stage and build the panel."""
        global _INSTANCE
        _INSTANCE = self
        ext_path = Path(omni.kit.app.get_app().get_extension_manager().get_extension_path(ext_id))
        # exts/embodiededge.cell_twin -> repository root
        self.cell_path = str(
            ext_path.parents[1] / "isaac" / "usd" / "scenes" / "synria_cell_twin" / "cell.usda"
        )
        self.last_result: dict | None = None
        self.ui_built = False
        self.ui_error: str | None = None
        self._window = None
        self._layouts: list[str] = []
        self._layout_idx = 0
        self._lighting_idx = 0
        try:
            self._build_window()
            self.ui_built = True
        except Exception as exc:  # headless apps may lack a window system
            self.ui_error = repr(exc)

    def on_shutdown(self) -> None:
        """Drop the window and the module-level instance."""
        global _INSTANCE
        if self._window is not None:
            self._window.destroy()
            self._window = None
        _INSTANCE = None

    # ------------------------------------------------------------------ API

    def open_cell(self, path: str | None = None) -> bool:
        """Open the cell stage in the USD context and refresh the variant lists."""
        ok = omni.usd.get_context().open_stage(path or self.cell_path)
        stage = omni.usd.get_context().get_stage()
        self._layouts = (
            twin.variant_names(stage, twin.PROPS_PATH, twin.LAYOUT_VARIANT_SET) if stage else []
        )
        if self._window is not None:
            self._selectors.rebuild()
        return bool(ok)

    def layouts(self) -> list[str]:
        """Return the layout variant names of the open stage."""
        return list(self._layouts)

    def validate(self, layout: str | None = None, lighting: str | None = None) -> dict:
        """Select variants on the open stage, validate it and show the result."""
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("no stage open; call open_cell() first")
        if layout is None and self._layouts:
            layout = self._layouts[self._layout_idx]
        if lighting is None:
            lighting = twin.LIGHTING_VARIANTS[self._lighting_idx]
        twin.select_variants(stage, layout, lighting)
        self.last_result = twin.validate_stage(stage, layout)
        self.last_result["lighting"] = lighting
        if self._window is not None:
            self._results.rebuild()
        return self.last_result

    # ------------------------------------------------------------------- UI

    def _build_window(self) -> None:
        """Create the panel: open button, variant pickers, validate button, results."""
        import omni.ui as ui

        self._window = ui.Window("Synria Cell Twin", width=460, height=420)
        with self._window.frame:
            with ui.VStack(spacing=6):
                ui.Label("Cell stage", height=18)
                self._path_model = ui.SimpleStringModel(self.cell_path)
                ui.StringField(self._path_model, height=22)
                ui.Button(
                    "Open cell",
                    height=26,
                    clicked_fn=lambda: self.open_cell(self._path_model.get_value_as_string()),
                )
                self._selectors = ui.Frame(build_fn=self._build_selectors, height=60)
                ui.Button("Run validator", height=26, clicked_fn=lambda: self.validate())
                self._results = ui.Frame(build_fn=self._build_results)

    def _build_selectors(self) -> None:
        """Build the layout and lighting combo boxes from the open stage."""
        import omni.ui as ui

        with ui.VStack(spacing=4):
            with ui.HStack(height=24):
                ui.Label("Layout", width=70)
                combo = ui.ComboBox(self._layout_idx, *(self._layouts or ["(open the cell first)"]))
                combo.model.get_item_value_model().add_value_changed_fn(
                    lambda m: setattr(self, "_layout_idx", m.get_value_as_int())
                )
            with ui.HStack(height=24):
                ui.Label("Lighting", width=70)
                combo = ui.ComboBox(self._lighting_idx, *twin.LIGHTING_VARIANTS)
                combo.model.get_item_value_model().add_value_changed_fn(
                    lambda m: setattr(self, "_lighting_idx", m.get_value_as_int())
                )

    def _build_results(self) -> None:
        """Show one PASS or FAIL row per check of the last validation."""
        import omni.ui as ui

        with ui.VStack(spacing=2):
            if self.last_result is None:
                ui.Label("No validation run yet.")
                return
            verdict = "PASS" if self.last_result["passed"] else "FAIL"
            ui.Label(f"{self.last_result['layout']}: {verdict}", height=20)
            for name, check in self.last_result["checks"].items():
                mark = "PASS" if check["passed"] else "FAIL"
                ui.Label(f"{mark}  {name}: {check['detail']}", height=18, word_wrap=True)
