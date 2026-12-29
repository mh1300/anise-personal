"""Interactive HTML/SVG/JS visualizations for ANISE `Almanac` objects in Jupyter notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from anise import Almanac
    from anise.time import Epoch, TimeScale


class _HtmlView:
    """Thin wrapper that auto-renders inside Jupyter via `_repr_html_` and can be saved to disk."""

    def __init__(self, html: str, title: str = "ANISE Visualization") -> None:
        self._html = html
        self._title = title

    @property
    def html(self) -> str:
        return self._html

    def _repr_html_(self) -> str:
        return self._html

    def __repr__(self) -> str:
        return f"<{self._title} ({len(self._html)} bytes HTML)>"

    def save(self, path: str | Path, standalone: bool = True) -> Path:
        out = Path(path)
        content = self._html
        if standalone and not content.lstrip().startswith("<!DOCTYPE html>"):
            content = (
                "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8' />"
                "<meta name='viewport' content='width=device-width, initial-scale=1.0' />"
                f"<title>{self._title}</title>"
                "<style>body{margin:0;padding:20px;background:#0c0e12;}"
                "@media (prefers-color-scheme:light){body{background:#eef1f5;}}"
                ".wrap{max-width:1280px;margin:0 auto;}</style></head>"
                f"<body><div class='wrap'>{content}</div></body></html>"
            )
        out.write_text(content, encoding="utf-8")
        return out


class _AlmanacViz:
    """Bound helper exposed as `almanac.viz`."""

    def __init__(self, almanac: Almanac) -> None:
        self._almanac = almanac

    def overview(self) -> _HtmlView:
        """Render the Almanac overview inspector."""
        return overview(self._almanac)

    def coverage_and_hierarchy(self) -> _HtmlView:
        """Render the horizontal coverage Gantt timeline and kinematic hierarchy trees."""
        return coverage_and_hierarchy(self._almanac)

    def plot_analysis(
        self,
        target: int,
        observer: int,
        frame: int = 1,
        start_epoch: Epoch | None = None,
        end_epoch: Epoch | None = None,
        samples: int = 120,
        time_scale: TimeScale | None = None,
        location: int | None = None,
    ) -> _HtmlView:
        """Render interactive epoch-driven Range/Speed, AER vs. TerrainMask, and 3D plots."""
        return plot_analysis(
            self._almanac,
            target=target,
            observer=observer,
            frame=frame,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            samples=samples,
            time_scale=time_scale,
            location=location,
        )

    def report(self) -> _HtmlView:
        """Render a standalone combined HTML report (inspector + coverage & hierarchy)."""
        return report(self._almanac)


def overview(almanac: Almanac) -> _HtmlView:
    """Render the Almanac overview inspector card."""
    return _HtmlView(almanac.to_html(), title="ANISE Almanac Inspector")


def coverage_and_hierarchy(almanac: Almanac) -> _HtmlView:
    """Render the horizontal coverage Gantt timeline and kinematic hierarchy trees."""
    return _HtmlView(
        almanac.coverage_and_hierarchy_html(),
        title="ANISE Coverage Timeline & Kinematic Hierarchy",
    )


def plot_analysis(
    almanac: Almanac,
    target: int,
    observer: int,
    frame: int = 1,
    start_epoch: Epoch | None = None,
    end_epoch: Epoch | None = None,
    samples: int = 120,
    time_scale: TimeScale | None = None,
    location: int | None = None,
) -> _HtmlView:
    """Evaluate real states across `[start_epoch, end_epoch]` and render interactive HTML plots.

    Parameters
    ----------
    almanac : Almanac
        Loaded Almanac holding SPK (and optionally BPC/PCA/LDA) kernels.
    target : int
        NAIF ID of the target object (e.g. `301` for Moon, `-100` for spacecraft).
    observer : int
        NAIF ID of the observer body (e.g. `399` for Earth).
    frame : int, default 1
        NAIF orientation frame ID for state vectors (default `1` = J2000).
    start_epoch, end_epoch : Epoch, optional
        Time span to sample. Defaults to the target's SPK coverage domain.
    samples : int, default 120
        Number of evaluation points (clamped to 8..500).
    time_scale : TimeScale, optional
        Display time scale (defaults to `TimeScale.TDB`).
    location : int, optional
        Optional LDA ground station ID to compute Az/El against its `TerrainMask`.
    """
    from anise.time import TimeScale as _TS

    ts: Any = time_scale if time_scale is not None else _TS.TDB
    html = almanac.analysis_html(
        target_id=int(target),
        observer_id=int(observer),
        frame_id=int(frame),
        start_epoch=start_epoch,
        end_epoch=end_epoch,
        samples=samples,
        time_scale=ts,
        location_id=int(location) if location is not None else None,
    )
    return _HtmlView(html, title="ANISE Epoch-Driven Analysis")


def report(almanac: Almanac) -> _HtmlView:
    """Render a standalone combined HTML report (inspector + coverage & hierarchy)."""
    return _HtmlView(almanac.to_html_report(), title="ANISE Almanac Report")


__all__ = [
    "overview",
    "coverage_and_hierarchy",
    "plot_analysis",
    "report",
]
