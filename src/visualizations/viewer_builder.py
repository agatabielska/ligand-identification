"""Payload serializer and offline HTML assembler for the unified Three.js 1-view / 5-view viewer."""

from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from src.visualizations.chemistry import AlignedLigand, structure_to_viewer_payload
from src.visualizations.data_index import CLOUD_SPEC_BY_KEY, VOXEL_SIZE_ANGSTROM, CloudData
from src.visualizations.render_blob import auto_sigma, splat_to_grid

VIZ_DIR = Path(__file__).resolve().parent
VENDOR_DIR = VIZ_DIR / "vendor"
TEMPLATE_PATH = VIZ_DIR / "viewer_template.html"


@lru_cache(maxsize=1)
def _baked_template() -> str:
    """Inject vendored Three.js / TrackballControls / MarchingCubes modules once in memory."""
    tpl = TEMPLATE_PATH.read_text(encoding="utf-8")
    three_b64 = base64.b64encode((VENDOR_DIR / "three.module.min.js").read_bytes()).decode("ascii")
    trackball_b64 = base64.b64encode((VENDOR_DIR / "TrackballControls.js").read_bytes()).decode("ascii")
    mc_b64 = base64.b64encode((VENDOR_DIR / "MarchingCubes.js").read_bytes()).decode("ascii")
    return (
        tpl.replace("__THREE_B64__", three_b64)
        .replace("__TRACKBALL_B64__", trackball_b64)
        .replace("__MC_B64__", mc_b64)
    )


def _b64_array(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _encode_panel(
    cloud: CloudData | None,
    cloud_mode: str,
    badge: dict[str, Any] | None = None,
    molecule: AlignedLigand | None = None,
    title_override: str | None = None,
    subtitle_override: str | None = None,
    color_mode: str = "density",
    colormap_override: str | None = None,
    signed_scale: float | None = None,
) -> dict[str, Any]:
    if cloud is None:
        entry: dict[str, Any] = {
            "key": "none",
            "label": title_override or "Chemical Structure Only",
            "n": 0,
            "total": 0,
            "displayed": 0,
            "is_sparse": False,
            "coords_b64": "",
            "vals_b64": "",
            "badge": None,
        }
        if subtitle_override:
            entry["subtitle"] = subtitle_override
        if molecule is not None:
            entry["molecule"] = structure_to_viewer_payload(molecule)
        return entry

    vals_u8 = np.rint(np.clip(cloud.values_norm, 0.0, 1.0) * 255.0).astype(np.uint8)
    entry = {
        "key": cloud.key,
        "label": title_override or cloud.label,
        "n": int(cloud.displayed_count),
        "total": int(cloud.total_nonzero),
        "displayed": int(cloud.displayed_count),
        "is_sparse": bool(cloud.is_sparse),
        "coords_b64": _b64_array(cloud.coords_xyz.astype(np.float32)),
        "vals_b64": _b64_array(vals_u8),
        "badge": badge,
        "color_mode": color_mode,
    }
    if colormap_override:
        entry["colormap"] = colormap_override
    if signed_scale is not None:
        entry["signed_scale"] = float(signed_scale)
    if subtitle_override:
        entry["subtitle"] = subtitle_override
    if molecule is not None:
        entry["molecule"] = structure_to_viewer_payload(molecule)

    if cloud_mode == "isosurface" and cloud.displayed_count > 0:
        # Splat onto a manageable ~0.4 Å grid so MarchingCubes runs smoothly across all 5 panels
        grid_step = 0.4 if max(cloud.shape_xyz) > 64 else VOXEL_SIZE_ANGSTROM
        vx_coords = cloud.coords_xyz.astype(np.float64) / grid_step
        sigma = auto_sigma(vx_coords)
        weight = "count" if cloud.density_sampled else "values"
        splat_vals = (
            np.abs(cloud.values.astype(np.float64))
            if color_mode == "diverging"
            else cloud.values.astype(np.float64)
        )
        grid, origin = splat_to_grid(vx_coords, splat_vals, sigma, weight=weight)
        gmax = float(grid.max()) or 1.0
        grid_u8 = np.rint(255.0 * grid / gmax).astype(np.uint8)
        entry.update(
            grid_b64=_b64_array(grid_u8),
            grid_shape=[int(s) for s in grid_u8.shape],
            origin=[int(o) for o in origin],
            grid_step=float(grid_step),
        )
    return entry


def build_viewer_html(
    aligned: AlignedLigand | None,
    clouds: list[CloudData | None],
    shape_xyz: tuple[int, int, int],
    options: dict[str, Any],
    height: int = 700,
    export_filename: str = "ligand_view",
    dataset_badges: dict[str, dict[str, Any]] | None = None,
    panel_molecules: list[AlignedLigand | None] | None = None,
    panel_titles: list[str | None] | None = None,
    panel_subtitles: list[str | None] | None = None,
    panel_color_modes: list[str | None] | None = None,
    panel_colormaps: list[str | None] | None = None,
    panel_signed_scales: list[float | None] | None = None,
) -> str:
    """Assemble the complete self-contained HTML page for Streamlit components.html()."""
    cloud_mode = options.get("cloud_mode", "points")
    badges = dataset_badges or {}

    panels_payload = []
    for idx, c in enumerate(clouds):
        badge = None
        if c is not None:
            spec = CLOUD_SPEC_BY_KEY.get(c.key)
            if spec and spec.pred_dataset_code and spec.pred_dataset_code in badges:
                badge = badges[spec.pred_dataset_code]
        p_mol = panel_molecules[idx] if (panel_molecules and idx < len(panel_molecules)) else None
        p_title = panel_titles[idx] if (panel_titles and idx < len(panel_titles)) else None
        p_sub = panel_subtitles[idx] if (panel_subtitles and idx < len(panel_subtitles)) else None
        p_cmode = (
            panel_color_modes[idx]
            if (panel_color_modes and idx < len(panel_color_modes) and panel_color_modes[idx])
            else "density"
        )
        p_cmap = (
            panel_colormaps[idx]
            if (panel_colormaps and idx < len(panel_colormaps))
            else None
        )
        p_scale = (
            panel_signed_scales[idx]
            if (panel_signed_scales and idx < len(panel_signed_scales))
            else None
        )
        panels_payload.append(
            _encode_panel(
                c,
                cloud_mode=cloud_mode,
                badge=badge,
                molecule=p_mol,
                title_override=p_title,
                subtitle_override=p_sub,
                color_mode=p_cmode,
                colormap_override=p_cmap,
                signed_scale=p_scale,
            )
        )

    grid_span_xyz = [round(float(s) * VOXEL_SIZE_ANGSTROM, 3) for s in shape_xyz]
    payload: dict[str, Any] = {
        "height": int(height),
        "export_filename": export_filename,
        "grid_span_xyz": grid_span_xyz,
        "molecule": structure_to_viewer_payload(aligned) if aligned is not None else None,
        "panels": panels_payload,
        "options": options,
    }
    return _baked_template().replace("__PAYLOAD__", json.dumps(payload))
