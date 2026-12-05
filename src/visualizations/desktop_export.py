"""Export aligned ligand structure and 5 point clouds as a ready-to-open PyMOL / ChimeraX ZIP bundle."""

from __future__ import annotations

import io
import struct
import zipfile
from pathlib import Path

import numpy as np

from src.visualizations.chemistry import AlignedLigand
from src.visualizations.data_index import VOXEL_SIZE_ANGSTROM, CloudData, load_dense_zyx


def encode_mrc2014_bytes(
    dense_zyx: np.ndarray,
    voxel_size: float = VOXEL_SIZE_ANGSTROM,
) -> bytes:
    """Serialize a 3D `(z, y, x)` float32 density array to a valid CCP4/MRC2014 binary file."""
    arr = np.ascontiguousarray(dense_zyx, dtype="<f4")
    nz, ny, nx = arr.shape
    dmin = float(arr.min()) if arr.size else 0.0
    dmax = float(arr.max()) if arr.size else 0.0
    dmean = float(arr.mean()) if arr.size else 0.0
    rms = float(arr.std()) if arr.size else 0.0

    header = bytearray(1024)
    # Words 1..10: nc, nr, ns, mode(2=float32), ncstart, nrstart, nsstart, mx, my, mz
    struct.pack_into("<10i", header, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz)
    # Words 11..16: cella (Å), cellb (deg)
    struct.pack_into(
        "<6f",
        header,
        40,
        nx * voxel_size,
        ny * voxel_size,
        nz * voxel_size,
        90.0,
        90.0,
        90.0,
    )
    # Words 17..19: mapc=1 (X), mapr=2 (Y), maps=3 (Z)
    struct.pack_into("<3i", header, 64, 1, 2, 3)
    # Words 20..22: dmin, dmax, dmean
    struct.pack_into("<3f", header, 76, dmin, dmax, dmean)
    # Word 23: ispg (space group 1 = P1)
    struct.pack_into("<i", header, 88, 1)
    # Words 50..52: origin (x, y, z) = (0, 0, 0)
    struct.pack_into("<3f", header, 196, 0.0, 0.0, 0.0)
    # Word 53: MAP magic bytes at offset 208
    header[208:212] = b"MAP "
    # Word 54: little-endian IEEE machine stamp at offset 212
    header[212:216] = b"\x44\x41\x00\x00"
    # Word 55: rms at offset 216
    struct.pack_into("<f", header, 216, rms)
    # Word 56: nlabl = 1
    struct.pack_into("<i", header, 220, 1)
    label = b"Exported by ligand-identification visualizer (0.2 A/voxel)"
    header[224 : 224 + len(label)] = label

    return bytes(header) + arr.tobytes()


def format_aligned_cif(aligned: AlignedLigand) -> str:
    """Write a self-contained mmCIF with aligned ligand coordinates and _chem_comp_bond topology."""
    s = aligned.structure
    lines = [
        f"data_{s.sample_id}",
        "# Aligned to the 0.2 A/voxel cryo-EM density map frame",
        f"_chem_comp.id {s.comp_id}",
        f"_chem_comp.name '{s.metadata.name.replace(chr(39), '')}'",
        f"_chem_comp.formula '{s.metadata.formula}'",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    for i, (atom, xyz) in enumerate(zip(s.atoms, aligned.coords_xyz), start=1):
        aid = f'"{atom.atom_id}"' if ("'" in atom.atom_id or " " in atom.atom_id) else atom.atom_id
        lines.append(
            f"HETATM {i} {atom.element} {aid} . {s.comp_id} {s.chain or 'A'} 1 1 "
            f"{xyz[0]:.4f} {xyz[1]:.4f} {xyz[2]:.4f} 1.00 20.00 {s.resseq or '1'} {s.comp_id} {s.chain or 'A'} {aid} 1"
        )

    if s.bonds:
        lines.extend(
            [
                "#",
                "loop_",
                "_chem_comp_bond.comp_id",
                "_chem_comp_bond.atom_id_1",
                "_chem_comp_bond.atom_id_2",
                "_chem_comp_bond.value_order",
                "_chem_comp_bond.pdbx_aromatic_flag",
            ]
        )
        order_str = {1: "SING", 2: "DOUB", 3: "TRIP"}
        for b in s.bonds:
            a1 = s.atoms[b.atom1_idx].atom_id
            a2 = s.atoms[b.atom2_idx].atom_id
            a1_q = f'"{a1}"' if ("'" in a1 or " " in a1) else a1
            a2_q = f'"{a2}"' if ("'" in a2 or " " in a2) else a2
            lines.append(
                f"{s.comp_id} {a1_q} {a2_q} {order_str.get(b.order, 'SING')} {'Y' if b.aromatic else 'N'}"
            )
    lines.append("#")
    return "\n".join(lines) + "\n"


def format_cloud_pdb(cloud: CloudData, max_points: int = 10000) -> str:
    """Format a point cloud as pseudo-atom PDB records (B-factor = relative density * 100)."""
    coords = cloud.coords_xyz
    vals = cloud.values_norm
    n = len(coords)
    if max_points and n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        coords = coords[idx]
        vals = vals[idx]
    lines = [f"REMARK  Point cloud: {cloud.label} ({len(coords)} pts)"]
    for i, (xyz, v) in enumerate(zip(coords, vals), start=1):
        serial = i % 100000
        resseq = (i % 9999) + 1
        lines.append(
            f"HETATM{serial:5d}  PT  CLD A{resseq:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00{float(v)*100.0:6.2f}           X"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def build_desktop_bundle_zip(
    sample_id: str,
    aligned: AlignedLigand,
    cloud_paths: dict[str, Path | None],
    clouds: dict[str, CloudData],
) -> bytes:
    """Build an in-memory ZIP archive ready to open directly in PyMOL or ChimeraX."""
    buf = io.BytesIO()
    prefix = sample_id

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        cif_name = f"{prefix}_ligand.cif"
        zf.writestr(cif_name, format_aligned_cif(aligned))

        mrc_files: dict[str, str] = {}
        for key in ("no_threshold", "thresholded"):
            p = cloud_paths.get(key)
            if p is not None and p.exists():
                dense = load_dense_zyx(p)
                mrc_name = f"{prefix}_{key}.mrc"
                zf.writestr(mrc_name, encode_mrc2014_bytes(dense))
                mrc_files[key] = mrc_name

        pdb_files: dict[str, str] = {}
        for key in ("thresholded_uniform", "thresholded_probabilistic", "unthresholded_probabilistic"):
            c = clouds.get(key)
            if c is not None and c.displayed_count > 0:
                pdb_name = f"{prefix}_{key}.pdb"
                zf.writestr(pdb_name, format_cloud_pdb(c))
                pdb_files[key] = pdb_name

        # PyMOL script
        pml = [
            f"# PyMOL scene for {sample_id}",
            "# Run: pymol open_in_pymol.pml",
            "bg_color white",
            "set valence, 1",
            "set stick_radius, 0.16",
            "set sphere_scale, 0.25",
            f"load {cif_name}, ligand",
            "show sticks, ligand",
            "show spheres, ligand",
            "util.cbaw ligand",
            "",
        ]
        if "no_threshold" in mrc_files:
            pml.extend(
                [
                    f"load {mrc_files['no_threshold']}, map_no_threshold",
                    "isomesh mesh_no_threshold, map_no_threshold, 1.5",
                    "color slate, mesh_no_threshold",
                    "disable mesh_no_threshold",
                ]
            )
        if "thresholded" in mrc_files:
            pml.extend(
                [
                    f"load {mrc_files['thresholded']}, map_thresholded",
                    "isomesh mesh_thresholded, map_thresholded, 1.5",
                    "color marine, mesh_thresholded",
                ]
            )
        for key, fname in pdb_files.items():
            pml.extend(
                [
                    f"load {fname}, cloud_{key}",
                    f"hide everything, cloud_{key}",
                    f"show spheres, cloud_{key}",
                    f"set sphere_scale, 0.15, cloud_{key}",
                    f"set sphere_transparency, 0.45, cloud_{key}",
                    f"spectrum b, blue_cyan_yellow, cloud_{key}",
                    f"disable cloud_{key}",
                ]
            )
        pml.extend(["zoom ligand, 4", ""])
        zf.writestr("open_in_pymol.pml", "\n".join(pml))

        # ChimeraX script
        cxc = [
            f"# ChimeraX scene for {sample_id}",
            "# Run: chimerax open_in_chimerax.cxc",
            "set bgColor white",
            "lighting soft",
            "graphics silhouettes true",
            f"open {cif_name}",
            "style #1 ball",
            "color #1 byhetero",
        ]
        model_id = 2
        if "no_threshold" in mrc_files:
            cxc.extend(
                [
                    f"open {mrc_files['no_threshold']}",
                    f"volume #{model_id} style mesh color #64748b",
                    f"hide #{model_id} models",
                ]
            )
            model_id += 1
        if "thresholded" in mrc_files:
            cxc.extend(
                [
                    f"open {mrc_files['thresholded']}",
                    f"volume #{model_id} style surface transparency 65 color #0ea5e9",
                ]
            )
            model_id += 1
        for key, fname in pdb_files.items():
            cxc.extend(
                [
                    f"open {fname}",
                    f"style #{model_id} sphere",
                    f"size #{model_id} atomRadius 0.16",
                    f"color byattribute bfactor #{model_id} palette viridis",
                    f"transparency #{model_id} 40",
                    f"hide #{model_id} models",
                ]
            )
            model_id += 1
        cxc.extend(["view #1 pad 0.25", ""])
        zf.writestr("open_in_chimerax.cxc", "\n".join(cxc))

        readme = (
            f"Desktop Molecular Viewer Bundle for {sample_id}\n"
            f"=============================================\n\n"
            f"All files are pre-aligned in the shared 0.2 A/voxel coordinate frame.\n\n"
            f"PyMOL:\n  pymol open_in_pymol.pml\n\n"
            f"ChimeraX:\n  chimerax open_in_chimerax.cxc\n"
        )
        zf.writestr("README_EXPORT.txt", readme)

    return buf.getvalue()
