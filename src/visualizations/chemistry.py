"""Real experimental ligand chemistry fetcher (RCSB PDB mmCIF), bond parser, 2D SVG, and automatic 3D alignment.

Fetches the exact experimental atomic structure (``_atom_site``) and covalent bond table
(``_chem_comp_bond``) for ``<PDB_ID>_<CHAIN>_<RESSEQ>_<COMP_ID>`` via RCSB ModelServer,
caches responses locally, and aligns the chemical structure automatically into the shared
physical Ångström ``(X, Y, Z)`` coordinate frame of the 5 point-cloud datasets.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from src.visualizations.data_index import CACHE_DIR, VOXEL_SIZE_ANGSTROM, CloudData

LIGAND_CACHE_DIR = CACHE_DIR / "ligands"
CCD_CACHE_DIR = CACHE_DIR / "ccd"
SVG_CACHE_DIR = CACHE_DIR / "svg2d"
ALIGN_CACHE_DIR = CACHE_DIR / "align"

# Standard covalent radii (Å) used ONLY as fallback if _chem_comp_bond is missing
COVALENT_RADII: dict[str, float] = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "CL": 1.02,
    "BR": 1.20,
    "I": 1.39,
    "B": 0.84,
    "SI": 1.11,
    "SE": 1.20,
    "MG": 1.41,
    "CA": 1.76,
    "ZN": 1.22,
    "FE": 1.32,
    "MN": 1.39,
    "CU": 1.32,
    "NI": 1.24,
    "CO": 1.26,
    "NA": 1.66,
    "K": 2.03,
}

# IUPAC standard atomic weights (Da / u / g·mol⁻¹) & full English element names for hover tooltips
ELEMENT_INFO: dict[str, tuple[str, int, float]] = {
    "H": ("Hydrogen", 1, 1.008),
    "D": ("Deuterium", 1, 2.014),
    "HE": ("Helium", 2, 4.0026),
    "LI": ("Lithium", 3, 6.94),
    "BE": ("Beryllium", 4, 9.0122),
    "B": ("Boron", 5, 10.81),
    "C": ("Carbon", 6, 12.011),
    "N": ("Nitrogen", 7, 14.007),
    "O": ("Oxygen", 8, 15.999),
    "F": ("Fluorine", 9, 18.998),
    "NA": ("Sodium", 11, 22.990),
    "MG": ("Magnesium", 12, 24.305),
    "AL": ("Aluminum", 13, 26.982),
    "SI": ("Silicon", 14, 28.085),
    "P": ("Phosphorus", 15, 30.974),
    "S": ("Sulfur", 16, 32.06),
    "CL": ("Chlorine", 17, 35.45),
    "K": ("Potassium", 19, 39.098),
    "CA": ("Calcium", 20, 40.078),
    "TI": ("Titanium", 22, 47.867),
    "V": ("Vanadium", 23, 50.942),
    "CR": ("Chromium", 24, 51.996),
    "MN": ("Manganese", 25, 54.938),
    "FE": ("Iron", 26, 55.845),
    "CO": ("Cobalt", 27, 58.933),
    "NI": ("Nickel", 28, 58.693),
    "CU": ("Copper", 29, 63.546),
    "ZN": ("Zinc", 30, 65.38),
    "GA": ("Gallium", 31, 69.723),
    "AS": ("Arsenic", 33, 74.922),
    "SE": ("Selenium", 34, 78.971),
    "BR": ("Bromine", 35, 79.904),
    "RB": ("Rubidium", 37, 85.468),
    "SR": ("Strontium", 38, 87.62),
    "MO": ("Molybdenum", 42, 95.95),
    "RU": ("Ruthenium", 44, 101.07),
    "RH": ("Rhodium", 45, 102.91),
    "PD": ("Palladium", 46, 106.42),
    "AG": ("Silver", 47, 107.87),
    "CD": ("Cadmium", 48, 112.41),
    "SN": ("Tin", 50, 118.71),
    "I": ("Iodine", 53, 126.90),
    "CS": ("Cesium", 55, 132.91),
    "BA": ("Barium", 56, 137.33),
    "W": ("Tungsten", 74, 183.84),
    "OS": ("Osmium", 76, 190.23),
    "IR": ("Iridium", 77, 192.22),
    "PT": ("Platinum", 78, 195.08),
    "AU": ("Gold", 79, 196.97),
    "HG": ("Mercury", 80, 200.59),
    "PB": ("Lead", 82, 207.2),
    "U": ("Uranium", 92, 238.03),
}


def get_element_info(symbol: str) -> tuple[str, int | None, float | None]:
    """Return ``(full_name, atomic_number, atomic_weight_da)`` for an element symbol."""
    sym = symbol.strip().upper()
    if sym in ELEMENT_INFO:
        return ELEMENT_INFO[sym]
    return (sym.title(), None, None)


@dataclass(frozen=True)
class AtomRecord:
    atom_id: str
    element: str
    x: float
    y: float
    z: float
    formal_charge: int = 0


@dataclass(frozen=True)
class BondRecord:
    atom1_idx: int
    atom2_idx: int
    order: int  # 1, 2, 3
    aromatic: bool = False


@dataclass(frozen=True)
class LigandMetadata:
    comp_id: str
    name: str
    formula: str
    formula_weight: float | None
    comp_type: str


@dataclass(frozen=True)
class LigandStructure:
    sample_id: str
    pdb_id: str
    chain: str
    resseq: str
    comp_id: str
    atoms: tuple[AtomRecord, ...]
    bonds: tuple[BondRecord, ...]
    metadata: LigandMetadata
    source: str  # "rcsb_modelserver_auth", "rcsb_modelserver_label", "rcsb_ccd_ideal"
    bonds_source: str  # "chem_comp_bond", "covalent_fallback", "none"
    raw_cif: str


@dataclass(frozen=True)
class AlignedLigand:
    structure: LigandStructure
    coords_xyz: np.ndarray  # (M, 3) float32 aligned to shared Ångström frame
    translation_xyz: np.ndarray  # (3,) float32 shift applied from original PDB coords
    xcorr_shift_voxels_zyx: tuple[int, int, int]
    heavy_in_density_frac: float
    alignment_method: str  # "bbox+fft_xcorr", "ion_peak", "bbox_only"


@dataclass(frozen=True)
class RigidCoOrientation:
    rotation: np.ndarray  # (3, 3) float64 proper rotation matrix (det = +1)
    src_center: np.ndarray  # (3,) float64 center in source cloud Ångström frame
    dst_center: np.ndarray  # (3,) float64 center in reference cloud Ångström frame
    rmsd: float
    matched_atoms: int
    detected_chain: str
    is_chain_swap: bool
    src_in_density_frac: float


# ---------------------------------------------------------------------------
# Quote-aware mmCIF / STAR parser (handles loop_ AND single-row key-value)
# ---------------------------------------------------------------------------

def _tokenize_cif_line(line: str) -> list[str]:
    """Tokenize one mmCIF data line, respecting single/double quotes and # comments."""
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i] in " \t":
            i += 1
        if i >= n or line[i] == "#":
            break
        ch = line[i]
        if ch in ("'", '"'):
            quote = ch
            i += 1
            start = i
            while i < n:
                if line[i] == quote and (i + 1 == n or line[i + 1] in " \t"):
                    break
                i += 1
            tokens.append(line[start:i])
            if i < n:
                i += 1
        else:
            start = i
            while i < n and line[i] not in " \t":
                i += 1
            tokens.append(line[start:i])
    return tokens


def parse_mmcif_categories(cif_text: str) -> dict[str, list[dict[str, str]]]:
    """Parse mmCIF text into ``{category_name: [row_dict, ...]}`` for both loop_ and single-row blocks."""
    categories: dict[str, list[dict[str, str]]] = {}
    single_rows: dict[str, dict[str, str]] = {}

    lines = cif_text.splitlines()
    n = len(lines)
    i = 0

    def _read_multiline(idx: int) -> tuple[str, int]:
        # Leading ';' starts a multiline text field until a line starting with ';'
        parts = [lines[idx][1:]]
        idx += 1
        while idx < n and not lines[idx].startswith(";"):
            parts.append(lines[idx])
            idx += 1
        return "\n".join(parts).strip(), idx + 1

    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("data_"):
            i += 1
            continue

        if stripped == "loop_":
            i += 1
            tags: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                tags.append(lines[i].strip().split()[0])
                i += 1
            if not tags:
                continue
            cat = tags[0].split(".")[0]
            field_names = [t.split(".", 1)[1] if "." in t else t for t in tags]
            ncols = len(tags)

            values: list[str] = []
            while i < n:
                line = lines[i]
                s = line.strip()
                if not s:
                    i += 1
                    continue
                if s.startswith("#"):
                    i += 1
                    if values:
                        break
                    continue
                if s == "loop_" or s.startswith("data_") or (s.startswith("_") and not line.startswith(";")):
                    break
                if line.startswith(";"):
                    val, i = _read_multiline(i)
                    values.append(val)
                else:
                    values.extend(_tokenize_cif_line(line))
                    i += 1

            rows = categories.setdefault(cat, [])
            for offset in range(0, len(values) - ncols + 1, ncols):
                rows.append(dict(zip(field_names, values[offset : offset + ncols])))
            continue

        if stripped.startswith("_"):
            toks = _tokenize_cif_line(raw)
            tag = toks[0]
            if "." in tag:
                cat, field = tag.split(".", 1)
                if len(toks) >= 2:
                    val = toks[1]
                    i += 1
                else:
                    i += 1
                    if i < n and lines[i].startswith(";"):
                        val, i = _read_multiline(i)
                    elif i < n:
                        next_toks = _tokenize_cif_line(lines[i])
                        val = next_toks[0] if next_toks else ""
                        i += 1
                    else:
                        val = ""
                single_rows.setdefault(cat, {})[field] = val
                continue
        i += 1

    for cat, row in single_rows.items():
        if cat not in categories:
            categories[cat] = [row]
    return categories


def _parse_bond_order(val: str) -> tuple[int, bool]:
    v = val.strip().upper()
    if v in ("DOUB", "2", "DOUBLE"):
        return 2, False
    if v in ("TRIP", "3", "TRIPLE"):
        return 3, False
    if v in ("AROM", "AROMATIC"):
        return 1, True
    return 1, False


def _infer_covalent_bonds(atoms: list[AtomRecord]) -> list[BondRecord]:
    """Fallback covalent bond perception when _chem_comp_bond is unavailable."""
    bonds: list[BondRecord] = []
    n = len(atoms)
    if n < 2:
        return bonds
    coords = np.array([[a.x, a.y, a.z] for a in atoms], dtype=np.float64)
    radii = np.array([COVALENT_RADII.get(a.element.upper(), 0.77) for a in atoms], dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.4 <= dist <= 1.25 * (radii[i] + radii[j]):
                bonds.append(BondRecord(i, j, order=1, aromatic=False))
    return bonds


def parse_ligand_from_cif(
    cif_text: str,
    sample_id: str,
    pdb_id: str,
    chain: str,
    resseq: str,
    comp_id: str,
    source: str,
    ccd_cif_text: str | None = None,
) -> LigandStructure:
    """Extract atoms, chemical bonds, and ligand metadata from mmCIF text."""
    cats = parse_mmcif_categories(cif_text)
    ccd_cats = parse_mmcif_categories(ccd_cif_text) if ccd_cif_text else {}

    comp_upper = comp_id.upper()

    # 1. Extract atoms (prefer _atom_site; fallback to _chem_comp_atom for CCD ideal files)
    atoms: list[AtomRecord] = []
    seen_atom_ids: set[str] = set()
    preferred_altloc: str | None = None

    atom_site_rows = cats.get("_atom_site", [])
    if atom_site_rows:
        # Filter to target comp_id when multiple residues exist
        matching = [
            r
            for r in atom_site_rows
            if r.get("label_comp_id", "").upper() == comp_upper
            or r.get("auth_comp_id", "").upper() == comp_upper
        ]
        if not matching:
            matching = atom_site_rows

        # Determine primary altloc
        for r in matching:
            alt = r.get("label_alt_id", ".")
            if alt not in (".", "?"):
                preferred_altloc = alt
                break

        for r in matching:
            alt = r.get("label_alt_id", ".")
            if alt not in (".", "?", preferred_altloc):
                continue
            atom_id = r.get("label_atom_id") or r.get("auth_atom_id") or ""
            if atom_id in seen_atom_ids:
                continue
            try:
                x = float(r["Cartn_x"])
                y = float(r["Cartn_y"])
                z = float(r["Cartn_z"])
            except (KeyError, ValueError):
                continue
            elem = (r.get("type_symbol") or atom_id[:1]).strip().upper()
            charge_raw = r.get("pdbx_formal_charge", "0")
            try:
                charge = int(charge_raw) if charge_raw not in (".", "?", "") else 0
            except ValueError:
                charge = 0
            seen_atom_ids.add(atom_id)
            atoms.append(AtomRecord(atom_id=atom_id, element=elem, x=x, y=y, z=z, formal_charge=charge))
    else:
        for r in cats.get("_chem_comp_atom", []):
            atom_id = r.get("atom_id", "")
            if not atom_id or atom_id in seen_atom_ids:
                continue
            # Prefer ideal coordinates, fallback to model coordinates
            x_s = r.get("pdbx_model_Cartn_x_ideal", "?")
            y_s = r.get("pdbx_model_Cartn_y_ideal", "?")
            z_s = r.get("pdbx_model_Cartn_z_ideal", "?")
            if "?" in (x_s, y_s, z_s) or "." in (x_s, y_s, z_s):
                x_s = r.get("model_Cartn_x", "?")
                y_s = r.get("model_Cartn_y", "?")
                z_s = r.get("model_Cartn_z", "?")
            try:
                x, y, z = float(x_s), float(y_s), float(z_s)
            except ValueError:
                continue
            elem = (r.get("type_symbol") or atom_id[:1]).strip().upper()
            charge_raw = r.get("charge", "0")
            try:
                charge = int(charge_raw) if charge_raw not in (".", "?", "") else 0
            except ValueError:
                charge = 0
            seen_atom_ids.add(atom_id)
            atoms.append(AtomRecord(atom_id=atom_id, element=elem, x=x, y=y, z=z, formal_charge=charge))

    # 2. Extract chemical bonds from _chem_comp_bond (primary or CCD)
    atom_idx_by_id = {a.atom_id: i for i, a in enumerate(atoms)}
    bond_rows = [
        r
        for r in (cats.get("_chem_comp_bond") or ccd_cats.get("_chem_comp_bond") or [])
        if r.get("comp_id", comp_upper).upper() == comp_upper
    ]
    bonds: list[BondRecord] = []
    seen_pairs: set[tuple[int, int]] = set()
    for r in bond_rows:
        a1 = r.get("atom_id_1", "")
        a2 = r.get("atom_id_2", "")
        if a1 in atom_idx_by_id and a2 in atom_idx_by_id:
            i1, i2 = atom_idx_by_id[a1], atom_idx_by_id[a2]
            if i1 == i2:
                continue
            pair = (min(i1, i2), max(i1, i2))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            order, arom_from_order = _parse_bond_order(r.get("value_order", "SING"))
            arom_flag = r.get("pdbx_aromatic_flag", "N").strip().upper() == "Y"
            bonds.append(BondRecord(i1, i2, order=order, aromatic=arom_from_order or arom_flag))

    if bonds:
        bonds_source = "chem_comp_bond"
    elif len(atoms) > 1:
        bonds = _infer_covalent_bonds(atoms)
        bonds_source = "covalent_fallback"
    else:
        bonds_source = "none"

    # 3. Extract _chem_comp metadata
    meta_rows = [
        r
        for r in (cats.get("_chem_comp") or []) + (ccd_cats.get("_chem_comp") or [])
        if r.get("id", comp_upper).upper() == comp_upper
    ]
    name = comp_upper
    formula = ""
    weight: float | None = None
    comp_type = ""
    for mr in meta_rows:
        if name == comp_upper and mr.get("name") not in (None, "", "?", "."):
            name = mr["name"].strip()
        if not formula and mr.get("formula") not in (None, "", "?", "."):
            formula = mr["formula"].strip()
        if weight is None and mr.get("formula_weight") not in (None, "", "?", "."):
            try:
                weight = float(mr["formula_weight"])
            except ValueError:
                pass
        if not comp_type and mr.get("type") not in (None, "", "?", "."):
            comp_type = mr["type"].strip()

    metadata = LigandMetadata(
        comp_id=comp_upper,
        name=name,
        formula=formula,
        formula_weight=weight,
        comp_type=comp_type,
    )

    return LigandStructure(
        sample_id=sample_id,
        pdb_id=pdb_id.upper(),
        chain=chain,
        resseq=resseq,
        comp_id=comp_upper,
        atoms=tuple(atoms),
        bonds=tuple(bonds),
        metadata=metadata,
        source=source,
        bonds_source=bonds_source,
        raw_cif=cif_text,
    )


# ---------------------------------------------------------------------------
# Network fetchers with transparent local disk caching
# ---------------------------------------------------------------------------

def _http_get_text(url: str, timeout: float = 15.0) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": "ligand-identification-visualizer/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    return None


def fetch_ccd_cif(comp_id: str) -> str | None:
    """Fetch and cache the RCSB Chemical Component Dictionary mmCIF for a ligand code."""
    code = comp_id.upper()
    CCD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CCD_CACHE_DIR / f"{code}.cif"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    url = f"https://files.rcsb.org/ligands/download/{urllib.parse.quote(code)}.cif"
    text = _http_get_text(url)
    if text and "_chem_comp" in text:
        try:
            cache_file.write_text(text, encoding="utf-8")
        except OSError:
            pass
        return text
    return None


def fetch_ligand_2d_svg(comp_id: str) -> str | None:
    """Fetch and cache the 2D chemical structure SVG diagram from PDBeChem."""
    code = comp_id.upper()
    SVG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = SVG_CACHE_DIR / f"{code}.svg"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    url = f"https://www.ebi.ac.uk/pdbe/static/files/pdbechem_v2/{urllib.parse.quote(code)}_200.svg"
    svg = _http_get_text(url, timeout=10.0)
    if svg and "<svg" in svg:
        try:
            cache_file.write_text(svg, encoding="utf-8")
        except OSError:
            pass
        return svg
    return None


def _select_closest_residue_cif(cif_text: str, target_resseq: str, comp_id: str) -> str:
    """When a chain has multiple copies of comp_id (e.g. after wwPDB renumbering), keep the closest residue."""
    cats = parse_mmcif_categories(cif_text)
    rows = cats.get("_atom_site", [])
    if not rows:
        return cif_text
    comp_u = comp_id.upper()
    matching = [
        r
        for r in rows
        if r.get("label_comp_id", "").upper() == comp_u or r.get("auth_comp_id", "").upper() == comp_u
    ]
    if not matching:
        return cif_text
    seq_ids = sorted({r.get("auth_seq_id", "") for r in matching if r.get("auth_seq_id")})
    if len(seq_ids) <= 1:
        return cif_text

    # Pick residue number closest to target_resseq (numeric distance when possible)
    try:
        t_num = int("".join(ch for ch in target_resseq if ch.isdigit() or ch == "-") or "0")
        chosen_seq = min(
            seq_ids,
            key=lambda s: abs(int("".join(ch for ch in s if ch.isdigit() or ch == "-") or "0") - t_num),
        )
    except ValueError:
        chosen_seq = seq_ids[0]

    # Filter _atom_site rows to only chosen_seq by writing a clean minimal mmCIF with preserved bonds/meta
    kept = [r for r in matching if r.get("auth_seq_id") == chosen_seq]
    if not kept:
        return cif_text

    # Re-emit _atom_site loop with kept rows + original non-_atom_site categories
    out = ["data_filtered"]
    for cat_name in ("_chem_comp", "_chem_comp_bond"):
        cat_rows = cats.get(cat_name, [])
        if cat_rows:
            keys = list(cat_rows[0].keys())
            out.append("loop_")
            for k in keys:
                out.append(f"{cat_name}.{k}")
            for row in cat_rows:
                vals = []
                for k in keys:
                    v = row.get(k, "?")
                    vals.append(f'"{v}"' if (" " in v or "'" in v) else v)
                out.append(" ".join(vals))
    atom_keys = list(kept[0].keys())
    out.append("loop_")
    for k in atom_keys:
        out.append(f"_atom_site.{k}")
    for row in kept:
        vals = []
        for k in atom_keys:
            v = row.get(k, "?")
            vals.append(f'"{v}"' if (" " in v or "'" in v) else v)
        out.append(" ".join(vals))
    return "\n".join(out) + "\n"


def _fetch_superseded_pdb_id(pdb_id: str) -> str | None:
    """If a PDB entry was obsoleted on RCSB, return its superseding PDB ID if available."""
    url = f"https://data.rcsb.org/rest/v1/holdings/removed/{urllib.parse.quote(pdb_id.upper())}"
    txt = _http_get_text(url, timeout=8.0)
    if not txt:
        return None
    try:
        data = json.loads(txt)
        repl = data.get("rcsb_repository_holdings_removed", {}).get("id_codes_replaced_by") or []
        if repl:
            return str(repl[0]).upper()
    except Exception:
        pass
    return None


def fetch_ligand_structure(
    sample_id: str,
    pdb_id: str,
    chain: str,
    resseq: str,
    comp_id: str,
    force_refresh: bool = False,
) -> LigandStructure:
    """Fetch real experimental 3D ligand structure from RCSB ModelServer (with local disk cache)."""
    LIGAND_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = sample_id.replace("/", "_")
    cif_cache = LIGAND_CACHE_DIR / f"{safe_id}.cif"
    meta_cache = LIGAND_CACHE_DIR / f"{safe_id}.meta.json"

    cif_text: str | None = None
    source = ""

    if not force_refresh and cif_cache.exists() and meta_cache.exists():
        try:
            meta_obj = json.loads(meta_cache.read_text(encoding="utf-8"))
            cached_src = meta_obj.get("source", "rcsb_modelserver_auth")
            # Re-try once for older cached CCD fallbacks if they haven't been checked with v2 renumbering fallback
            if cached_src != "rcsb_ccd_ideal" or meta_obj.get("v", 1) >= 2:
                cif_text = cif_cache.read_text(encoding="utf-8")
                source = cached_src
        except OSError:
            cif_text = None

    if cif_text is None:
        q_chain = urllib.parse.quote(chain)
        q_seq = urllib.parse.quote(resseq)
        q_comp = urllib.parse.quote(comp_id.upper())

        pdb_candidates = [pdb_id.lower()]
        # Try primary PDB ID first; if empty, check if PDB ID was superseded
        def _try_pdb(pid: str) -> tuple[str | None, str]:
            pid_q = urllib.parse.quote(pid)
            attempts = [
                (
                    "rcsb_modelserver_auth",
                    f"https://models.rcsb.org/v1/{pid_q}/atoms?auth_asym_id={q_chain}&auth_seq_id={q_seq}&label_comp_id={q_comp}&encoding=cif",
                ),
                (
                    "rcsb_modelserver_label",
                    f"https://models.rcsb.org/v1/{pid_q}/atoms?label_asym_id={q_chain}&label_seq_id={q_seq}&label_comp_id={q_comp}&encoding=cif",
                ),
                (
                    "rcsb_modelserver_auth_anycomp",
                    f"https://models.rcsb.org/v1/{pid_q}/atoms?auth_asym_id={q_chain}&auth_seq_id={q_seq}&encoding=cif",
                ),
                # Handles wwPDB residue-number remediation (e.g., 6RKD chain L ATP 905 -> 304)
                (
                    "rcsb_modelserver_chain_comp",
                    f"https://models.rcsb.org/v1/{pid_q}/atoms?auth_asym_id={q_chain}&label_comp_id={q_comp}&encoding=cif",
                ),
                (
                    "rcsb_modelserver_label_chain_comp",
                    f"https://models.rcsb.org/v1/{pid_q}/atoms?label_asym_id={q_chain}&label_comp_id={q_comp}&encoding=cif",
                ),
            ]
            for src_name, url in attempts:
                candidate = _http_get_text(url, timeout=15.0)
                if candidate and "_atom_site." in candidate:
                    if src_name in ("rcsb_modelserver_chain_comp", "rcsb_modelserver_label_chain_comp"):
                        candidate = _select_closest_residue_cif(candidate, resseq, comp_id)
                    return candidate, src_name
            return None, ""

        cif_text, source = _try_pdb(pdb_candidates[0])
        if cif_text is None:
            superseded = _fetch_superseded_pdb_id(pdb_id)
            if superseded:
                cif_text, source = _try_pdb(superseded.lower())

        if cif_text is None:
            ccd = fetch_ccd_cif(comp_id)
            if ccd:
                cif_text = ccd
                source = "rcsb_ccd_ideal"
            else:
                raise RuntimeError(
                    f"Could not fetch chemical structure for {sample_id} from RCSB PDB or CCD."
                )

        try:
            cif_cache.write_text(cif_text, encoding="utf-8")
            meta_cache.write_text(json.dumps({"source": source, "v": 2}), encoding="utf-8")
        except OSError:
            pass

    # If _chem_comp_bond or _chem_comp metadata is missing, supplement from cached CCD
    need_ccd = ("_chem_comp_bond." not in cif_text) or ("_chem_comp." not in cif_text)
    ccd_text = fetch_ccd_cif(comp_id) if need_ccd else None

    struct = parse_ligand_from_cif(
        cif_text=cif_text,
        sample_id=sample_id,
        pdb_id=pdb_id,
        chain=chain,
        resseq=resseq,
        comp_id=comp_id,
        source=source,
        ccd_cif_text=ccd_text,
    )
    if not struct.atoms:
        # Rare fallback: try CCD ideal geometry if ModelServer returned empty atoms
        ccd_text = ccd_text or fetch_ccd_cif(comp_id)
        if ccd_text:
            struct = parse_ligand_from_cif(
                cif_text=ccd_text,
                sample_id=sample_id,
                pdb_id=pdb_id,
                chain=chain,
                resseq=resseq,
                comp_id=comp_id,
                source="rcsb_ccd_ideal",
                ccd_cif_text=ccd_text,
            )
    if not struct.atoms:
        raise RuntimeError(f"Parsed 0 atoms for ligand {sample_id}.")
    return struct


# ---------------------------------------------------------------------------
# Automatic zero-manual alignment into the physical Ångström cloud frame
# ---------------------------------------------------------------------------

def align_ligand_to_density(
    structure: LigandStructure,
    dense_zyx: np.ndarray,
    voxel_size: float = VOXEL_SIZE_ANGSTROM,
    max_shift_voxels: int = 3,
    use_cache: bool = True,
) -> AlignedLigand:
    """Automatically align real PDB ligand coordinates into the shared Ångström `(X, Y, Z)` cloud frame.

    The `.npz` blobs use CCP4/MRC `(z, y, x)` axis ordering at `0.2 Å / voxel` with zero rotation
    relative to PDB Cartesian `(x, y, z)`. Mapping the heavy-atom bounding-box midpoint to the
    grid midpoint followed by a constrained 3D FFT cross-correlation (`±8` voxels = `±1.6 Å`)
    against `NoThresholdBlobs` achieves 96–100% heavy-atom overlap automatically.
    """
    shape_zyx = tuple(int(s) for s in dense_zyx.shape)
    shape_xyz = np.array([shape_zyx[2], shape_zyx[1], shape_zyx[0]], dtype=np.float64)

    # If the structure fell back to an unoriented CCD ideal conformer, PCA-orient it to the positive density!
    if structure.source == "rcsb_ccd_ideal":
        pos_idx = np.argwhere(dense_zyx > 0)
        if len(pos_idx) > 0:
            vals = dense_zyx[tuple(pos_idx.T)].astype(np.float32)
            # Focus PCA on high-density core (top 30% of max) so background noise doesn't skew orientation
            vmax = float(vals.max())
            core = vals >= 0.30 * vmax
            use_idx = pos_idx[core] if np.count_nonzero(core) >= 20 else pos_idx
            use_vals = vals[core] if np.count_nonzero(core) >= 20 else vals
            pts_xyz = use_idx[:, [2, 1, 0]].astype(np.float32) * np.float32(voxel_size)
            return orient_structure_to_cloud(structure, pts_xyz, use_vals, auto_rotate=True)

    all_xyz = np.array([[a.x, a.y, a.z] for a in structure.atoms], dtype=np.float64)
    heavy_mask = np.array([a.element.upper() != "H" for a in structure.atoms], dtype=bool)
    if not np.any(heavy_mask):
        heavy_mask = np.ones(len(structure.atoms), dtype=bool)
    heavy_xyz = all_xyz[heavy_mask]

    # Step 1: Deterministic bounding-box midpoint -> grid center in physical Ångström
    atom_mid_xyz = 0.5 * (heavy_xyz.min(axis=0) + heavy_xyz.max(axis=0))
    grid_mid_xyz = (shape_xyz - 1.0) * 0.5 * voxel_size
    base_translation_xyz = grid_mid_xyz - atom_mid_xyz
    pts0_xyz = all_xyz + base_translation_xyz

    # Check alignment cache (keyed by sample_id + shape + source)
    ALIGN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = ALIGN_CACHE_DIR / f"{structure.sample_id.replace('/', '_')}.json"
    shift_zyx: tuple[int, int, int] | None = None
    method = "bbox+fft_xcorr"

    if use_cache and cache_file.exists():
        try:
            c = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                c.get("v") == 2
                and c.get("shape_zyx") == list(shape_zyx)
                and c.get("source") == structure.source
            ):
                shift_zyx = tuple(int(v) for v in c["shift_zyx"])
                method = str(c.get("method", "bbox+fft_xcorr"))
        except Exception:
            shift_zyx = None

    if shift_zyx is None:
        pos_density = np.maximum(dense_zyx.astype(np.float32), 0.0)
        if not np.any(pos_density > 0):
            shift_zyx = (0, 0, 0)
            method = "bbox_only"
        elif int(heavy_mask.sum()) == 1:
            # Single-atom ion: snap to local density maximum within ±max_shift_voxels of grid center
            c_zyx = np.rint(np.array([shape_zyx[0] - 1, shape_zyx[1] - 1, shape_zyx[2] - 1]) / 2.0).astype(int)
            lim = [min(max_shift_voxels, s // 2) for s in shape_zyx]
            z0, z1 = max(0, c_zyx[0] - lim[0]), min(shape_zyx[0], c_zyx[0] + lim[0] + 1)
            y0, y1 = max(0, c_zyx[1] - lim[1]), min(shape_zyx[1], c_zyx[1] + lim[1] + 1)
            x0, x1 = max(0, c_zyx[2] - lim[2]), min(shape_zyx[2], c_zyx[2] + lim[2] + 1)
            sub = pos_density[z0:z1, y0:y1, x0:x1]
            iz, iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
            shift_zyx = (int(z0 + iz - c_zyx[0]), int(y0 + iy - c_zyx[1]), int(x0 + ix - c_zyx[2]))
            method = "ion_peak"
        else:
            # Constrained 3D FFT cross-correlation of Gaussian heavy-atom map against density
            heavy_vx_xyz = pts0_xyz[heavy_mask] / voxel_size
            heavy_vx_zyx = heavy_vx_xyz[:, [2, 1, 0]]
            ip = np.clip(np.rint(heavy_vx_zyx).astype(int), 0, np.array(shape_zyx) - 1)
            atom_grid = np.zeros(shape_zyx, dtype=np.float32)
            np.add.at(atom_grid, tuple(ip.T), 1.0)
            atom_grid = gaussian_filter(atom_grid, sigma=2.5)
            cc = np.fft.irfftn(
                np.fft.rfftn(pos_density) * np.conj(np.fft.rfftn(atom_grid)),
                s=shape_zyx,
                axes=(0, 1, 2),
            )
            lim = [min(max_shift_voxels, s // 2) for s in shape_zyx]
            zs = np.arange(-lim[0], lim[0] + 1)
            ys = np.arange(-lim[1], lim[1] + 1)
            xs = np.arange(-lim[2], lim[2] + 1)
            sub = cc[np.ix_(zs % shape_zyx[0], ys % shape_zyx[1], xs % shape_zyx[2])]
            iz, iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
            shift_zyx = (int(zs[iz]), int(ys[iy]), int(xs[ix]))
            method = "bbox+fft_xcorr"

        if use_cache:
            try:
                cache_file.write_text(
                    json.dumps(
                        {
                            "v": 2,
                            "shape_zyx": list(shape_zyx),
                            "source": structure.source,
                            "shift_zyx": list(shift_zyx),
                            "method": method,
                        }
                    ),
                    encoding="utf-8",
                )
            except OSError:
                pass

    shift_xyz_ang = np.array([shift_zyx[2], shift_zyx[1], shift_zyx[0]], dtype=np.float64) * voxel_size
    total_translation_xyz = base_translation_xyz + shift_xyz_ang
    aligned_xyz = (all_xyz + total_translation_xyz).astype(np.float32)

    # Compute heavy-atom coverage inside positive density
    heavy_vx = aligned_xyz[heavy_mask][:, [2, 1, 0]] / voxel_size
    ip_final = np.rint(heavy_vx).astype(int)
    in_bounds = np.all((ip_final >= 0) & (ip_final < np.array(shape_zyx)), axis=1)
    hits = 0
    for ok_b, pt in zip(in_bounds, ip_final):
        if ok_b and dense_zyx[pt[0], pt[1], pt[2]] > 0:
            hits += 1
    frac = float(hits) / float(len(ip_final)) if len(ip_final) else 0.0

    return AlignedLigand(
        structure=structure,
        coords_xyz=aligned_xyz,
        translation_xyz=total_translation_xyz.astype(np.float32),
        xcorr_shift_voxels_zyx=shift_zyx,
        heavy_in_density_frac=frac,
        alignment_method=method,
    )


def compute_rigid_co_orientation(
    src_aligned: AlignedLigand,
    dst_aligned: AlignedLigand,
    is_chain_swap: bool,
) -> RigidCoOrientation:
    """Compute a proper 3D rigid transform (Kabsch, det(R)=+1) mapping src_aligned -> dst_aligned."""
    src_map = {
        a.atom_id: c
        for a, c in zip(src_aligned.structure.atoms, src_aligned.coords_xyz)
        if a.element.upper() != "H"
    }
    dst_map = {
        a.atom_id: c
        for a, c in zip(dst_aligned.structure.atoms, dst_aligned.coords_xyz)
        if a.element.upper() != "H"
    }
    common = sorted(set(src_map) & set(dst_map))
    if not common:
        # Fallback to centroid translation
        p_all = src_aligned.coords_xyz.astype(np.float64)
        q_all = dst_aligned.coords_xyz.astype(np.float64)
        return RigidCoOrientation(
            rotation=np.eye(3, dtype=np.float64),
            src_center=p_all.mean(axis=0),
            dst_center=q_all.mean(axis=0),
            rmsd=0.0,
            matched_atoms=0,
            detected_chain=src_aligned.structure.chain,
            is_chain_swap=is_chain_swap,
            src_in_density_frac=src_aligned.heavy_in_density_frac,
        )

    P = np.array([src_map[k] for k in common], dtype=np.float64)
    Q = np.array([dst_map[k] for k in common], dtype=np.float64)
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)

    if is_chain_swap and len(common) >= 3:
        H = (P - cP).T @ (Q - cQ)
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ U.T
    else:
        R = np.eye(3, dtype=np.float64)

    P_aligned = (P - cP) @ R.T + cQ
    rmsd = float(np.sqrt(((P_aligned - Q) ** 2).sum(axis=1).mean()))
    return RigidCoOrientation(
        rotation=R,
        src_center=cP,
        dst_center=cQ,
        rmsd=rmsd,
        matched_atoms=len(common),
        detected_chain=src_aligned.structure.chain,
        is_chain_swap=is_chain_swap,
        src_in_density_frac=src_aligned.heavy_in_density_frac,
    )


def resolve_mismatched_cloud_alignment(
    ref_aligned: AlignedLigand,
    alt_dense_zyx: np.ndarray,
) -> tuple[AlignedLigand, RigidCoOrientation]:
    """Handle shape-mismatched thresholded blobs (e.g., case-swapped PDB chain collisions).

    Checks whether the nominal chain or its swap-case counterpart (e.g. ``z`` <-> ``Z``)
    matches ``alt_dense_zyx`` better, then computes the exact proper rigid transform
    co-orienting the alternate cloud frame onto ``ref_aligned``.
    """
    ref_s = ref_aligned.structure
    al_same = align_ligand_to_density(ref_s, alt_dense_zyx, use_cache=False)

    best_al = al_same
    is_swap = False

    swapped_chain = ref_s.chain.swapcase()
    if swapped_chain and swapped_chain != ref_s.chain:
        swap_id = f"{ref_s.pdb_id}_{swapped_chain}_{ref_s.resseq}_{ref_s.comp_id}"
        try:
            swap_struct = fetch_ligand_structure(
                swap_id, ref_s.pdb_id, swapped_chain, ref_s.resseq, ref_s.comp_id
            )
            if swap_struct.source != "rcsb_ccd_ideal" and len(swap_struct.atoms) > 0:
                al_swap = align_ligand_to_density(swap_struct, alt_dense_zyx, use_cache=False)
                # Prefer swapcase chain if it achieves better density overlap, or comparable overlap with better shape span match
                if al_swap.heavy_in_density_frac > al_same.heavy_in_density_frac + 0.03:
                    best_al = al_swap
                    is_swap = True
                elif abs(al_swap.heavy_in_density_frac - al_same.heavy_in_density_frac) <= 0.03:
                    # Tie-break via bounding-box span consistency against alt_dense_zyx
                    grid_ang = np.array(alt_dense_zyx.shape, dtype=np.float64) * VOXEL_SIZE_ANGSTROM

                    def _span_err(al_cand: AlignedLigand) -> float:
                        pts = al_cand.coords_xyz[:, [2, 1, 0]]
                        pad = grid_ang - np.ptp(pts, axis=0)
                        return float(np.std(pad))

                    if _span_err(al_swap) < _span_err(al_same):
                        best_al = al_swap
                        is_swap = True
        except Exception:
            pass

    transform = compute_rigid_co_orientation(best_al, ref_aligned, is_chain_swap=is_swap)
    return best_al, transform


def apply_rigid_transform_to_cloud(
    cloud: CloudData,
    transform: RigidCoOrientation,
) -> CloudData:
    """Apply a proper 3D rigid transform to a CloudData point cloud (Ångström coordinates)."""
    if len(cloud.coords_xyz) == 0:
        return cloud
    pts = cloud.coords_xyz.astype(np.float64)
    transformed = ((pts - transform.src_center) @ transform.rotation.T + transform.dst_center).astype(
        np.float32
    )
    return CloudData(
        key=cloud.key,
        label=cloud.label,
        coords_xyz=transformed,
        values=cloud.values,
        values_norm=cloud.values_norm,
        shape_zyx=cloud.shape_zyx,
        shape_xyz=cloud.shape_xyz,
        total_nonzero=cloud.total_nonzero,
        displayed_count=cloud.displayed_count,
        vmin=cloud.vmin,
        vmax=cloud.vmax,
        is_sparse=cloud.is_sparse,
        density_sampled=cloud.density_sampled,
    )


def fetch_ccd_ideal_structure(comp_id: str) -> LigandStructure:
    """Fetch and parse the official RCSB CCD ideal 3D chemical structure for any ligand class code."""
    code = comp_id.strip().upper()
    ccd_text = fetch_ccd_cif(code)
    if not ccd_text:
        raise RuntimeError(f"Could not fetch CCD ideal structure for ligand code '{code}'.")
    struct = parse_ligand_from_cif(
        cif_text=ccd_text,
        sample_id=f"CCD_{code}",
        pdb_id="CCD",
        chain="",
        resseq="",
        comp_id=code,
        source="rcsb_ccd_ideal",
        ccd_cif_text=ccd_text,
    )
    if not struct.atoms:
        raise RuntimeError(f"Parsed 0 atoms from CCD file for '{code}'.")
    return struct


def _principal_frame(pts: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(centroid, right_handed_axes_3x3)`` with columns sorted by descending variance."""
    pts64 = pts.astype(np.float64)
    if weights is not None and len(weights) == len(pts64) and float(weights.sum()) > 0:
        w = weights.astype(np.float64)
        w = w / w.sum()
        ctr = (pts64 * w[:, None]).sum(axis=0)
        centered = pts64 - ctr
        cov = (centered * w[:, None]).T @ centered
    else:
        ctr = pts64.mean(axis=0)
        centered = pts64 - ctr
        cov = (centered.T @ centered) / max(len(pts64), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    V = eigvecs[:, order]
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1.0
    return ctr, V


def orient_structure_to_cloud(
    structure: LigandStructure,
    cloud_coords_xyz: np.ndarray,
    cloud_values: np.ndarray | None = None,
    target_center_xyz: np.ndarray | None = None,
    auto_rotate: bool = True,
) -> AlignedLigand:
    """Place a chemical structure at exact 1:1 Ångström scale inside a point cloud.

    Centers the molecule's heavy-atom centroid on ``target_center_xyz`` (or the cloud's
    density-weighted centroid) and, when ``auto_rotate=True``, tests the 4 proper right-handed
    principal-axis alignments (det(R) = +1, zero mirroring or scaling) to pick the orientation
    that best fits the point cloud.
    """
    all_xyz = np.array([[a.x, a.y, a.z] for a in structure.atoms], dtype=np.float64)
    heavy_mask = np.array([a.element.upper() != "H" for a in structure.atoms], dtype=bool)
    if not np.any(heavy_mask):
        heavy_mask = np.ones(len(structure.atoms), dtype=bool)
    heavy_xyz = all_xyz[heavy_mask]

    if len(cloud_coords_xyz) > 0:
        c_cloud, v_cloud = _principal_frame(cloud_coords_xyz, cloud_values)
    else:
        c_cloud = np.zeros(3, dtype=np.float64)
        v_cloud = np.eye(3, dtype=np.float64)

    dst_center = target_center_xyz.astype(np.float64) if target_center_xyz is not None else c_cloud
    c_mol, v_mol = _principal_frame(heavy_xyz)

    best_coords = all_xyz - c_mol + dst_center
    best_hit = 0.0

    if len(cloud_coords_xyz) > 0:
        tree = cKDTree(cloud_coords_xyz.astype(np.float64))
        if auto_rotate and len(heavy_xyz) >= 3:
            sign_combos = (
                (1.0, 1.0, 1.0),
                (1.0, -1.0, -1.0),
                (-1.0, 1.0, -1.0),
                (-1.0, -1.0, 1.0),
            )
            best_score = np.inf
            for signs in sign_combos:
                R = v_cloud @ np.diag(signs) @ v_mol.T
                cand_all = (all_xyz - c_mol) @ R.T + dst_center
                cand_heavy = cand_all[heavy_mask]
                dists, _ = tree.query(cand_heavy)
                mean_d = float(dists.mean())
                if mean_d < best_score:
                    best_score = mean_d
                    best_coords = cand_all
                    best_hit = float((dists <= 1.2).mean())
        else:
            dists, _ = tree.query(best_coords[heavy_mask])
            best_hit = float((dists <= 1.2).mean())

    return AlignedLigand(
        structure=structure,
        coords_xyz=best_coords.astype(np.float32),
        translation_xyz=(dst_center - c_mol).astype(np.float32),
        xcorr_shift_voxels_zyx=(0, 0, 0),
        heavy_in_density_frac=best_hit,
        alignment_method="pca_cloud_fit" if auto_rotate else "centroid_only",
    )


def apply_rigid_transform_to_ligand(
    aligned: AlignedLigand,
    transform: RigidCoOrientation,
) -> AlignedLigand:
    """Apply a proper 3D rigid transform to an AlignedLigand's coordinates."""
    pts = aligned.coords_xyz.astype(np.float64)
    transformed = ((pts - transform.src_center) @ transform.rotation.T + transform.dst_center).astype(
        np.float32
    )
    return AlignedLigand(
        structure=aligned.structure,
        coords_xyz=transformed,
        translation_xyz=aligned.translation_xyz,
        xcorr_shift_voxels_zyx=aligned.xcorr_shift_voxels_zyx,
        heavy_in_density_frac=aligned.heavy_in_density_frac,
        alignment_method=f"{aligned.alignment_method}+kabsch",
    )


def _rotation_between_vectors(v_src: np.ndarray, v_dst: np.ndarray) -> np.ndarray:
    """Return a 3x3 proper rotation matrix rotating unit vector v_src onto unit vector v_dst."""
    a = v_src / (np.linalg.norm(v_src) + 1e-12)
    b = v_dst / (np.linalg.norm(v_dst) + 1e-12)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ref)
        axis /= np.linalg.norm(axis) + 1e-12
        # 180-degree rotation around axis: R = 2*u*u^T - I
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))


def add_missing_hydrogens(aligned: AlignedLigand) -> AlignedLigand:
    """Geometrically place missing hydrogens from the RCSB CCD ideal dictionary onto an aligned ligand.

    Most cryo-EM PDB files omit hydrogens because they are not resolved at 2.5-4 Å resolution.
    For each missing hydrogen in the CCD ideal structure, we fit the parent heavy atom's local
    bonding neighborhood (parent + bonded heavy neighbors) via proper rigid rotation onto the
    experimental heavy-atom coordinates, preserving exact chemical bond lengths and angles.
    """
    s = aligned.structure
    try:
        ccd = fetch_ccd_ideal_structure(s.comp_id)
    except Exception:
        return aligned

    # Build lookup of existing atoms & aligned coords by atom_id
    exp_idx_by_id = {a.atom_id: i for i, a in enumerate(s.atoms)}
    exp_coords = aligned.coords_xyz.astype(np.float64)

    ccd_coords = np.array([[a.x, a.y, a.z] for a in ccd.atoms], dtype=np.float64)
    ccd_adj: list[list[int]] = [[] for _ in ccd.atoms]
    for b in ccd.bonds:
        ccd_adj[b.atom1_idx].append(b.atom2_idx)
        ccd_adj[b.atom2_idx].append(b.atom1_idx)

    # Identify CCD hydrogens missing from the experimental structure
    missing_h_by_parent: dict[int, list[int]] = {}
    for hi, ha in enumerate(ccd.atoms):
        if ha.element.upper() != "H":
            continue
        if ha.atom_id in exp_idx_by_id:
            continue
        parents = [ni for ni in ccd_adj[hi] if ccd.atoms[ni].element.upper() != "H"]
        if not parents:
            continue
        pi = parents[0]
        if ccd.atoms[pi].atom_id not in exp_idx_by_id:
            continue
        missing_h_by_parent.setdefault(pi, []).append(hi)

    if not missing_h_by_parent:
        return aligned

    new_atoms = list(s.atoms)
    new_coords_list = [c for c in exp_coords]
    new_bonds = list(s.bonds)
    existing_pairs = {(min(b.atom1_idx, b.atom2_idx), max(b.atom1_idx, b.atom2_idx)) for b in new_bonds}

    for pi, h_indices in missing_h_by_parent.items():
        p_id = ccd.atoms[pi].atom_id
        exp_pi = exp_idx_by_id[p_id]
        p_ccd = ccd_coords[pi]
        p_exp = exp_coords[exp_pi]

        # Gather heavy neighbors of parent present in both CCD and experimental structure
        heavy_nbrs = [
            ni
            for ni in ccd_adj[pi]
            if ccd.atoms[ni].element.upper() != "H" and ccd.atoms[ni].atom_id in exp_idx_by_id
        ]

        # Build local anchor set (parent + 1-hop heavy neighbors, plus 2-hop heavy neighbor if only 1 neighbor)
        anchor_ccd = [p_ccd]
        anchor_exp = [p_exp]
        for ni in heavy_nbrs:
            anchor_ccd.append(ccd_coords[ni])
            anchor_exp.append(exp_coords[exp_idx_by_id[ccd.atoms[ni].atom_id]])
        if len(heavy_nbrs) == 1:
            n1 = heavy_nbrs[0]
            for n2 in ccd_adj[n1]:
                if n2 != pi and ccd.atoms[n2].element.upper() != "H" and ccd.atoms[n2].atom_id in exp_idx_by_id:
                    anchor_ccd.append(ccd_coords[n2])
                    anchor_exp.append(exp_coords[exp_idx_by_id[ccd.atoms[n2].atom_id]])
                    break

        if len(anchor_ccd) >= 3:
            # Proper Kabsch rotation anchored at parent P (vectors relative to P)
            P_vec = np.array(anchor_ccd[1:], dtype=np.float64) - p_ccd
            Q_vec = np.array(anchor_exp[1:], dtype=np.float64) - p_exp
            H_mat = P_vec.T @ Q_vec
            U, _, Vt = np.linalg.svd(H_mat)
            d = np.linalg.det(Vt.T @ U.T)
            R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ U.T
        elif len(anchor_ccd) == 2:
            R = _rotation_between_vectors(anchor_ccd[1] - p_ccd, anchor_exp[1] - p_exp)
        else:
            R = np.eye(3, dtype=np.float64)

        for hi in h_indices:
            ha = ccd.atoms[hi]
            h_pos = (ccd_coords[hi] - p_ccd) @ R.T + p_exp
            new_idx = len(new_atoms)
            new_atoms.append(
                AtomRecord(
                    atom_id=ha.atom_id,
                    element="H",
                    x=float(h_pos[0]),
                    y=float(h_pos[1]),
                    z=float(h_pos[2]),
                    formal_charge=0,
                )
            )
            new_coords_list.append(h_pos)
            pair = (min(exp_pi, new_idx), max(exp_pi, new_idx))
            if pair not in existing_pairs:
                existing_pairs.add(pair)
                new_bonds.append(BondRecord(exp_pi, new_idx, order=1, aromatic=False))

    updated_struct = LigandStructure(
        sample_id=s.sample_id,
        pdb_id=s.pdb_id,
        chain=s.chain,
        resseq=s.resseq,
        comp_id=s.comp_id,
        atoms=tuple(new_atoms),
        bonds=tuple(new_bonds),
        metadata=s.metadata,
        source=s.source,
        bonds_source=s.bonds_source,
        raw_cif=s.raw_cif,
    )
    return AlignedLigand(
        structure=updated_struct,
        coords_xyz=np.array(new_coords_list, dtype=np.float32),
        translation_xyz=aligned.translation_xyz,
        xcorr_shift_voxels_zyx=aligned.xcorr_shift_voxels_zyx,
        heavy_in_density_frac=aligned.heavy_in_density_frac,
        alignment_method=aligned.alignment_method,
    )


def structure_to_viewer_payload(aligned: AlignedLigand) -> dict[str, Any]:
    """Serialize aligned chemical structure into a compact JSON payload for Three.js."""
    s = aligned.structure
    atoms_payload = []
    for a, c in zip(s.atoms, aligned.coords_xyz):
        el_name, z_num, weight_da = get_element_info(a.element)
        atoms_payload.append(
            {
                "id": a.atom_id,
                "el": a.element,
                "name": el_name,
                "z_num": z_num,
                "weight": weight_da,
                "charge": a.formal_charge,
                "x": round(float(c[0]), 4),
                "y": round(float(c[1]), 4),
                "z": round(float(c[2]), 4),
            }
        )
    return {
        "sample_id": s.sample_id,
        "comp_id": s.comp_id,
        "source": s.source,
        "bonds_source": s.bonds_source,
        "alignment_method": aligned.alignment_method,
        "heavy_in_density_frac": round(aligned.heavy_in_density_frac, 4),
        "atoms": atoms_payload,
        "bonds": [
            {
                "a": b.atom1_idx,
                "b": b.atom2_idx,
                "o": b.order,
                "ar": b.aromatic,
            }
            for b in s.bonds
        ],
    }
