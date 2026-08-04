from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np


@dataclass
class PoscarData:
    path: Path
    comment: str
    scale: float
    lattice: np.ndarray
    species: list[str]
    counts: list[int]
    coordinate_mode: str
    positions_direct: np.ndarray
    selective_dynamics: bool

    @property
    def natoms(self) -> int:
        return int(sum(self.counts))

    @property
    def species_per_atom(self) -> list[str]:
        labels: list[str] = []
        for symbol, count in zip(self.species, self.counts):
            labels.extend([symbol] * int(count))
        return labels

    def summary(self) -> dict[str, object]:
        return {
            "path": str(self.path.resolve()),
            "comment": self.comment,
            "scale": float(self.scale),
            "lattice": self.lattice.tolist(),
            "species": list(self.species),
            "counts": [int(x) for x in self.counts],
            "natoms": int(self.natoms),
            "coordinate_mode": self.coordinate_mode,
            "selective_dynamics": bool(self.selective_dynamics),
        }


@dataclass(frozen=True)
class PotcarProjectorChannel:
    l: int
    energy_ev: float
    typ_rcut_pairs: tuple[tuple[int, float], ...]

    @property
    def lm_count(self) -> int:
        return 2 * int(self.l) + 1

    def summary(self) -> dict[str, object]:
        primary_typ = self.typ_rcut_pairs[0][0] if self.typ_rcut_pairs else None
        primary_rcut = self.typ_rcut_pairs[0][1] if self.typ_rcut_pairs else None
        return {
            "l": int(self.l),
            "energy_ev": float(self.energy_ev),
            "typ_rcut_pairs": [[int(typ), float(rcut)] for typ, rcut in self.typ_rcut_pairs],
            "primary_typ": None if primary_typ is None else int(primary_typ),
            "primary_rcut": None if primary_rcut is None else float(primary_rcut),
            "lm_count": int(self.lm_count),
        }


@dataclass(frozen=True)
class PotcarNonlocalProjectorGroup:
    l: int
    projector_count: int
    psrmax: float | None

    @property
    def lm_count(self) -> int:
        return (2 * int(self.l) + 1) * int(self.projector_count)

    def summary(self) -> dict[str, object]:
        return {
            "l": int(self.l),
            "projector_count": int(self.projector_count),
            "psrmax": None if self.psrmax is None else float(self.psrmax),
            "lm_count": int(self.lm_count),
        }


@dataclass(frozen=True)
class PotcarDataset:
    index: int
    first_line: str | None
    titel: str | None
    vrhfin: str | None
    lpaw: bool | None
    lultra: bool | None
    zval: float | None
    pomass: float | None
    rcore: float | None
    rmax: float | None
    rdep: float | None
    rdept: float | None
    enmax: float | None
    enmin: float | None
    sha256_line: str | None
    projector_channels: tuple[PotcarProjectorChannel, ...]
    nonlocal_projector_groups: tuple[PotcarNonlocalProjectorGroup, ...]

    @property
    def species(self) -> str:
        if self.vrhfin:
            return self.vrhfin
        if self.titel:
            parts = self.titel.split()
            if len(parts) > 1:
                return _potcar_title_symbol(parts[1])
        if self.first_line:
            parts = self.first_line.split()
            if len(parts) > 1:
                return _potcar_title_symbol(parts[1])
        return f"POTCAR_{self.index + 1}"

    @property
    def channel_count(self) -> int:
        if self.nonlocal_projector_groups:
            return int(sum(group.projector_count for group in self.nonlocal_projector_groups))
        return len(self.projector_channels)

    @property
    def inferred_lmmax(self) -> int:
        if self.nonlocal_projector_groups:
            return int(sum(group.lm_count for group in self.nonlocal_projector_groups))
        return int(sum(channel.lm_count for channel in self.projector_channels))

    @property
    def angular_momentum_counts(self) -> dict[int, int]:
        if self.nonlocal_projector_groups:
            counts: Counter[int] = Counter()
            for group in self.nonlocal_projector_groups:
                counts[int(group.l)] += int(group.projector_count)
        else:
            counts = Counter(int(channel.l) for channel in self.projector_channels)
        return dict(sorted(counts.items()))

    @property
    def inferred_lmmax_source(self) -> str:
        return "nonlocal_projector_blocks" if self.nonlocal_projector_groups else "description_fallback"

    def summary(self) -> dict[str, object]:
        return {
            "index": int(self.index),
            "first_line": self.first_line,
            "titel": self.titel,
            "vrhfin": self.vrhfin,
            "species": self.species,
            "lpaw": self.lpaw,
            "lultra": self.lultra,
            "zval": None if self.zval is None else float(self.zval),
            "pomass": None if self.pomass is None else float(self.pomass),
            "rcore": None if self.rcore is None else float(self.rcore),
            "rmax": None if self.rmax is None else float(self.rmax),
            "rdep": None if self.rdep is None else float(self.rdep),
            "rdept": None if self.rdept is None else float(self.rdept),
            "enmax": None if self.enmax is None else float(self.enmax),
            "enmin": None if self.enmin is None else float(self.enmin),
            "sha256_line": self.sha256_line,
            "description_channel_count": int(len(self.projector_channels)),
            "channel_count": int(self.channel_count),
            "inferred_lmmax": int(self.inferred_lmmax),
            "inferred_lmmax_source": self.inferred_lmmax_source,
            "angular_momentum_counts": {str(k): int(v) for k, v in self.angular_momentum_counts.items()},
            "description_channels": [channel.summary() for channel in self.projector_channels],
            "nonlocal_projector_groups": [group.summary() for group in self.nonlocal_projector_groups],
        }


@dataclass
class PotcarData:
    path: Path
    titel: list[str]
    vrhfin: list[str]
    datasets: list[PotcarDataset]

    @property
    def species(self) -> list[str]:
        if self.datasets:
            return [dataset.species for dataset in self.datasets]
        if self.vrhfin:
            return list(self.vrhfin)
        out: list[str] = []
        for title in self.titel:
            parts = title.split()
            out.append(parts[1] if len(parts) > 1 else title)
        return out

    def summary(self) -> dict[str, object]:
        return {
            "path": str(self.path.resolve()),
            "titel": list(self.titel),
            "vrhfin": list(self.vrhfin),
            "species": self.species,
            "n_potentials": len(self.species),
            "datasets": [dataset.summary() for dataset in self.datasets],
        }


@dataclass
class EigenvalData:
    path: Path
    nelect: int
    nk: int
    nb: int
    kpoints: np.ndarray
    weights: np.ndarray
    energies: np.ndarray
    occupations: np.ndarray

    def summary(self) -> dict[str, object]:
        return {
            "path": str(self.path.resolve()),
            "nelect": int(self.nelect),
            "nk": int(self.nk),
            "nb": int(self.nb),
            "kpoints_shape": [int(x) for x in self.kpoints.shape],
            "energies_shape": [int(x) for x in self.energies.shape],
        }


def _is_int_list(parts: list[str]) -> bool:
    try:
        [int(x) for x in parts]
    except ValueError:
        return False
    return True


def read_poscar(path: str | Path, *, fallback_species: list[str] | None = None) -> PoscarData:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = [line.rstrip() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) < 8:
        raise ValueError(f"POSCAR is too short: {path}")

    comment = lines[0]
    scale = float(lines[1].split()[0])
    raw_lattice = np.asarray([[float(x) for x in lines[2 + i].split()[:3]] for i in range(3)], dtype=float)
    if scale < 0.0:
        target_volume = abs(scale)
        current_volume = abs(float(np.dot(raw_lattice[0], np.cross(raw_lattice[1], raw_lattice[2]))))
        lattice = raw_lattice * (target_volume / current_volume) ** (1.0 / 3.0)
    else:
        lattice = raw_lattice * scale

    cursor = 5
    first = lines[cursor].split()
    if _is_int_list(first):
        if fallback_species is None:
            species = [f"X{i + 1}" for i in range(len(first))]
        else:
            species = list(fallback_species)
        counts = [int(x) for x in first]
        cursor += 1
    else:
        species = first
        cursor += 1
        counts = [int(x) for x in lines[cursor].split()]
        cursor += 1
    if len(species) != len(counts):
        raise ValueError(f"POSCAR species/count mismatch in {path}: {species} vs {counts}")

    selective = False
    mode_line = lines[cursor].strip()
    if mode_line.lower().startswith("s"):
        selective = True
        cursor += 1
        mode_line = lines[cursor].strip()
    coordinate_mode = mode_line
    direct = coordinate_mode.lower().startswith(("d", "f"))
    cart = coordinate_mode.lower().startswith(("c", "k"))
    if not (direct or cart):
        raise ValueError(f"Unknown POSCAR coordinate mode {coordinate_mode!r} in {path}")
    cursor += 1

    natoms = int(sum(counts))
    if len(lines) < cursor + natoms:
        raise ValueError(f"POSCAR {path} has fewer coordinate rows than expected natoms={natoms}.")
    positions = np.asarray([[float(x) for x in lines[cursor + i].split()[:3]] for i in range(natoms)], dtype=float)
    if cart:
        positions_direct = positions @ np.linalg.inv(lattice)
    else:
        positions_direct = positions
    positions_direct = np.mod(positions_direct, 1.0)
    return PoscarData(
        path=path,
        comment=comment,
        scale=scale,
        lattice=lattice,
        species=species,
        counts=counts,
        coordinate_mode=coordinate_mode,
        positions_direct=positions_direct,
        selective_dynamics=selective,
    )


_TITEL_RE = re.compile(r"^\s*TITEL\s*=\s*(.*)$")
_VRHFIN_RE = re.compile(r"^\s*VRHFIN\s*=\s*([^:;\s]+)")
_POTCAR_DATASET_END_RE = re.compile(r"^\s*End of Dataset\s*$", re.IGNORECASE | re.MULTILINE)
_BOOL_FIELD_RE = re.compile(r"^\s*(LPAW|LULTRA)\s*=\s*([TF])\b", re.IGNORECASE)
_FLOAT_FIELD_RE = re.compile(
    r"^\s*(RCORE|RMAX|RDEP|RDEPT)\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)\b",
    re.IGNORECASE,
)
_POMASS_ZVAL_RE = re.compile(
    r"^\s*POMASS\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)\s*;"
    r"\s*ZVAL\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)\b",
    re.IGNORECASE,
)
_ENMAX_ENMIN_RE = re.compile(
    r"^\s*ENMAX\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)\s*;"
    r"\s*ENMIN\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)\b",
    re.IGNORECASE,
)
_SHA256_RE = re.compile(r"^\s*SHA256\s*=\s*(.*)$", re.IGNORECASE)


def _fortran_float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "E"))


def _potcar_title_symbol(text: str) -> str:
    # VASP TITEL may use variants such as Fe_pv. POSCAR normally uses Fe.
    return text.split("_", 1)[0]


def _split_potcar_datasets(text: str) -> list[str]:
    chunks = [chunk for chunk in _POTCAR_DATASET_END_RE.split(text) if chunk.strip()]
    if chunks:
        return chunks
    return [text] if text.strip() else []


def _parse_description_channels(lines: list[str]) -> tuple[PotcarProjectorChannel, ...]:
    channels: list[PotcarProjectorChannel] = []
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == "description")
    except StopIteration:
        return tuple()

    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped:
            if channels:
                break
            continue
        parts = stripped.split()
        if len(parts) < 4:
            if channels:
                break
            continue
        try:
            l_value = int(parts[0])
            energy = _fortran_float(parts[1])
        except ValueError:
            if channels:
                break
            continue

        typ_rcut_pairs: list[tuple[int, float]] = []
        rest = parts[2:]
        for idx in range(0, len(rest) - 1, 2):
            try:
                typ = int(rest[idx])
                rcut = _fortran_float(rest[idx + 1])
            except ValueError:
                break
            typ_rcut_pairs.append((typ, rcut))
        if not typ_rcut_pairs:
            if channels:
                break
            continue
        channels.append(
            PotcarProjectorChannel(
                l=int(l_value),
                energy_ev=float(energy),
                typ_rcut_pairs=tuple(typ_rcut_pairs),
            )
        )
    return tuple(channels)


def _parse_nonlocal_projector_groups(lines: list[str]) -> tuple[PotcarNonlocalProjectorGroup, ...]:
    groups: list[PotcarNonlocalProjectorGroup] = []
    for idx, line in enumerate(lines):
        if line.strip().lower() != "non local part":
            continue
        cursor = idx + 1
        while cursor < len(lines) and not lines[cursor].strip():
            cursor += 1
        if cursor >= len(lines):
            continue
        parts = lines[cursor].split()
        if len(parts) < 2:
            continue
        try:
            l_value = int(parts[0])
            projector_count = int(parts[1])
            psrmax = _fortran_float(parts[2]) if len(parts) >= 3 else None
        except ValueError:
            continue
        if projector_count <= 0:
            continue
        groups.append(
            PotcarNonlocalProjectorGroup(
                l=int(l_value),
                projector_count=int(projector_count),
                psrmax=None if psrmax is None else float(psrmax),
            )
        )
    return tuple(groups)


def _parse_potcar_dataset(index: int, text: str) -> PotcarDataset:
    lines = text.splitlines()
    nonempty = [line.strip() for line in lines if line.strip()]
    first_line = nonempty[0] if nonempty else None
    titel = None
    vrhfin = None
    lpaw = None
    lultra = None
    zval = None
    pomass = None
    rcore = None
    rmax = None
    rdep = None
    rdept = None
    enmax = None
    enmin = None
    sha256_line = None

    for line in lines:
        m = _TITEL_RE.match(line)
        if m:
            titel = m.group(1).strip()
            continue
        m = _VRHFIN_RE.match(line)
        if m:
            vrhfin = m.group(1).strip()
            continue
        m = _BOOL_FIELD_RE.match(line)
        if m:
            value = m.group(2).upper() == "T"
            field = m.group(1).upper()
            if field == "LPAW":
                lpaw = bool(value)
            elif field == "LULTRA":
                lultra = bool(value)
            continue
        m = _POMASS_ZVAL_RE.match(line)
        if m:
            pomass = _fortran_float(m.group(1))
            zval = _fortran_float(m.group(2))
            continue
        m = _ENMAX_ENMIN_RE.match(line)
        if m:
            enmax = _fortran_float(m.group(1))
            enmin = _fortran_float(m.group(2))
            continue
        m = _FLOAT_FIELD_RE.match(line)
        if m:
            field = m.group(1).upper()
            value = _fortran_float(m.group(2))
            if field == "RCORE":
                rcore = value
            elif field == "RMAX":
                rmax = value
            elif field == "RDEP":
                rdep = value
            elif field == "RDEPT":
                rdept = value
            continue
        m = _SHA256_RE.match(line)
        if m:
            sha256_line = m.group(1).strip()

    return PotcarDataset(
        index=int(index),
        first_line=first_line,
        titel=titel,
        vrhfin=vrhfin,
        lpaw=lpaw,
        lultra=lultra,
        zval=zval,
        pomass=pomass,
        rcore=rcore,
        rmax=rmax,
        rdep=rdep,
        rdept=rdept,
        enmax=enmax,
        enmin=enmin,
        sha256_line=sha256_line,
        projector_channels=_parse_description_channels(lines),
        nonlocal_projector_groups=_parse_nonlocal_projector_groups(lines),
    )


def read_potcar(path: str | Path) -> PotcarData:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    text = path.read_text(errors="replace")
    datasets = [_parse_potcar_dataset(index, chunk) for index, chunk in enumerate(_split_potcar_datasets(text))]
    titel = [dataset.titel for dataset in datasets if dataset.titel is not None]
    vrhfin = [dataset.vrhfin for dataset in datasets if dataset.vrhfin is not None]
    if not datasets:
        titel = []
        vrhfin = []
    return PotcarData(path=path, titel=titel, vrhfin=vrhfin, datasets=datasets)


def read_eigenval(path: str | Path) -> EigenvalData:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = path.read_text().splitlines()
    if len(lines) < 7:
        raise ValueError(f"EIGENVAL is too short: {path}")
    header = lines[5].split()
    if len(header) < 3:
        raise ValueError(f"Could not read nelect/nk/nb from EIGENVAL: {path}")
    nelect, nk, nb = [int(float(x)) for x in header[:3]]
    kpoints = np.zeros((nk, 3), dtype=float)
    weights = np.zeros(nk, dtype=float)
    energies = np.zeros((nk, nb), dtype=float)
    occupations = np.zeros((nk, nb), dtype=float)
    cursor = 6
    for ik in range(nk):
        while cursor < len(lines) and not lines[cursor].strip():
            cursor += 1
        if cursor >= len(lines):
            raise ValueError(f"Unexpected end of EIGENVAL before k-point {ik}: {path}")
        parts = lines[cursor].split()
        if len(parts) < 4:
            raise ValueError(f"Bad k-point line in EIGENVAL {path}: {lines[cursor]!r}")
        kpoints[ik] = [float(x) for x in parts[:3]]
        weights[ik] = float(parts[3])
        cursor += 1
        for ib in range(nb):
            if cursor >= len(lines):
                raise ValueError(f"Unexpected end of EIGENVAL at k={ik}, band={ib}: {path}")
            parts = lines[cursor].split()
            if len(parts) < 3:
                raise ValueError(f"Bad band line in EIGENVAL {path}: {lines[cursor]!r}")
            energies[ik, ib] = float(parts[1])
            occupations[ik, ib] = float(parts[2])
            cursor += 1
    return EigenvalData(
        path=path,
        nelect=nelect,
        nk=nk,
        nb=nb,
        kpoints=kpoints,
        weights=weights,
        energies=energies,
        occupations=occupations,
    )


def validate_poscar_potcar(poscar: PoscarData, potcar: PotcarData) -> dict[str, object]:
    pot_species = potcar.species
    species_match = list(poscar.species) == list(pot_species)
    dataset_count_match = len(poscar.species) == len(potcar.datasets)
    all_paw = bool(potcar.datasets) and all(dataset.lpaw is True for dataset in potcar.datasets)
    no_ultrasoft = bool(potcar.datasets) and all(dataset.lultra is False for dataset in potcar.datasets)
    all_projector_channels_present = bool(potcar.datasets) and all(
        dataset.channel_count > 0 and dataset.inferred_lmmax > 0 for dataset in potcar.datasets
    )
    dataset_by_species = {dataset.species: dataset for dataset in potcar.datasets}
    atom_channel_summary = []
    for symbol, count in zip(poscar.species, poscar.counts):
        dataset = dataset_by_species.get(symbol)
        atom_channel_summary.append(
            {
                "species": symbol,
                "atom_count": int(count),
                "potcar_dataset_found": dataset is not None,
                "channel_count_per_atom": None if dataset is None else int(dataset.channel_count),
                "inferred_lmmax_per_atom": None if dataset is None else int(dataset.inferred_lmmax),
                "total_lm_slots": None if dataset is None else int(count) * int(dataset.inferred_lmmax),
            }
        )
    hard_gate = bool(species_match and dataset_count_match and all_paw and no_ultrasoft and all_projector_channels_present)
    return {
        "poscar": poscar.summary(),
        "potcar": potcar.summary(),
        "species_match": bool(species_match),
        "dataset_count_match": bool(dataset_count_match),
        "all_datasets_paw": bool(all_paw),
        "no_ultrasoft_datasets": bool(no_ultrasoft),
        "all_projector_channels_present": bool(all_projector_channels_present),
        "atom_channel_summary": atom_channel_summary,
        "paw_channel_hard_gate_passed": bool(hard_gate),
        "hard_gate_reason": "passed"
        if hard_gate
        else "Require POSCAR/POTCAR species match, one PAW non-ultrasoft dataset per POSCAR species, and nonempty projector channels.",
        "species_mismatch": None
        if species_match
        else {
            "poscar_species": list(poscar.species),
            "potcar_species": list(pot_species),
        },
    }


def _minimum_image_cart_delta(direct_a: np.ndarray, direct_b: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    delta_direct = np.asarray(direct_b, dtype=float) - np.asarray(direct_a, dtype=float)
    delta_direct = delta_direct - np.rint(delta_direct)
    return delta_direct @ np.asarray(lattice, dtype=float)


def compare_poscar_site_sets(
    *,
    reference: PoscarData,
    candidate: PoscarData,
    match_tolerance_ang: float = 0.35,
    large_displacement_threshold_ang: float | None = None,
    vacancy_local_radius_ang: float | None = None,
    far_field_radius_ang: float | None = None,
) -> dict[str, object]:
    """Classify matched and unmatched atomic sites by species under PBC.

    The intended PAW cross-overlap use case is clean(reference) vs defect(candidate).
    A vacancy should therefore appear as an unmatched reference site, never as a
    silently dropped PAW center.
    """

    cell_delta = np.asarray(candidate.lattice, dtype=float) - np.asarray(reference.lattice, dtype=float)
    cell_match = bool(np.allclose(reference.lattice, candidate.lattice, atol=1e-8, rtol=0.0))
    ref_species = reference.species_per_atom
    cand_species = candidate.species_per_atom
    matches: list[dict[str, object]] = []
    unmatched_reference: list[int] = []
    unmatched_candidate: list[int] = []
    over_tolerance: list[dict[str, object]] = []

    species_union = sorted(set(ref_species) | set(cand_species))
    for species in species_union:
        ref_idx = [idx for idx, symbol in enumerate(ref_species) if symbol == species]
        cand_idx = [idx for idx, symbol in enumerate(cand_species) if symbol == species]
        pairs: list[tuple[float, int, int, np.ndarray]] = []
        distances_by_ref: dict[int, list[tuple[float, int, np.ndarray]]] = {}
        for iref in ref_idx:
            rows: list[tuple[float, int, np.ndarray]] = []
            for icand in cand_idx:
                delta = _minimum_image_cart_delta(
                    reference.positions_direct[iref],
                    candidate.positions_direct[icand],
                    reference.lattice,
                )
                distance = float(np.linalg.norm(delta))
                rows.append((distance, int(icand), delta))
                pairs.append((distance, int(iref), int(icand), delta))
            rows.sort(key=lambda item: item[0])
            distances_by_ref[int(iref)] = rows
        pairs.sort(key=lambda item: item[0])
        used_ref: set[int] = set()
        used_cand: set[int] = set()
        for distance, iref, icand, delta in pairs:
            if iref in used_ref or icand in used_cand:
                continue
            used_ref.add(iref)
            used_cand.add(icand)
            same_species_rows = distances_by_ref.get(int(iref), [])
            nearest = same_species_rows[0] if len(same_species_rows) >= 1 else None
            second = same_species_rows[1] if len(same_species_rows) >= 2 else None
            matched_rank = next(
                (rank for rank, (_, candidate_atom_index, _) in enumerate(same_species_rows, start=1) if candidate_atom_index == icand),
                None,
            )
            record = {
                "species": species,
                "reference_atom_index": int(iref),
                "candidate_atom_index": int(icand),
                "minimum_image_distance_ang": float(distance),
                "minimum_image_delta_ang": [float(x) for x in delta],
                "nearest_same_species_candidate_atom_index": None if nearest is None else int(nearest[1]),
                "nearest_same_species_distance_ang": None if nearest is None else float(nearest[0]),
                "second_nearest_same_species_candidate_atom_index": None if second is None else int(second[1]),
                "second_nearest_same_species_distance_ang": None if second is None else float(second[0]),
                "nearest_second_margin_ang": None
                if nearest is None or second is None
                else float(second[0] - nearest[0]),
                "matched_candidate_nearest_rank": None if matched_rank is None else int(matched_rank),
            }
            matches.append(record)
            if distance > float(match_tolerance_ang):
                over_tolerance.append(record)
        unmatched_reference.extend(idx for idx in ref_idx if idx not in used_ref)
        unmatched_candidate.extend(idx for idx in cand_idx if idx not in used_cand)

    unmatched_reference_records = [
        {
            "classification": "unmatched-reference",
            "atom_index": int(idx),
            "species": ref_species[idx],
            "direct_position": [float(x) for x in reference.positions_direct[idx]],
        }
        for idx in sorted(unmatched_reference)
    ]
    unmatched_candidate_records = [
        {
            "classification": "unmatched-candidate",
            "atom_index": int(idx),
            "species": cand_species[idx],
            "direct_position": [float(x) for x in candidate.positions_direct[idx]],
        }
        for idx in sorted(unmatched_candidate)
    ]
    ref_counter = Counter(record["species"] for record in unmatched_reference_records)
    cand_counter = Counter(record["species"] for record in unmatched_candidate_records)

    unmatched_reference_sorted = sorted(unmatched_reference)
    for record in matches:
        if not unmatched_reference_sorted:
            record["nearest_unmatched_reference_atom_index"] = None
            record["distance_to_nearest_unmatched_reference_ang"] = None
            continue
        iref = int(record["reference_atom_index"])
        vacancy_distances = [
            (
                float(
                    np.linalg.norm(
                        _minimum_image_cart_delta(
                            reference.positions_direct[iref],
                            reference.positions_direct[ivac],
                            reference.lattice,
                        )
                    )
                ),
                int(ivac),
            )
            for ivac in unmatched_reference_sorted
        ]
        vacancy_distances.sort(key=lambda item: item[0])
        record["nearest_unmatched_reference_atom_index"] = int(vacancy_distances[0][1])
        record["distance_to_nearest_unmatched_reference_ang"] = float(vacancy_distances[0][0])

    matched_distances = [float(item["minimum_image_distance_ang"]) for item in matches]
    second_nearest_values = [
        float(item["second_nearest_same_species_distance_ang"])
        for item in matches
        if item.get("second_nearest_same_species_distance_ang") is not None
    ]
    margin_values = [
        float(item["nearest_second_margin_ang"]) for item in matches if item.get("nearest_second_margin_ang") is not None
    ]
    matched_rank_not_one = [
        item for item in matches if item.get("matched_candidate_nearest_rank") is None or int(item["matched_candidate_nearest_rank"]) != 1
    ]
    second_nearest_within_tolerance = [
        item
        for item in matches
        if item.get("second_nearest_same_species_distance_ang") is not None
        and float(item["second_nearest_same_species_distance_ang"]) <= float(match_tolerance_ang)
    ]
    large_threshold = float(match_tolerance_ang) if large_displacement_threshold_ang is None else float(large_displacement_threshold_ang)
    large_displacement_matches = [
        item for item in matches if float(item["minimum_image_distance_ang"]) > float(large_threshold)
    ]
    large_displacement_outside_local_radius: list[dict[str, object]] = []
    if vacancy_local_radius_ang is not None:
        local_radius = float(vacancy_local_radius_ang)
        large_displacement_outside_local_radius = [
            item
            for item in large_displacement_matches
            if item.get("distance_to_nearest_unmatched_reference_ang") is None
            or float(item["distance_to_nearest_unmatched_reference_ang"]) > local_radius
        ]
    far_field_matches: list[dict[str, object]] = []
    if far_field_radius_ang is not None:
        far_radius = float(far_field_radius_ang)
        far_field_matches = [
            item
            for item in matches
            if item.get("distance_to_nearest_unmatched_reference_ang") is not None
            and float(item["distance_to_nearest_unmatched_reference_ang"]) >= far_radius
        ]
    far_field_displacements = [float(item["minimum_image_distance_ang"]) for item in far_field_matches]

    return {
        "reference_path": str(reference.path.resolve()),
        "candidate_path": str(candidate.path.resolve()),
        "reference_label": "reference",
        "candidate_label": "candidate",
        "method": "species_resolved_minimum_image_greedy_matching_with_same_species_uniqueness_diagnostics",
        "cell_match_atol_1e-8": bool(cell_match),
        "cell_delta_max_abs_ang": float(np.max(np.abs(cell_delta))) if cell_delta.size else 0.0,
        "match_tolerance_ang": float(match_tolerance_ang),
        "matched_count": int(len(matches)),
        "unmatched_reference_count": int(len(unmatched_reference_records)),
        "unmatched_candidate_count": int(len(unmatched_candidate_records)),
        "unmatched_reference_by_species": {str(k): int(v) for k, v in sorted(ref_counter.items())},
        "unmatched_candidate_by_species": {str(k): int(v) for k, v in sorted(cand_counter.items())},
        "max_matched_distance_ang": float(max(matched_distances, default=0.0)),
        "mean_matched_distance_ang": float(np.mean(matched_distances)) if matched_distances else 0.0,
        "matches_over_tolerance_count": int(len(over_tolerance)),
        "matches_over_tolerance": over_tolerance,
        "same_species_matched_candidate_not_nearest_count": int(len(matched_rank_not_one)),
        "same_species_matched_candidate_not_nearest": [_site_match_brief(item) for item in matched_rank_not_one],
        "same_species_second_nearest_min_ang": float(min(second_nearest_values)) if second_nearest_values else None,
        "same_species_second_nearest_p05_ang": float(np.percentile(second_nearest_values, 5))
        if second_nearest_values
        else None,
        "same_species_margin_min_ang": float(min(margin_values)) if margin_values else None,
        "same_species_margin_p05_ang": float(np.percentile(margin_values, 5)) if margin_values else None,
        "same_species_second_nearest_within_tolerance_count": int(len(second_nearest_within_tolerance)),
        "same_species_second_nearest_within_tolerance": [
            _site_match_brief(item) for item in second_nearest_within_tolerance
        ],
        "large_displacement_threshold_ang": float(large_threshold),
        "large_displacement_count": int(len(large_displacement_matches)),
        "large_displacement_matches": [_site_match_brief(item) for item in large_displacement_matches],
        "vacancy_local_radius_ang": None if vacancy_local_radius_ang is None else float(vacancy_local_radius_ang),
        "large_displacement_outside_local_radius_count": int(len(large_displacement_outside_local_radius)),
        "large_displacement_outside_local_radius": [
            _site_match_brief(item) for item in large_displacement_outside_local_radius
        ],
        "far_field_radius_ang": None if far_field_radius_ang is None else float(far_field_radius_ang),
        "far_field_match_count": int(len(far_field_matches)),
        "far_field_displacement_max_ang": float(max(far_field_displacements)) if far_field_displacements else None,
        "far_field_displacement_mean_ang": float(np.mean(far_field_displacements)) if far_field_displacements else None,
        "unmatched_reference": unmatched_reference_records,
        "unmatched_candidate": unmatched_candidate_records,
        "matches": matches,
    }


def _site_match_brief(record: dict[str, object]) -> dict[str, object]:
    keys = (
        "species",
        "reference_atom_index",
        "candidate_atom_index",
        "minimum_image_distance_ang",
        "nearest_unmatched_reference_atom_index",
        "distance_to_nearest_unmatched_reference_ang",
        "nearest_same_species_candidate_atom_index",
        "nearest_same_species_distance_ang",
        "second_nearest_same_species_candidate_atom_index",
        "second_nearest_same_species_distance_ang",
        "nearest_second_margin_ang",
        "matched_candidate_nearest_rank",
    )
    return {key: record.get(key) for key in keys if key in record}


def validate_poscar_site_match(
    site_match: dict[str, Any],
    *,
    vacancy_species: str | None = None,
    expected_vacancies: int | None = None,
    allow_local_relaxation_site_match: bool = False,
    large_displacement_threshold_ang: float = 0.35,
    large_displacement_local_radius_ang: float = 5.0,
    far_field_radius_ang: float = 12.0,
    far_field_max_displacement_ang: float = 0.08,
    min_second_nearest_distance_ang: float = 1.5,
    min_second_nearest_margin_ang: float = 1.0,
) -> dict[str, object]:
    """Evaluate clean/reference vs defect/candidate site matching hard gates.

    In strict mode every matched site must be within ``match_tolerance_ang``.
    In local-relaxation mode the tolerance may be larger, but the vacancy
    classification must be exact, each matched atom must have an unambiguous
    same-species partner, large displacements must be local to the vacancy, and
    the far field must remain stable.
    """

    matches = list(site_match.get("matches", []))
    unmatched_reference_count = int(site_match.get("unmatched_reference_count", -1))
    unmatched_candidate_count = int(site_match.get("unmatched_candidate_count", -1))
    unmatched_reference_by_species = dict(site_match.get("unmatched_reference_by_species", {}))
    checks: dict[str, bool] = {
        "site_cell_match": bool(site_match.get("cell_match_atol_1e-8", False)),
        "site_no_unmatched_defect_atoms": unmatched_candidate_count == 0,
    }

    expected = None if expected_vacancies is None else int(expected_vacancies)
    if expected is not None:
        checks["expected_vacancy_total_count_match"] = unmatched_reference_count == expected
    if vacancy_species is not None:
        found = int(unmatched_reference_by_species.get(vacancy_species, 0))
        if expected is None:
            checks["expected_vacancy_species_present"] = found > 0
        else:
            checks["expected_vacancy_count_match"] = found == expected
            checks["expected_vacancy_species_exclusive"] = unmatched_reference_by_species == {vacancy_species: expected}

    if not allow_local_relaxation_site_match:
        checks["site_no_over_tolerance_matches"] = int(site_match.get("matches_over_tolerance_count", -1)) == 0
    else:
        checks["site_all_matches_within_relaxed_tolerance"] = (
            int(site_match.get("matches_over_tolerance_count", -1)) == 0
        )
        rank_not_one = [
            item
            for item in matches
            if item.get("matched_candidate_nearest_rank") is None or int(item["matched_candidate_nearest_rank"]) != 1
        ]
        second_values = [
            float(item["second_nearest_same_species_distance_ang"])
            for item in matches
            if item.get("second_nearest_same_species_distance_ang") is not None
        ]
        margin_values = [
            float(item["nearest_second_margin_ang"])
            for item in matches
            if item.get("nearest_second_margin_ang") is not None
        ]
        large_matches = [
            item
            for item in matches
            if float(item.get("minimum_image_distance_ang", 0.0)) > float(large_displacement_threshold_ang)
        ]
        large_outside = [
            item
            for item in large_matches
            if item.get("distance_to_nearest_unmatched_reference_ang") is None
            or float(item["distance_to_nearest_unmatched_reference_ang"]) > float(large_displacement_local_radius_ang)
        ]
        far_matches = [
            item
            for item in matches
            if item.get("distance_to_nearest_unmatched_reference_ang") is not None
            and float(item["distance_to_nearest_unmatched_reference_ang"]) >= float(far_field_radius_ang)
        ]
        far_displacements = [float(item.get("minimum_image_distance_ang", 0.0)) for item in far_matches]
        far_max = max(far_displacements, default=0.0)

        checks["site_matched_candidate_is_nearest_same_species"] = len(rank_not_one) == 0
        checks["site_unique_same_species_second_nearest"] = bool(matches) and len(second_values) == len(matches) and (
            min(second_values) >= float(min_second_nearest_distance_ang)
        )
        checks["site_unique_same_species_margin"] = bool(matches) and len(margin_values) == len(matches) and (
            min(margin_values) >= float(min_second_nearest_margin_ang)
        )
        checks["site_large_displacements_local_to_vacancy"] = len(large_outside) == 0
        checks["site_far_field_stable"] = far_max <= float(far_field_max_displacement_ang)

    diagnostics = _site_validation_diagnostics(
        site_match,
        large_displacement_threshold_ang=float(large_displacement_threshold_ang),
        large_displacement_local_radius_ang=float(large_displacement_local_radius_ang),
        far_field_radius_ang=float(far_field_radius_ang),
    )
    failed_checks = [name for name, passed in checks.items() if not bool(passed)]
    return {
        "policy": {
            "allow_local_relaxation_site_match": bool(allow_local_relaxation_site_match),
            "site_match_tolerance_ang": float(site_match.get("match_tolerance_ang", 0.0)),
            "large_displacement_threshold_ang": float(large_displacement_threshold_ang),
            "large_displacement_local_radius_ang": float(large_displacement_local_radius_ang),
            "far_field_radius_ang": float(far_field_radius_ang),
            "far_field_max_displacement_ang": float(far_field_max_displacement_ang),
            "min_second_nearest_distance_ang": float(min_second_nearest_distance_ang),
            "min_second_nearest_margin_ang": float(min_second_nearest_margin_ang),
            "vacancy_species": vacancy_species,
            "expected_vacancies": expected,
        },
        "checks": checks,
        "diagnostics": diagnostics,
        "failed_checks": failed_checks,
        "hard_gate_passed": len(failed_checks) == 0,
    }


def _site_validation_diagnostics(
    site_match: dict[str, Any],
    *,
    large_displacement_threshold_ang: float,
    large_displacement_local_radius_ang: float,
    far_field_radius_ang: float,
) -> dict[str, object]:
    matches = list(site_match.get("matches", []))
    large_matches = [
        item
        for item in matches
        if float(item.get("minimum_image_distance_ang", 0.0)) > float(large_displacement_threshold_ang)
    ]
    large_outside = [
        item
        for item in large_matches
        if item.get("distance_to_nearest_unmatched_reference_ang") is None
        or float(item["distance_to_nearest_unmatched_reference_ang"]) > float(large_displacement_local_radius_ang)
    ]
    far_matches = [
        item
        for item in matches
        if item.get("distance_to_nearest_unmatched_reference_ang") is not None
        and float(item["distance_to_nearest_unmatched_reference_ang"]) >= float(far_field_radius_ang)
    ]
    far_displacements = [float(item.get("minimum_image_distance_ang", 0.0)) for item in far_matches]
    return {
        "matched_count": int(site_match.get("matched_count", len(matches))),
        "unmatched_reference_count": int(site_match.get("unmatched_reference_count", -1)),
        "unmatched_candidate_count": int(site_match.get("unmatched_candidate_count", -1)),
        "unmatched_reference_by_species": dict(site_match.get("unmatched_reference_by_species", {})),
        "unmatched_candidate_by_species": dict(site_match.get("unmatched_candidate_by_species", {})),
        "matches_over_tolerance_count": int(site_match.get("matches_over_tolerance_count", -1)),
        "max_matched_distance_ang": site_match.get("max_matched_distance_ang"),
        "same_species_matched_candidate_not_nearest_count": site_match.get(
            "same_species_matched_candidate_not_nearest_count"
        ),
        "same_species_second_nearest_min_ang": site_match.get("same_species_second_nearest_min_ang"),
        "same_species_margin_min_ang": site_match.get("same_species_margin_min_ang"),
        "large_displacement_count": int(len(large_matches)),
        "large_displacement_outside_local_radius_count": int(len(large_outside)),
        "large_displacement_outside_local_radius": [_site_match_brief(item) for item in large_outside],
        "far_field_match_count": int(len(far_matches)),
        "far_field_displacement_max_ang": float(max(far_displacements)) if far_displacements else None,
        "far_field_displacement_mean_ang": float(np.mean(far_displacements)) if far_displacements else None,
    }
