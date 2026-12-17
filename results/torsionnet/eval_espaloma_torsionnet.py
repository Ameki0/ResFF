#!/usr/bin/env python3
"""Evaluate a local Espaloma model on the original TorsionNet scan geometries."""
import argparse
import csv
import functools
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import warnings


PROJECT = Path(__file__).resolve().parents[1]
OFFICIAL_REPO = "https://github.com/choderalab/espaloma.git"
VERSIONS = {
    "0.2.0": "68fa608549cc275f125b2122666dbbebfafa9b03",
    "0.3.0": "c623ca10e25f5122b40f6df77645081b44a93c3d",
}
KEY_FIELDS = ("mol_id", "conf_id", "scan")
GRAPH_FIELDS = ("FirstLineDescription_1", "FirstLineDescription_2", "ScanVar_1")
BOHR_TO_ANGSTROM = 0.529
ANGSTROM_TO_NANOMETER = 0.1
HARTREE_TO_KCAL_PER_MOL = 627.5
HARTREE_TO_KJ_PER_MOL = 2625.499638
MODEL = None


def find_source(version, source_dir):
    if source_dir is not None:
        source = source_dir.resolve()
        if not (source / "espaloma" / "__init__.py").is_file():
            raise ValueError(f"Expected an Espaloma source checkout in {source}")
        return source

    revision = VERSIONS[version]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache = cache / "espaloma-torsionnet"
    source = cache / f"espaloma-{version}-{revision[:12]}"
    if not source.is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"Fetching Espaloma {version} into {cache}", file=sys.stderr)
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            checkout = Path(temp) / "source"
            subprocess.run(
                ["git", "-c", "advice.detachedHead=false", "clone", "--quiet",
                 "--depth", "1", "--branch", version, OFFICIAL_REPO, str(checkout)],
                check=True,
            )
            actual = subprocess.check_output(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
            ).strip()
            if actual != revision:
                raise RuntimeError(f"Espaloma {version}: expected {revision}, got {actual}")
            try:
                checkout.rename(source)
            except OSError:
                if not (source / "espaloma" / "__init__.py").is_file():
                    raise
    return source


def init_environment(source, weights):
    global dgl, esp, np, openmm, unit, Molecule, torch, MODEL
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("DGLBACKEND", "pytorch")
    sys.path.insert(0, str(source))
    # Legacy Espaloma imports unused QCArchive download helpers at package import time.
    sys.modules["espaloma.data.qcarchive_utils"] = types.ModuleType(
        "espaloma.data.qcarchive_utils"
    )
    import dgl
    import espaloma as esp
    import numpy as np
    import openmm
    from openff.toolkit.topology import Molecule
    from openmm import unit
    import torch

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message="Recommend creating graphs")
    warnings.filterwarnings("ignore", message="dgl.to_homo is deprecated")
    esp.graphs.deploy.load_forcefield = functools.lru_cache()(
        esp.graphs.deploy.load_forcefield
    )
    # Espaloma release checkpoints contain a serialized torch.nn.Module.
    options = {}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = False
    MODEL = torch.load(weights, map_location="cpu", **options)
    if not isinstance(MODEL, torch.nn.Module):
        raise ValueError(f"{weights} does not contain a serialized torch.nn.Module")
    MODEL.eval()


def scan_keys(fields):
    keys = []
    for fields_per_point in zip(*fields):
        key = tuple(int(float(value)) for value in fields_per_point)
        if any(float(raw) != part for raw, part in zip(fields_per_point, key)):
            raise ValueError(f"Non-integer scan key: {fields_per_point}")
        keys.append(key)
    return keys


def read_reference(path, energy_column):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = scan_keys([[row[field] for row in rows] for field in KEY_FIELDS])
    energies = np.array([float(row[energy_column]) for row in rows])
    if len(keys) != len(set(keys)) or not np.isfinite(energies).all():
        raise ValueError(f"Duplicate scan keys or nonfinite energies in {path}")
    return dict(zip(keys, energies))


def predict(graph_file, version, forcefield, coordinate_unit):
    folder = graph_file.parent
    stored = dgl.load_graphs(str(graph_file))[0][0]
    molecule = Molecule.from_json(json.loads((folder / "mol.json").read_text()))
    graph = esp.Graph(molecule)
    for level in ("n1", "n2", "n3"):
        old = stored.nodes[level].data["idxs"].tolist()
        new = graph.nodes[level].data["idxs"].tolist()
        if sorted(old) != sorted(new):
            raise ValueError(f"Atom indices differ for {folder} ({level})")
    if not torch.equal(stored.nodes["n1"].data["h0"][:, :100],
                       graph.nodes["n1"].data["h0"][:, :100]):
        raise ValueError(f"Atom types differ for {folder}")

    metadata = stored.nodes["g"].data
    keys = scan_keys([metadata[field].flatten().tolist() for field in GRAPH_FIELDS])
    positions = stored.nodes["n1"].data["xyz"].detach().numpy().transpose(1, 0, 2)
    if (len(keys) != 24 or len(set(keys)) != 24
            or len({key[0] for key in keys}) != 1
            or positions.shape != (24, molecule.n_atoms, 3)
            or not np.isfinite(positions).all()):
        raise ValueError(f"Invalid TorsionNet scan in {folder}")

    if coordinate_unit == "bohr":
        positions = positions * BOHR_TO_ANGSTROM
    positions_nm = positions * ANGSTROM_TO_NANOMETER

    charge = molecule.total_charge.value_in_unit(unit.elementary_charge)
    with torch.no_grad():
        if version == "0.2.0":
            # The legacy charge layer receives the molecular charge as an argument.
            for layer in list(MODEL)[:-1]:
                graph.heterograph = layer(graph.heterograph)
            MODEL[-1](graph.heterograph, total_charge=charge)
            charge_field = "q_hat"
        else:
            graph.nodes["g"].data["sum_q"] = torch.tensor([[charge]], dtype=torch.float32)
            MODEL(graph.heterograph)
            charge_field = "q"
    predicted_charge = graph.nodes["n1"].data[charge_field].sum().item()
    if not np.isclose(predicted_charge, charge, atol=1e-4, rtol=0):
        raise ValueError(f"Predicted charge sum differs from formal charge in {folder}")

    system = esp.graphs.deploy.openmm_system_from_graph(
        graph, forcefield=forcefield, charge_method="nn"
    )
    integrator = openmm.VerletIntegrator(0.001)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(system, integrator, platform)
    energies = []
    for xyz in positions_nm:
        context.setPositions(xyz * unit.nanometer)
        state = context.getState(getEnergy=True)
        energy_kj_per_mol = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        energy_hartree = energy_kj_per_mol / HARTREE_TO_KJ_PER_MOL
        energies.append(energy_hartree * HARTREE_TO_KCAL_PER_MOL)
    del context
    if not np.isfinite(energies).all():
        raise ValueError(f"Nonfinite predicted energy in {folder}")
    return keys, energies


def metrics(pred, ref, zero):
    p = (pred - zero(pred, axis=1, keepdims=True)).ravel()
    y = (ref - zero(ref, axis=1, keepdims=True)).ravel()
    residual = p - y
    sse = np.dot(residual, residual)
    sst = np.dot(y - y.mean(), y - y.mean())
    return {
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(sse / y.size)),
        "pearson_r": float(np.corrcoef(y, p)[0, 1]) if p.std() and y.std() else None,
        "r2": float(1.0 - sse / sst) if sst else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path,
                        help="Path to a local Espaloma .pt model")
    parser.add_argument("--espaloma-version", choices=VERSIONS, default="0.3.0",
                        help="Use 0.2.0 for 0.2.0 weights (default: %(default)s)")
    parser.add_argument("--source-dir", type=Path,
                        help="Use an existing compatible Espaloma checkout")
    parser.add_argument("--forcefield", default="openff_unconstrained-2.0.0",
                        help="OpenFF force field name, without .offxml (default: %(default)s)")
    parser.add_argument("--coordinate-unit", choices=("angstrom", "bohr"), default="angstrom",
                        help="Unit of stored graph coordinates (default: %(default)s)")
    parser.add_argument("--zero", choices=("both", "min", "mean"), default="both",
                        help="Per-molecule zero for each energy profile (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=4, help="CPU workers (default: %(default)s)")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"weight file not found: {args.weights}")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    source = find_source(args.espaloma_version, args.source_dir)
    init_environment(source, args.weights.resolve())
    paths = sorted((PROJECT / "data" / "TorsionNet").glob("*/heterograph.bin"))
    results_dir = PROJECT / "results" / "torsionnet"
    # Both benchmark CSV columns already contain energies in kcal/mol.
    references = {
        "B3LYP": read_reference(results_dir / "espaloma-torsionnet.csv", "b3lyp_relative_energy"),
        "wB97M": read_reference(results_dir / "resff-torsionnet.csv", "wb97m_relative_energy"),
    }
    expected_keys = references["B3LYP"].keys()
    if len(paths) != 500 or len(expected_keys) != 12000 or expected_keys != references["wB97M"].keys():
        raise ValueError("Expected 500 TorsionNet graphs and 12,000 identical reference keys")

    run = functools.partial(
        predict, version=args.espaloma_version, forcefield=args.forcefield,
        coordinate_unit=args.coordinate_unit,
    )
    seen_keys = set()
    seen_molecules = set()
    predictions = []
    profiles = {label: [] for label in references}
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for index, (keys, energies) in enumerate(pool.imap(run, paths), 1):
            molecule_id = keys[0][0]
            if molecule_id in seen_molecules or not set(keys) <= expected_keys:
                raise ValueError(f"Duplicate molecule or unmatched scan keys for mol_id {molecule_id}")
            seen_molecules.add(molecule_id)
            seen_keys.update(keys)
            predictions.append(energies)
            for label, ref in references.items():
                profiles[label].append([ref[key] for key in keys])
            if index % 50 == 0:
                print(f"{index}/{len(paths)} molecules", file=sys.stderr, flush=True)
    if seen_keys != expected_keys:
        raise ValueError(f"Missing {len(expected_keys - seen_keys)} reference scan points")

    pred = np.array(predictions)
    reference_arrays = {label: np.array(ref) for label, ref in profiles.items()}
    zero_functions = {"min": np.min, "mean": np.mean}
    modes = zero_functions if args.zero == "both" else (args.zero,)
    metrics_by_zero = {
        mode: {
            label: metrics(pred, ref, zero_functions[mode])
            for label, ref in reference_arrays.items()
        }
        for mode in modes
    }
    result = {
        "weights": str(args.weights.resolve()),
        "espaloma_version": args.espaloma_version,
        "espaloma_source": str(source),
        "forcefield": args.forcefield,
        "charge_method": "nn",
        "zero": args.zero,
        "coordinate_unit": args.coordinate_unit,
        "energy_unit": "kcal/mol",
        "molecules": len(seen_molecules),
        "scan_points": len(seen_keys),
        "metrics": metrics_by_zero if args.zero == "both" else metrics_by_zero[args.zero],
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
