"""h5dump.py
==============

Lightweight inspection utility that prints metadata about HDF5 files so you can
map their structure to :mod:`h5extract`'s configuration parameters.

The script does **not** attempt to replicate the full `h5dump` CLI from the HDF5
project.  Instead it offers a concise, Pythonic overview – names, shapes, data
types, chunking/compression properties and sample attribute values – which are
usually the pieces of information you need before launching a conversion job.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

import h5py  # type: ignore

try:  # Optional dependency – only used when available.
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    np = None  # type: ignore


def format_shape(shape: Iterable[int]) -> str:
    return "×".join(str(dim) for dim in shape)


def describe_dataset(name: str, dataset: h5py.Dataset) -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": name,
        "shape": dataset.shape,
        "dtype": str(dataset.dtype),
        "chunks": dataset.chunks,
        "compression": dataset.compression,
        "compression_opts": dataset.compression_opts,
        "shuffle": dataset.shuffle,
        "fletcher32": dataset.fletcher32,
        "attrs": {key: _serialise_attr(dataset.attrs[key]) for key in dataset.attrs},
    }
    return info


def _serialise_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return list(value)
    if isinstance(value, (list, tuple)):
        return [_serialise_attr(item) for item in value]
    if np is not None and isinstance(value, np.ndarray):  # type: ignore[attr-defined]
        if value.ndim == 0:
            return value.item()
        return value.tolist()
    return value


def walk_hdf5(path: Path, target: Optional[str] = None) -> list[dict[str, Any]]:
    """Return descriptions of datasets.

    ``target`` can point to a specific dataset or group.  When omitted, the
    function scans the whole file.
    """

    results: list[dict[str, Any]] = []
    with h5py.File(path, "r") as handle:
        if target:
            node = handle[target]
            if isinstance(node, h5py.Dataset):
                results.append(describe_dataset(target, node))
            else:
                node.visititems(lambda name, obj: _collect_dataset(results, name, obj))
        else:
            handle.visititems(lambda name, obj: _collect_dataset(results, name, obj))
    return results


def _collect_dataset(results: list[dict[str, Any]], name: str, obj: Any) -> None:
    if isinstance(obj, h5py.Dataset):
        results.append(describe_dataset(name, obj))


def pretty_print(results: list[dict[str, Any]]) -> None:
    if not results:
        print("No datasets found.")
        return

    for item in results:
        shape_str = format_shape(item["shape"])
        print(f"Dataset: {item['name']}")
        print(f"  Shape: {shape_str}")
        print(f"  DType: {item['dtype']}")
        print(f"  Chunks: {item['chunks']}")
        print(f"  Compression: {item['compression']} {item['compression_opts']}")
        print(f"  Shuffle: {item['shuffle']}")
        print(f"  Fletcher32: {item['fletcher32']}")
        if item["attrs"]:
            print("  Attributes:")
            for key, value in item["attrs"].items():
                print(f"    - {key}: {value}")
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to the HDF5 file")
    parser.add_argument(
        "--target",
        help=(
            "Optional dataset/group path (e.g. 'entry/data'). When specified, only "
            "that subtree is inspected."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the textual summary",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    results = walk_hdf5(args.path, args.target)

    if args.json:
        json.dump(results, fp=sys.stdout, indent=2, default=str)
        print()
    else:
        pretty_print(results)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
