"""h5extract.py
=================

Utility for converting 3-D (or larger) HDF5 datasets into BigTIFF stacks on CPU.

The module exposes a high-level command-line interface as well as reusable helper
functions so you can integrate it in custom pipelines.  It intentionally leaves a
handful of configuration options as TODO placeholders – fill those in according to
your environment (file paths, dataset names, Redis connection string, etc.).

The workflow is organised around three complementary execution strategies:

* **Single process** – baseline implementation that reads one chunk at a time and
  appends it to the output TIFF.  Useful for debugging the pipeline and validating
  that metadata choices are correct before scaling out.
* **Local multiprocessing** – uses :class:`concurrent.futures.ProcessPoolExecutor`
  to fan out HDF5 reads/decoding across CPU cores while the main process performs
  serial writes to the TIFF file.  This strikes a balance between parallel I/O and
  deterministic ordering of slices in the output.
* **Distributed workers via RQ** – optional integration with the `rq` (Redis Queue)
  job framework.  You can enqueue chunks from the command line and have a farm of
  workers execute them.  Each job produces a temporary TIFF that is later merged
  by the coordinator.

The code avoids hard-coding system-specific values while still providing sensible
defaults.  Pay special attention to the ``TODO`` markers – those are parameters you
must review before running the tool in production.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import h5py  # type: ignore
import numpy as np
import tifffile

# Optional imports – these are required only when the RQ strategy is used.
try:  # pragma: no cover - optional dependency
    import redis  # type: ignore
    import rq  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    redis = None  # type: ignore
    rq = None  # type: ignore


LOGGER = logging.getLogger("h5extract")


@dataclasses.dataclass
class ExtractConfig:
    """Configuration container for the conversion process.

    Update the values tagged with ``TODO`` so they match your datasets and
    infrastructure.  The defaults provide a safe starting point for most lab
    workstations but you should benchmark and tune the chunk size plus worker
    count for your environment.  When running the multiprocessing pipeline on
    very large datasets you may also want to cap ``mp_max_inflight`` so that the
    coordinator does not submit thousands of chunk jobs ahead of time.
    """

    # === Paths and dataset metadata ===
    h5_path: Path = Path("TODO: /absolute/path/to/input.h5")
    dataset_path: str = "TODO:dataset/path"  # e.g. "entry/data"
    output_path: Path = Path("TODO: /absolute/path/to/output.tiff")

    # === Chunking and slicing ===
    slice_axis: int = 0  # set to the axis that enumerates individual frames
    chunk_size: int = 32  # number of frames per chunk handed to workers
    start_index: Optional[int] = None  # inclusive; None -> start of dataset
    end_index: Optional[int] = None  # exclusive; None -> end of dataset

    # === TIFF metadata ===
    compression: Optional[str] = None  # e.g. "zlib" or None for uncompressed
    tile_shape: Optional[Tuple[int, int]] = None  # e.g. (256, 256)
    photometric: str = "minisblack"
    bigtiff: bool = True  # keep this True when exceeding 4 GiB output size

    # === Parallel execution ===
    max_workers: Optional[int] = None  # None -> os.cpu_count()
    mp_max_inflight: Optional[int] = None  # cap number of outstanding worker jobs

    # === Redis Queue (RQ) integration ===
    redis_url: str = "redis://localhost:6379/0"  # TODO: adjust to your Redis
    rq_queue_name: str = "h5extract"  # TODO: adapt to your naming conventions
    rq_temp_dir: Path = Path("./rq_chunks")  # where workers emit temporary TIFFs
    rq_cleanup_after_merge: bool = False  # delete worker chunks after merging when True

    def resolve_worker_count(self) -> int:
        """Return the number of worker processes to spawn locally."""

        return self.max_workers or max(os.cpu_count() or 1, 1)


# ---------------------------------------------------------------------------
# Dataset discovery helpers
# ---------------------------------------------------------------------------

def _open_dataset(cfg: ExtractConfig) -> Tuple[h5py.File, h5py.Dataset]:
    """Open the HDF5 file and dataset defined in *cfg*.

    The caller is responsible for closing the returned file handle.
    """

    h5_file = h5py.File(cfg.h5_path, "r")
    try:
        dataset = h5_file[cfg.dataset_path]
    except KeyError:
        h5_file.close()
        raise
    return h5_file, dataset  # file must stay open while dataset is used


def _dataset_length(dataset: h5py.Dataset, axis: int) -> int:
    """Return how many frames/slices reside along *axis*."""

    if axis < 0:
        axis += dataset.ndim
    return dataset.shape[axis]


def compute_chunk_ranges(
    total_slices: int,
    chunk_size: int,
    start: Optional[int] = None,
    end: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Compute half-open slice ranges ``[start, stop)`` covering the dataset."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    start = 0 if start is None else max(start, 0)
    end = total_slices if end is None else min(end, total_slices)
    if start >= end:
        raise ValueError("start_index must be smaller than end_index")

    ranges: List[Tuple[int, int]] = []
    for chunk_start in range(start, end, chunk_size):
        chunk_end = min(chunk_start + chunk_size, end)
        ranges.append((chunk_start, chunk_end))
    return ranges


# ---------------------------------------------------------------------------
# I/O primitives
# ---------------------------------------------------------------------------

def _slice_to_tuple(
    axis: int, start: int, stop: int, rank: int
) -> Tuple[slice, ...]:
    slices: List[slice] = [slice(None)] * rank
    slices[axis] = slice(start, stop)
    return tuple(slices)


def load_chunk(
    cfg: ExtractConfig,
    chunk_range: Tuple[int, int],
) -> np.ndarray:
    """Load a slice range from disk.

    Workers call this function.  It returns a NumPy array that contains frames
    ``[chunk_range[0], chunk_range[1])`` in their original order.
    """

    start, stop = chunk_range
    LOGGER.debug("Loading chunk %s-%s", start, stop)
    with h5py.File(cfg.h5_path, "r") as handle:
        dataset = handle[cfg.dataset_path]
        selection = _slice_to_tuple(cfg.slice_axis, start, stop, dataset.ndim)
        arr = dataset[selection]
    return np.asarray(arr)


def write_chunk_to_bigtiff(
    data: np.ndarray,
    cfg: ExtractConfig,
    start: int,
    append: bool,
) -> None:
    """Write ``data`` into the output TIFF file.

    ``append`` should be ``False`` for the very first chunk and ``True`` for all
    following chunks.
    """

    LOGGER.debug("Writing chunk starting at %s", start)
    tifffile.imwrite(
        cfg.output_path,
        data,
        bigtiff=cfg.bigtiff,
        append=append,
        compression=cfg.compression,
        tile=cfg.tile_shape,
        photometric=cfg.photometric,
        metadata=None,
    )


def ensure_parent_directory(path: Path) -> None:
    if path.parent and not path.parent.exists():
        LOGGER.debug("Creating parent directory for %s", path)
        path.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Strategy: single-process streaming
# ---------------------------------------------------------------------------

def run_single_process(cfg: ExtractConfig) -> None:
    LOGGER.info("Running single-process conversion")
    ensure_parent_directory(cfg.output_path)

    with h5py.File(cfg.h5_path, "r") as handle:
        dataset = handle[cfg.dataset_path]
        total = _dataset_length(dataset, cfg.slice_axis)
        ranges = compute_chunk_ranges(total, cfg.chunk_size, cfg.start_index, cfg.end_index)

        append = False
        for start, stop in ranges:
            selection = _slice_to_tuple(cfg.slice_axis, start, stop, dataset.ndim)
            chunk = np.asarray(dataset[selection])
            write_chunk_to_bigtiff(chunk, cfg, start, append=append)
            append = True


# ---------------------------------------------------------------------------
# Strategy: local multiprocessing fan-out
# ---------------------------------------------------------------------------

def run_multiprocessing(cfg: ExtractConfig) -> None:
    from concurrent.futures import ProcessPoolExecutor

    LOGGER.info("Running local multiprocessing conversion")
    ensure_parent_directory(cfg.output_path)

    with h5py.File(cfg.h5_path, "r") as handle:
        dataset = handle[cfg.dataset_path]
        total = _dataset_length(dataset, cfg.slice_axis)

    ranges = compute_chunk_ranges(total, cfg.chunk_size, cfg.start_index, cfg.end_index)
    worker_cfg = dataclasses.replace(cfg)  # ensure the child has a concrete dataclass

    append = False
    with ProcessPoolExecutor(max_workers=cfg.resolve_worker_count()) as pool:
        for start, stop, chunk in _multiprocessing_iterator(
            pool,
            worker_cfg,
            ranges,
            max_in_flight=_determine_max_inflight(cfg),
        ):
            write_chunk_to_bigtiff(chunk, cfg, start, append=append)
            append = True


def _multiprocessing_iterator(
    pool,
    cfg: ExtractConfig,
    ranges: Sequence[Tuple[int, int]],
    *,
    max_in_flight: Optional[int] = None,
) -> Iterator[Tuple[int, int, np.ndarray]]:
    """Yield results from worker processes while preserving chunk order."""

    from concurrent.futures import FIRST_COMPLETED, Future, wait

    ordered_starts = [start for start, _ in ranges]
    pending: dict[int, Tuple[int, int, np.ndarray]] = {}
    next_index = 0

    ranges_iter = iter(ranges)
    inflight: dict[Future, Tuple[int, int]] = {}

    target_inflight = max_in_flight or len(ordered_starts)
    if target_inflight <= 0:
        raise ValueError("max_in_flight must be a positive integer")

    def submit_next() -> bool:
        try:
            chunk_range = next(ranges_iter)
        except StopIteration:
            return False
        future = pool.submit(load_chunk, cfg, chunk_range)
        inflight[future] = chunk_range
        return True

    # Prime the worker pool with the initial batch respecting the inflight cap.
    while len(inflight) < target_inflight and submit_next():
        pass

    while inflight:
        done, _ = wait(inflight.keys(), return_when=FIRST_COMPLETED)
        for future in done:
            start, stop = inflight.pop(future)
            data = future.result()
            pending[start] = (start, stop, data)

        while len(inflight) < target_inflight and submit_next():
            pass

        # Flush any consecutively completed chunks so the caller writes TIFF pages in-order.
        while next_index < len(ordered_starts):
            expected_start = ordered_starts[next_index]
            if expected_start not in pending:
                break
            yield pending.pop(expected_start)
            next_index += 1


def _determine_max_inflight(cfg: ExtractConfig) -> int:
    if cfg.mp_max_inflight is not None:
        if cfg.mp_max_inflight <= 0:
            raise ValueError("mp_max_inflight must be positive")
        return cfg.mp_max_inflight

    worker_count = cfg.resolve_worker_count()
    # Keep a modest multiplier so that workers stay busy without overwhelming memory usage.
    return max(worker_count * 2, 1)


# ---------------------------------------------------------------------------
# Strategy: Redis Queue (RQ) distributed workers
# ---------------------------------------------------------------------------

def enqueue_rq_jobs(cfg: ExtractConfig) -> None:
    if rq is None or redis is None:
        raise RuntimeError("rq/redis modules are unavailable – install them to use this feature")

    LOGGER.info("Enqueuing jobs onto queue '%s'", cfg.rq_queue_name)
    cfg.rq_temp_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(cfg.h5_path, "r") as handle:
        dataset = handle[cfg.dataset_path]
        total = _dataset_length(dataset, cfg.slice_axis)

    ranges = compute_chunk_ranges(total, cfg.chunk_size, cfg.start_index, cfg.end_index)

    queue = rq.Queue(cfg.rq_queue_name, connection=redis.from_url(cfg.redis_url))
    for start, stop in ranges:
        job = queue.enqueue(
            rq_worker_task,
            dataclasses.asdict(cfg),
            (start, stop),
            job_timeout="1h",
        )
        LOGGER.debug("Enqueued chunk %s-%s as job %s", start, stop, job.id)

    LOGGER.info("Enqueued %d jobs", len(ranges))


def rq_worker_task(cfg_dict: dict, chunk_range: Tuple[int, int]) -> Path:
    """Worker entry point executed by RQ.

    It stores the processed chunk as an individual TIFF and returns the path so
    the coordinator can stitch them together afterwards.
    """

    cfg = ExtractConfig(**cfg_dict)
    cfg.rq_temp_dir.mkdir(parents=True, exist_ok=True)

    start, stop = chunk_range
    data = load_chunk(cfg, (start, stop))

    temp_path = cfg.rq_temp_dir / f"chunk_{start:08d}_{stop:08d}.tiff"
    tifffile.imwrite(
        temp_path,
        data,
        bigtiff=True,
        compression=cfg.compression,
        tile=cfg.tile_shape,
        photometric=cfg.photometric,
    )
    LOGGER.info("Worker wrote %s", temp_path)
    return temp_path


def merge_rq_chunks(cfg: ExtractConfig) -> None:
    """Merge TIFF chunks produced by :func:`rq_worker_task` into ``cfg.output_path``."""

    ensure_parent_directory(cfg.output_path)

    chunk_paths = sorted(cfg.rq_temp_dir.glob("chunk_*.tiff"))
    if not chunk_paths:
        raise FileNotFoundError(
            f"No chunk TIFFs found in {cfg.rq_temp_dir}. Run the RQ workers first."
        )

    append = False
    for chunk_path in chunk_paths:
        LOGGER.debug("Merging %s", chunk_path)
        data = tifffile.imread(chunk_path)
        write_chunk_to_bigtiff(data, cfg, start=0, append=append)
        append = True
        if cfg.rq_cleanup_after_merge:
            try:
                chunk_path.unlink()
            except OSError as exc:
                LOGGER.warning("Failed to delete %s: %s", chunk_path, exc)


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["single", "mp", "rq-enqueue", "rq-merge"],
        help=(
            "single: run sequential pipeline; "
            "mp: run local multiprocessing; "
            "rq-enqueue: push jobs to Redis Queue; "
            "rq-merge: assemble worker output."
        ),
    )
    parser.add_argument(
        "--config-module",
        default=None,
        help=(
            "Optional Python module path (e.g. settings.h5extract_config) that "
            "defines a `CONFIG` object to override defaults."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )
    return parser


def _load_config(module_path: Optional[str]) -> ExtractConfig:
    if not module_path:
        return ExtractConfig()

    module = __import__(module_path, fromlist=["CONFIG"])
    if not hasattr(module, "CONFIG"):
        raise AttributeError(f"Module {module_path} does not define CONFIG")

    config = module.CONFIG
    if not isinstance(config, ExtractConfig):
        raise TypeError("CONFIG must be an instance of ExtractConfig")
    return config


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    _configure_logging(args.log_level)
    cfg = _load_config(args.config_module)

    LOGGER.info("Using configuration: %s", cfg)

    if args.mode == "single":
        run_single_process(cfg)
    elif args.mode == "mp":
        run_multiprocessing(cfg)
    elif args.mode == "rq-enqueue":
        enqueue_rq_jobs(cfg)
    elif args.mode == "rq-merge":
        merge_rq_chunks(cfg)
    else:  # pragma: no cover - argparse ensures this is unreachable
        parser.error(f"Unknown mode: {args.mode}")


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
