"""Stage 2: skims -> histograms per process, region, category, variable and variation.

Bookings: the signal in the nominal region, auxiliary processes in the nominal region without variations, every
other process in the nominal region and the regions the estimators read and write (or the explicitly requested
regions). A variation is filled for the processes whose sample kind it applies to, in its regions; a column variation
only where it changes an expression of the histogram (elsewhere it equals the nominal, and consumers fall back to
that). A variation without regions (`regions=()`, a declared-only CROWN shift) is never filled, so no datacard line
comes of it.
"""
from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from shapesmith import logs
from shapesmith.binning import RECORD, resolve, write_record
from shapesmith.config import RunConfig
from shapesmith.events import REPEATED, event_weights, iter_events, lumi, repeated_record, select, write_repeated
from shapesmith.expressions import columns_of, evaluate, mask, shift
from shapesmith.histogram import INCLUSIVE, NOMINAL_VARIATION, HistKey, Histogram, HistogramSet, raw_variable
from shapesmith.model import ABCD, NOMINAL, Analysis, Channel, ColumnVariation, DataMinus, EqualData, Process, ScoreBinning, Variable, Variation, applies
from shapesmith.parallel import run_jobs
from shapesmith.store import SKIM_COLUMNS, schema

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Booking:
    process: Process
    regions: tuple[str, ...]
    variations: tuple[Variation, ...]


@dataclass(frozen=True)
class Target:
    category: str
    cut: str | None
    variable: Variable


def estimator_regions(channel: Channel) -> tuple[str, ...]:
    regions = []
    for estimator in channel.estimators:
        if isinstance(estimator, DataMinus):
            regions += [estimator.region, estimator.target]
        elif isinstance(estimator, ABCD):
            regions += [estimator.b, estimator.c, estimator.d, estimator.target]
    return tuple(dict.fromkeys(regions))


def resolve_regions(channel: Channel, regions: list[str] | None) -> tuple[str, ...] | None:
    """An explicit region request; `all` expands to the nominal and every region of the channel."""
    if regions is None:
        return None
    names = (NOMINAL, *(region.name for region in channel.regions)) if "all" in regions else tuple(regions)
    resolved = tuple(dict.fromkeys(names))
    for name in resolved:
        channel.region(name)  # validates with a channel-specific error
    return resolved


def bookings(channel: Channel, systematics: bool, regions: list[str] | None = None) -> list[Booking]:
    requested = resolve_regions(channel, regions)
    result = []
    for process in channel.processes:
        if process.role == "auxiliary":
            if requested is None or NOMINAL in requested:
                result.append(Booking(process, (NOMINAL,), ()))
            continue
        if requested is not None:
            process_regions = requested
        elif process.role == "signal":
            process_regions = (NOMINAL,)
        else:
            process_regions = tuple(dict.fromkeys((NOMINAL, *estimator_regions(channel))))
        kind = channel.kind_of(process)
        variations = tuple(v for v in channel.variations if applies(v, kind, process.group)) if systematics else ()
        result.append(Booking(process, process_regions, variations))
    return result


def targets(channel: Channel, control: bool, variables: list[str] | None) -> list[Target]:
    if control:
        names = variables or list(channel.variables)
        return [Target(INCLUSIVE, None, channel.variables[name]) for name in names]  # KeyError for unknown variables
    return [Target(c.name, c.cut, c.variable) for c in channel.categories]


class Fill(NamedTuple):
    """The histograms of one region and variation of a booking: its cuts and weights, and per target the category
    cut and the variable expression."""

    region: str
    variation: Variation | None
    cuts: list[str]
    weights: list[str]
    targets: list[tuple[Target, str | None, str]]


def _target_exprs(target: Target, variation: Variation | None, available: set[str]) -> tuple[str | None, str]:
    if not isinstance(variation, ColumnVariation):
        return target.cut, target.variable.expr
    return (shift(target.cut, variation, available) if target.cut else None), shift(target.variable.expr, variation, available)


def plan_booking(channel: Channel, booking: Booking, targets_: list[Target], available: set[str]) -> list[Fill]:
    """What to fill: every region with its applicable variations; a column variation only for the targets whose
    cuts, weights, category or variable it changes."""
    fills = []
    for region_name in booking.regions:
        region = channel.region(region_name)
        nominal = select(channel, booking.process, region)
        for variation in (None, *(v for v in booking.variations if v.regions is None or region_name in v.regions)):
            selection = select(channel, booking.process, region, variation, available)
            if selection is None:
                logger.debug(f"{booking.process.name}: variation {variation.name} not applicable, skipped")
                continue
            exprs = [(target, *_target_exprs(target, variation, available)) for target in targets_]
            if isinstance(variation, ColumnVariation) and selection == nominal:
                exprs = [(target, cut, expr) for target, cut, expr in exprs if (cut, expr) != (target.cut, target.variable.expr)]
            if exprs:
                fills.append(Fill(region_name, variation, *selection, exprs))
    return fills


# the skim columns one read of a booking holds at most (besides the bookkeeping columns): with every CROWN shift of a
# production a booking reads thousands of columns (v8: ~3800 per tau channel), as one frame tens of GB per worker; its
# fills are then read in batches, each with the nominal columns again and the shifted columns of its own variations
FILL_COLUMNS = 400
# the skim rows one read of a booking holds at most: each batch of fills is read in pieces of consecutive skim files
# (events.iter_events) whose histograms add up; ttbar in mt (v8 2018: 3.1 M rows, ~430 columns per batch) ran out of
# memory as one frame (arrow table, its pandas copy and the concatenation of the samples)
FILL_ROWS = 500_000


def _fill_exprs(fill: Fill) -> list[str]:
    return fill.cuts + fill.weights + [e for _, cut, var in fill.targets for e in (cut, var) if e]


def fill_batches(fills: list[Fill], limit: int | None = None) -> list[list[Fill]]:
    """The fills of a booking in their order, in batches whose columns together stay within `limit` (None:
    FILL_COLUMNS); a fill that alone reads more is a batch of its own."""
    limit = FILL_COLUMNS if limit is None else limit
    batches: list[list[Fill]] = []
    columns: set[str] = set()
    for f in fills:
        mine = columns_of(_fill_exprs(f))
        if not batches or (batches[-1] and len(columns | mine) > limit):
            batches.append([])
            columns = set()
        batches[-1].append(f)
        columns |= mine
    return batches


def fill_booking(config: RunConfig, analysis: Analysis, channel_name: str, booking: Booking, targets_: list[Target]) -> dict[HistKey, Histogram]:
    """All histograms of one booking, from the process's skims read in batches of fills (fill_batches), each in pieces
    of at most FILL_ROWS rows (events.iter_events) whose histograms add up."""
    unresolved = [t.variable.name for t in targets_ if isinstance(t.variable.edges, EqualData)]
    if unresolved:
        raise ValueError(f"{channel_name}: the equal-data binning of {', '.join(unresolved)} is not resolved (fill through run_hist)")
    start = time.monotonic()
    channel = analysis.channel(channel_name)
    process = booking.process
    nicks = [s.nick for s in channel.samples_of(process.group)]
    fills = plan_booking(channel, booking, targets_, schema(config.skim_dir, channel_name, nicks))
    lumi_pb = lumi(analysis, channel, process)
    result: dict[HistKey, Histogram] = {}
    batches = fill_batches(fills)
    events, reads = 0, 0
    for index, batch in enumerate(batches):
        for frame in iter_events(config, analysis, channel, nicks, set(SKIM_COLUMNS) | columns_of([e for f in batch for e in _fill_exprs(f)]), FILL_ROWS):
            for key, histogram in _fill_batch(frame, batch, channel_name, process, lumi_pb).items():
                if key in result:
                    result[key].add(histogram)
                else:
                    result[key] = histogram
            events += len(frame) if index == 0 else 0
            reads += 1
            del frame
    logger.debug(
        f"{channel_name}/{process.name}: {len(result)} histograms from {events} events of {len(nicks)} samples "
        f"({len(fills)} fills in {len(booking.regions)} regions, {len(batches)} batches in {reads} reads), {logs.duration(time.monotonic() - start)}"
    )
    return result


def _fill_batch(frame, fills: list[Fill], channel_name: str, process: Process, lumi_pb: float) -> dict[HistKey, Histogram]:
    """The histograms of the fills of one batch from its frame."""
    result: dict[HistKey, Histogram] = {}
    for f in fills:
        # only the columns this fill reads: copying every column of the frame per fill took 70 % of the time of a
        # booking with many column variations and doubled its memory (tau-ID MC: ~1000 columns, ~130 fills)
        used = {"norm_weight"} | columns_of(f.weights + [e for _, cut, var in f.targets for e in (cut, var) if e])
        selected = frame.loc[mask(frame, f.cuts), [column for column in frame.columns if column in used]]
        w = event_weights(selected, f.weights, lumi_pb)
        for target, cut, expr in f.targets:
            in_category = mask(selected, [cut]) if cut else np.ones(len(selected), dtype=bool)
            values = evaluate(selected, expr).astype(np.float64)
            finite = np.isfinite(values) & np.isfinite(w)
            if (in_category & ~finite).any():
                logger.warning(f"{process.name}/{f.region}/{target.variable.name}: {(in_category & ~finite).sum()} events with NaN/inf skipped")
            keep = in_category & finite
            key = HistKey(channel_name, target.category, process.name, f.region, f.variation.name if f.variation else NOMINAL_VARIATION, target.variable.name)
            result[key] = Histogram.fill(target.variable.fill_edges, values[keep], w[keep])
            if f.variation is None and isinstance(target.variable.edges, ScoreBinning):
                raw = keep & (w != 0.0)
                result[dataclasses.replace(key, variable=raw_variable(key.variable))] = Histogram.fill(target.variable.fill_edges, values[raw])
    return result


def _fill_job(args) -> dict[HistKey, Histogram]:
    return fill_booking(*args)


def run_hist(config: RunConfig, analysis: Analysis, channels: list[str] | None, control: bool, variables: list[str] | None, systematics: bool, processes: list[str] | None, output: Path, regions: list[str] | None = None) -> HistogramSet:
    """Fill every booked histogram of the requested channels into `output` (+ .json index).

    The requested scopes (channel, process, region, category, variable) are always filled; histograms of other
    scopes already in `output` are kept. The edges of EqualData variables are computed from the data first and
    recorded in binning.json next to `output`, the repeated events of the data and embedding samples, which are not
    filled (events.read_events), in repeated_events.json."""
    output = Path(output)
    repeated = repeated_record(config, analysis, channels or config.channels)
    jobs, scopes, record = [], set(), {}
    for channel_name in channels or config.channels:
        channel = analysis.channel(channel_name)
        targets_, record[channel_name] = resolve(config, analysis, channel_name, targets(channel, control, variables))
        chosen = [b for b in bookings(channel, systematics, regions) if not processes or b.process.name in processes]
        for booking in chosen:
            jobs.append((config, analysis, channel_name, booking, targets_))
            scopes |= {(channel_name, booking.process.name, region, t.category, t.variable.name) for region in booking.regions for t in targets_}
            scopes |= {(channel_name, booking.process.name, region, t.category, raw_variable(t.variable.name)) for region in booking.regions for t in targets_ if isinstance(t.variable.edges, ScoreBinning)}
        logger.info(
            f"{channel_name}: {len(chosen)} processes, {len(targets_)} {'control variables' if control else 'categories'}, "
            f"regions {', '.join(dict.fromkeys(r for b in chosen for r in b.regions))}, {'with' if systematics else 'without'} systematics"
        )
    hset = HistogramSet()
    if output.exists():
        previous = HistogramSet.load(output)
        hset.update((key, h) for key, h in previous.items() if (key.channel, key.process, key.region, key.category, key.variable) not in scopes)
        logger.info(f"{output}: filling {len(scopes)} histogram scopes, keeping {len(hset)} other histograms")
    logger.info(f"filling {len(jobs)} process bookings with {config.workers} workers")
    for job, result, error in run_jobs(_fill_job, jobs, config.workers, label="hist"):
        if error is not None:
            raise RuntimeError(f"{job[2]}/{job[3].process.name}: {error}") from error
        hset.update(result)
    hset.save(output)
    logger.info(f"{len(hset)} histograms written to {output}")
    record = {channel: entries for channel, entries in record.items() if entries}
    if record:
        logger.info(f"equal-data bin edges recorded in {write_record(output.parent / RECORD, record)}")
    if (path := write_repeated(output.parent / REPEATED, analysis, repeated)) is not None:
        logger.info(f"repeated events recorded in {path}")
    return hset
