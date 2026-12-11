"""Locate CROWN ntuples and their friend trees, and read columns from them with uproot."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

import pandas as pd
import uproot

from shapesmith.config import NtupleConfig

TREE = "ntuple"
# How uproot reads root:// files (n-tuples with every CROWN shift: thousands of branches, up to 3 GB per file):
# - its own XRootD source, not fsspec-xrootd (its default when installed), whose cache of file handles closes a handle
#   while long vector reads on it are pending ("Failed to close file", "Operation expired");
# - at most XROOTD_MAX_VECTOR ranges per vector read: dCache refuses larger ones ("Single readv transfer is too large");
# - XROOTD_TIMEOUT seconds per request instead of 30, which a vector read at the ~20 MB/s of a dCache stream exceeds;
# - no vector read without ranges (see XRootDSource).
XROOTD_TIMEOUT = 900.0
XROOTD_MAX_VECTOR = 64
# branches per read of a tree: uproot submits the vector reads of all baskets of one read at once; thousands in flight
# (an n-tuple with every shift: ~4900 branches of ~40 baskets) crash the XRootD client of busy workers (std::bad_alloc,
# std::length_error in its callbacks), a few hundred at a time do not
READ_BRANCHES = 256


class XRootDSource(uproot.source.xrootd.XRootDSource):
    """uproot's XRootD source without vector reads that have no ranges.

    uproot reads the baskets of a tree without entries with a vector read of no ranges; XRootD answers it by closing
    the file (asynchronously), and the next read fails with "I/O operation on closed file" (v8 S1 skim 2018: em of
    WWTo4Q, file 6, a tree without entries of ~4300 branches read in 17 batches).
    """

    def chunks(self, ranges, notifications):
        if not ranges:
            return []
        return super().chunks(ranges, notifications)


def open_options(path: str) -> dict:
    """The options of uproot.open for a file: those of XRootD for a root:// URL, none for a local file."""
    if not path.startswith("root://"):
        return {}
    return {"handler": XRootDSource, "timeout": XROOTD_TIMEOUT, "max_num_elements": XROOTD_MAX_VECTOR}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NtupleFile:
    path: str               # full path or xrootd URL of the main ntuple
    friends: tuple[str, ...]  # full paths/URLs of the friend files, same order as the config
    nick: str
    channel: str
    basename: str


class MissingColumnsError(ValueError):
    def __init__(self, missing: list[str], path: str):
        self.missing = sorted(missing)
        self.path = path
        super().__init__(f"{path}: missing columns: {', '.join(self.missing)}")

    def __reduce__(self):  # picklable with its two arguments, so that worker processes can hand it back
        return (MissingColumnsError, (self.missing, self.path))


def join_url(server: str, path: str) -> str:
    """'root://server' + '/store/...' -> 'root://server//store/...'; local paths pass through."""
    if not server:
        return path
    return f"{server.rstrip('/')}/{path}"


def list_root_files(server: str, directory: str) -> list[str]:
    """Sorted basenames of the .root files in `directory` (xrootd when `server` is set)."""
    if server:
        from XRootD import client  # optional dependency, only needed for remote access
        from XRootD.client.flags import DirListFlags

        status, listing = client.FileSystem(server).dirlist(directory, DirListFlags.STAT)
        if not status.ok or listing is None:
            raise FileNotFoundError(f"cannot list {join_url(server, directory)}: {status.message}")
        names = [entry.name for entry in listing]
    else:
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"cannot list {directory}")
        names = os.listdir(directory)
    return sorted(name for name in names if name.endswith(".root"))


def friend_bases(ntuples: NtupleConfig, kind: str, channel: str) -> list[str]:
    """The friend bases that apply to a sample kind in a channel, in configured order (later friends override earlier
    ones)."""
    return [friend.base for friend in ntuples.friends if kind in friend.applies_to and (friend.channels is None or channel in friend.channels)]


def describe(ntuples: NtupleConfig) -> str:
    """The base of the main n-tuples for the logs, with the kinds that read their own base (`ntuples.bases`)."""
    others = ", ".join(f"{kind} {join_url(ntuples.server, base)}" for kind, base in ntuples.bases.items())
    return join_url(ntuples.server, ntuples.base) + (f" ({others})" if others else "")


def discover(ntuples: NtupleConfig, era: str, nick: str, channel: str, kind: str) -> list[NtupleFile]:
    """Main files of one sample and channel, below the base of its kind, with their friend files; missing friends are
    an error."""
    main_dir = f"{ntuples.base_of(kind).rstrip('/')}/{era}/{nick}/{channel}"
    basenames = list_root_files(ntuples.server, main_dir)
    friend_dirs = [f"{base.rstrip('/')}/{era}/{nick}/{channel}" for base in friend_bases(ntuples, kind, channel)]
    friend_listings = [set(list_root_files(ntuples.server, directory)) for directory in friend_dirs]
    missing = [f"{directory}/{name}" for directory, names in zip(friend_dirs, friend_listings) for name in basenames if name not in names]
    if missing:
        raise FileNotFoundError("missing friend files:\n" + "\n".join(missing))
    logger.debug(f"{channel}/{nick}: {len(basenames)} files in {join_url(ntuples.server, main_dir)}" + (f", {len(friend_dirs)} friends each" if friend_dirs else ""))
    return [
        NtupleFile(
            path=join_url(ntuples.server, f"{main_dir}/{name}"),
            friends=tuple(join_url(ntuples.server, f"{directory}/{name}") for directory in friend_dirs),
            nick=nick,
            channel=channel,
            basename=name,
        )
        for name in basenames
    ]


def _arrays(tree, names: list[str]) -> dict:
    """The branches `names` of a tree as numpy arrays, read READ_BRANCHES at a time."""
    result = {}
    for start in range(0, len(names), READ_BRANCHES):
        result.update(tree.arrays(names[start:start + READ_BRANCHES], library="np"))
    return {name: result[name] for name in names}


def read_ntuple(ntuple: NtupleFile, columns: set[str], optional: set[str] = frozenset()) -> tuple[pd.DataFrame, dict, set[str]]:
    """The requested columns of one ntuple (+ friends), the CROWN metadata of the main file and the names of all
    branches, opening every file once (remote opens cost seconds).

    Columns in `optional` may be absent (they are left out); any other missing column raises MissingColumnsError,
    except in a main file without events: CROWN writes its friends as trees without branches, so their columns are
    returned empty.
    """
    paths = (*ntuple.friends, ntuple.path)  # main file last so that it overrides friends
    handles = [uproot.open(path, **open_options(path)) for path in paths]
    try:
        sources: dict[str, int] = {}
        for index, handle in enumerate(handles):
            for name in handle[TREE].keys():
                sources[name] = index
        absent = set(columns) - set(sources) - set(optional)
        if absent and handles[-1][TREE].num_entries:
            raise MissingColumnsError(sorted(absent), ntuple.path)
        by_handle: dict[int, list[str]] = {}
        for column in sorted(set(columns) & set(sources)):
            by_handle.setdefault(sources[column], []).append(column)
        frames = [pd.DataFrame(_arrays(handles[index][TREE], names)) for index, names in by_handle.items()]
        if absent:
            frames.append(pd.DataFrame({name: pd.Series(dtype="float32") for name in sorted(absent)}))
        main = handles[-1]
        metadata = json.loads(str(main["metadata"])) if "metadata" in main else {}
    finally:
        for handle in handles:
            handle.close()
    lengths = {len(frame) for frame in frames}
    if len(lengths) > 1:
        raise ValueError(f"{ntuple.path}: friend trees have different numbers of entries {sorted(lengths)}")
    return (pd.concat(frames, axis=1) if frames else pd.DataFrame()), metadata, set(sources)
