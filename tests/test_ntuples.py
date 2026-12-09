from pathlib import Path

import numpy as np
import pytest

from shapesmith.config import FriendConfig, NtupleConfig
from shapesmith.ntuples import MissingColumnsError, NtupleFile, describe, discover, friend_bases, join_url, list_root_files, read_ntuple
from shapesmith.testing import make_mini_dataset, make_ntuple


@pytest.fixture
def dataset(tmp_path):
    return make_mini_dataset(tmp_path, n_files=2, n_events=50), tmp_path


def _config(root, applies_to=("mc", "data", "embedding"), channels=None):
    return NtupleConfig(base=str(root / "CROWNRun"), friends=[FriendConfig(base=str(root / "CROWNFriends" / "nn"), applies_to=applies_to, channels=channels)])


def test_join_url():
    assert join_url("", "/data/x.root") == "/data/x.root"
    assert join_url("root://server.example", "/store/x.root") == "root://server.example//store/x.root"


def test_list_and_discover(dataset):
    info, root = dataset
    assert list_root_files("", str(root / "CROWNRun" / "2018" / "ZTT_1" / "mt")) == ["ZTT_1_0.root", "ZTT_1_1.root"]
    files = discover(_config(root), "2018", "ZTT_1", "mt", "mc")
    assert [f.basename for f in files] == ["ZTT_1_0.root", "ZTT_1_1.root"]
    assert files[0].friends == (str(root / "CROWNFriends" / "nn" / "2018" / "ZTT_1" / "mt" / "ZTT_1_0.root"),)
    assert files[0].nick == "ZTT_1" and files[0].channel == "mt"


def test_a_kind_with_its_own_base_is_read_there(dataset):
    """ntuples.bases: the MC from a second production, the data from the base; a friend split by kind follows."""
    _, root = dataset
    second = root / "second"
    for nick in ("ZTT_1", "SIG_1"):
        for base in ("CROWNRun", "CROWNFriends/nn"):
            (second / base / "2018").mkdir(parents=True, exist_ok=True)
            (root / base / "2018" / nick).rename(second / base / "2018" / nick)
    friends = [FriendConfig(base=str(root / "CROWNFriends" / "nn"), applies_to=("data",)), FriendConfig(base=str(second / "CROWNFriends" / "nn"), applies_to=("mc", "embedding"))]
    ntuples = NtupleConfig(base=str(root / "CROWNRun"), bases={"mc": str(second / "CROWNRun")}, friends=friends)
    mc = discover(ntuples, "2018", "ZTT_1", "mt", "mc")
    assert [f.path for f in mc] == [str(second / "CROWNRun" / "2018" / "ZTT_1" / "mt" / f"ZTT_1_{i}.root") for i in range(2)]
    assert mc[0].friends == (str(second / "CROWNFriends" / "nn" / "2018" / "ZTT_1" / "mt" / "ZTT_1_0.root"),)
    data = discover(ntuples, "2018", "DATA_A", "mt", "data")
    assert data[0].path.startswith(str(root / "CROWNRun" / "2018" / "DATA_A")) and data[0].friends[0].startswith(str(root / "CROWNFriends" / "nn" / "2018"))
    with pytest.raises(FileNotFoundError, match="ZTT_1"):
        discover(ntuples.model_copy(update={"bases": {}}), "2018", "ZTT_1", "mt", "mc")  # the MC is no longer in the base


def test_describe_names_the_kinds_with_their_own_base():
    assert describe(NtupleConfig(server="root://s", base="/store/a")) == "root://s//store/a"
    assert describe(NtupleConfig(server="root://s", base="/store/a", bases={"mc": "/store/b", "embedding": "/store/b"})) == "root://s//store/a (mc root://s//store/b, embedding root://s//store/b)"


def test_friend_applies_to_filters_kinds(dataset):
    info, root = dataset
    files = discover(_config(root, applies_to=("mc",)), "2018", "DATA_A", "mt", "data")
    assert files[0].friends == ()


def test_missing_friend_is_an_error(dataset):
    info, root = dataset
    (root / "CROWNFriends" / "nn" / "2018" / "ZTT_1" / "mt" / "ZTT_1_1.root").unlink()
    with pytest.raises(FileNotFoundError, match="ZTT_1_1.root"):
        discover(_config(root), "2018", "ZTT_1", "mt", "mc")


def test_friend_bases_follow_applies_to(dataset):
    _, root = dataset
    assert friend_bases(_config(root, applies_to=("mc",)), "mc", "mt") == [str(root / "CROWNFriends" / "nn")]
    assert friend_bases(_config(root, applies_to=("mc",)), "data", "mt") == []


def test_friends_of_other_channels_are_not_looked_for(dataset):
    _, root = dataset
    assert friend_bases(_config(root, channels=("et", "mt")), "mc", "mt") == [str(root / "CROWNFriends" / "nn")]
    assert friend_bases(_config(root, channels=("et", "mt")), "mc", "em") == []
    assert discover(_config(root, channels=("et",)), "2018", "ZTT_1", "mt", "mc")[0].friends == ()


def test_read_ntuple_joins_friends(dataset):
    info, root = dataset
    ntuple = discover(_config(root), "2018", "ZTT_1", "mt", "mc")[0]
    frame, metadata, branches = read_ntuple(ntuple, {"m_vis", "score", "event"}, {"not_there"})
    assert list(sorted(frame.columns)) == ["event", "m_vis", "score"] and len(frame) == 50
    assert frame["m_vis"].dtype == np.float32
    assert metadata["sample_type"] == "mc"
    assert {"m_vis", "score", "fake_factor", "genWeight"} <= branches


def test_remote_files_are_read_with_the_xrootd_source_of_uproot(dataset, monkeypatch):
    """root:// files: uproot's own XRootD source (fsspec-xrootd closes cached handles under long vector reads), vector
    reads of at most XROOTD_MAX_VECTOR ranges (dCache refuses larger ones) and XROOTD_TIMEOUT per request (30 s
    expire); local files without these options. read_ntuple opens every file with them."""
    import uproot

    from shapesmith import ntuples

    remote = ntuples.open_options("root://server.example//store/a.root")
    assert remote == {"handler": ntuples.XRootDSource, "timeout": ntuples.XROOTD_TIMEOUT, "max_num_elements": ntuples.XROOTD_MAX_VECTOR}
    assert issubclass(ntuples.XRootDSource, uproot.source.xrootd.XRootDSource)
    assert ntuples.XROOTD_TIMEOUT >= 600 and ntuples.XROOTD_MAX_VECTOR <= 256 and ntuples.open_options("/ceph/a.root") == {}
    info, root = dataset
    ntuple = discover(_config(root), "2018", "ZTT_1", "mt", "mc")[0]
    opened = []
    original = uproot.open
    monkeypatch.setattr(ntuples, "open_options", lambda path: opened.append(path) or {})
    monkeypatch.setattr(ntuples.uproot, "open", lambda path, **options: original(path, **options))
    read_ntuple(ntuple, {"m_vis", "score"})
    assert opened == [*ntuple.friends, ntuple.path]


def test_missing_columns_are_listed(dataset):
    info, root = dataset
    ntuple = discover(_config(root), "2018", "ZTT_1", "mt", "mc")[0]
    with pytest.raises(MissingColumnsError) as excinfo:
        read_ntuple(ntuple, {"m_vis", "nope", "also_nope"})
    assert excinfo.value.missing == ["also_nope", "nope"]


def test_friend_length_mismatch_is_an_error(tmp_path):
    main = make_ntuple(tmp_path / "main.root", {"a": np.zeros(3, dtype=np.float32)})
    friend = make_ntuple(tmp_path / "friend.root", {"b": np.zeros(2, dtype=np.float32)})
    with pytest.raises(ValueError, match="entries"):
        read_ntuple(NtupleFile(str(main), (str(friend),), "X", "mt", "main.root"), {"a", "b"})


# CROWN writes the friend of a main file without events as a tree without branches; uproot cannot write such a
# tree, so the fixture is ROOT's `TTree("ntuple", "ntuple").Write()`.
TREE_WITHOUT_BRANCHES = Path(__file__).parent / "reference" / "tree_without_branches.root"


def test_a_friend_without_branches_of_a_main_file_without_events_gives_empty_columns(tmp_path):
    main = make_ntuple(tmp_path / "main.root", {"a": np.zeros(0, dtype=np.float32)})
    frame, _, branches = read_ntuple(NtupleFile(str(main), (str(TREE_WITHOUT_BRANCHES),), "X", "mt", "main.root"), {"a", "b"}, {"c"})
    assert len(frame) == 0 and sorted(frame.columns) == ["a", "b"]
    assert branches == {"a"}


def test_a_friend_without_branches_of_a_main_file_with_events_is_an_error(tmp_path):
    main = make_ntuple(tmp_path / "main.root", {"a": np.zeros(3, dtype=np.float32)})
    with pytest.raises(MissingColumnsError, match="b"):
        read_ntuple(NtupleFile(str(main), (str(TREE_WITHOUT_BRANCHES),), "X", "mt", "main.root"), {"a", "b"})


def test_missing_columns_error_is_picklable():
    import pickle

    error = MissingColumnsError(["b", "a"], "/x.root")
    back = pickle.loads(pickle.dumps(error))
    assert back.missing == ["a", "b"] and back.path == "/x.root" and str(back) == str(error)


def test_a_tree_is_read_a_few_branches_at_a_time(dataset, monkeypatch):
    """Thousands of branches in one uproot read put thousands of XRootD vector reads in flight at once; read_ntuple
    reads READ_BRANCHES at a time and gives the same frame."""
    from shapesmith import ntuples

    info, root = dataset
    ntuple = discover(_config(root), "2018", "ZTT_1", "mt", "mc")[0]
    whole, _, _ = read_ntuple(ntuple, {"m_vis", "score", "event", "genWeight"})
    monkeypatch.setattr(ntuples, "READ_BRANCHES", 1)
    batched, _, _ = read_ntuple(ntuple, {"m_vis", "score", "event", "genWeight"})
    assert batched.sort_index(axis=1).equals(whole.sort_index(axis=1)) and ntuples.READ_BRANCHES == 1



def test_the_xrootd_source_sends_no_vector_read_without_ranges(monkeypatch):
    """uproot reads a tree without entries with vector reads of no ranges, which XRootD answers by closing the file;
    the source of read_ntuple returns no chunks for them and passes every other read on."""
    import uproot

    from shapesmith import ntuples

    calls = []
    monkeypatch.setattr(uproot.source.xrootd.XRootDSource, "chunks", lambda self, ranges, notifications: calls.append(ranges) or ["chunk"])
    source = object.__new__(ntuples.XRootDSource)  # no file is opened
    assert source.chunks([], notifications=None) == [] and calls == []
    assert source.chunks([(0, 10)], notifications=None) == ["chunk"] and calls == [[(0, 10)]]
