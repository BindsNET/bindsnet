"""``SHD``, the Spiking Heidelberg Digits. The tests write a small file of the same form, so
they need no download. Each docstring names the deliberate wrong changes that its test was
seen to catch.
"""

import hashlib
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from bindsnet.datasets import SHD, DataLoader
from bindsnet.datasets import shd as module
from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input

h5py = pytest.importorskip("h5py")

# Seconds (that half precision holds) and channels of three recordings; the last spike of
# the third comes at 1.5 s.
TIMES = [[0.0, 11 / 1024, 11 / 1024], [0.002, 1026 / 2048], [0.25, 1.5]]
CHANNELS = [[0, 699, 699], [5, 6], [7, 8]]
LABELS, SPEAKERS = [3, 19, 0], [4, 5, 11]


def write(file):
    with h5py.File(file, "w") as f:
        for name, data, dtype in (
            ("times", TIMES, np.float16),
            ("units", CHANNELS, np.uint16),
        ):
            rows = f.create_dataset(
                f"spikes/{name}", (len(data),), dtype=h5py.vlen_dtype(dtype)
            )
            for i, row in enumerate(data):
                rows[i] = np.asarray(row, dtype)
        f["labels"] = np.asarray(LABELS, np.uint16)
        f["extra/speaker"] = np.asarray(SPEAKERS, np.uint16)
        f["extra/keys"] = np.asarray([b"zero"] * 19 + [b"neun"])


@pytest.fixture
def folder(tmp_path):
    write(tmp_path / "shd_train.h5")
    return str(tmp_path)


@pytest.mark.parametrize("dt, last", [(1.0, 500), (0.5, 1001), (2.0, 250)])
def test_each_spike_in_its_step(folder, dt, last):
    """Caught: seconds taken for ms; ``dt`` left out; the product with 1000 in half
    precision, which moves the spike at 500.98 ms; step
    and channel exchanged."""
    digits = SHD(folder, dt=dt)
    assert len(digits) == 3 and digits.steps == 1400 / dt
    first, second = digits[0]["spikes"], digits[1]["spikes"]
    assert first.shape == (1400 / dt, 700) and first.dtype == torch.bool
    # The two spikes of channel 699 at the same time count as one.
    assert first.nonzero().tolist() == [[0, 0], [int(10.75 / dt), 699]]
    assert second.nonzero().tolist() == [[2 / dt, 5], [last, 6]]


def test_length_and_labels(folder):
    """Caught: late spikes put into the last step; labels one too high; the speakers given
    as labels."""
    digits = SHD(folder)
    assert digits[2]["spikes"].nonzero().tolist() == [[250, 7]]  # 1.5 s is cut off
    assert SHD(folder, time=1600)[2]["spikes"].nonzero().tolist()[1] == [1500, 8]
    assert [d["label"] for d in (digits[0], digits[1], digits[2])] == LABELS
    assert [digits[i]["speaker"] for i in range(3)] == SPEAKERS
    assert digits.classes[digits[1]["label"]] == "neun"
    for wrong in (dict(dt=0), dict(dt=2.0, time=1.0), dict(time=float("inf"))):
        with pytest.raises(ValueError, match="time step"):
            SHD(folder, **wrong)


@pytest.mark.parametrize("dt, time", [(3, 1400), (0.3, 1400), (1, 1000.7), (0.1, 0.3)])
def test_as_many_steps_as_a_run(folder, dt, time):
    """Caught: a number of steps that is rounded, where ``Network.run`` rounds down; one
    that is cut off, which gives 2 steps of 0.1 ms in 0.3 ms."""
    digits = SHD(folder, dt=dt, time=time)
    network = Network(dt=dt)
    layer = network.add_layer(Input(700), "X")
    network.add_monitor(Monitor(layer, ["s"]), "X")
    network.run({"X": digits[0]["spikes"].unsqueeze(1)}, time=digits.time)
    assert len(network.monitors["X"].get("s")) == len(digits[0]["spikes"])


def test_a_batch_runs_in_a_network(folder):
    """Caught: labels as tensors, which are put together as ``[1, batch, 1]``."""
    digits = SHD(folder, time=300)
    batch = next(iter(DataLoader(digits, batch_size=3)))
    assert batch["label"].tolist() == LABELS and batch["speaker"].tolist() == SPEAKERS
    assert batch["spikes"].shape == (300, 3, 700)
    network = Network(batch_size=3)
    layer = network.add_layer(Input(700, traces=True, tc_trace=1e9), "X")
    network.run({"X": batch["spikes"]}, time=digits.time)
    assert layer.x[2].nonzero().tolist() == [[7]]


@pytest.fixture
def packed(folder, monkeypatch):
    """The bytes of a zip file, whose md5 the class is told."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.write(os.path.join(folder, "shd_train.h5"), "shd_train.h5")
    os.remove(os.path.join(folder, "shd_train.h5"))
    data = data.getvalue()
    known = {"shd_train.h5.zip": hashlib.md5(data).hexdigest()}
    monkeypatch.setattr(SHD, "md5", known)
    return data


def test_download(folder, packed, monkeypatch):
    """A file is fetched only when asked for, checked, and fetched once.

    Caught: a fetch without ``download=True``; a second fetch.
    """
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(packed)

    monkeypatch.setattr(module, "urlopen", urlopen)
    with pytest.raises(FileNotFoundError, match="download=True"):
        SHD(folder)
    assert not asked
    assert len(SHD(folder, download=True)) == len(SHD(folder, download=True)) == 3
    assert asked == ["https://zenkelab.org/datasets/shd/shd_train.h5.zip"]
    assert sorted(os.listdir(folder)) == ["shd_train.h5", "shd_train.h5.zip"]


def test_a_damaged_or_stopped_download(folder, packed, monkeypatch):
    """Caught: no check of the md5; the file written under its own name from the start."""

    class Stops(io.BytesIO):
        def read(self, *n):
            raise ConnectionError("stopped")

    monkeypatch.setattr(module, "urlopen", lambda url, timeout: Stops())
    with pytest.raises(ConnectionError):
        SHD(folder, download=True)
    assert os.listdir(folder) == []
    with open(os.path.join(folder, "shd_train.h5.zip"), "wb") as f:
        f.write(packed[:-1])
    with pytest.raises(RuntimeError, match="damaged"):
        SHD(folder)
    assert os.listdir(folder) == ["shd_train.h5.zip"]


def test_a_connection_that_closes_early(folder, packed, monkeypatch):
    """It ends the data without an error. Nothing stays, and the next call works.

    Caught: the md5 looked at only after the file has its name.
    """
    answers = [packed[:100], packed]
    answer = lambda url, timeout: io.BytesIO(answers.pop(0))
    monkeypatch.setattr(module, "urlopen", answer)
    with pytest.raises(RuntimeError, match="not complete"):
        SHD(folder, download=True)
    assert os.listdir(folder) == []
    assert len(SHD(folder, download=True)) == 3


def test_a_damaged_unpacked_file(folder):
    """Caught: the error of h5py, which names neither the file nor what to do."""
    file = os.path.join(folder, "shd_train.h5")
    os.truncate(file, os.path.getsize(file) // 2)
    with pytest.raises(RuntimeError, match="shd_train.h5 is damaged: delete it"):
        SHD(folder)


def test_without_h5py(folder, packed, monkeypatch):
    """Caught: 131 MB fetched before the message."""
    monkeypatch.setitem(sys.modules, "h5py", None)
    monkeypatch.setattr(module, "urlopen", None)
    with pytest.raises(ImportError, match="pip install h5py"):
        SHD(folder, download=True)


def test_unpacked_by_several_at_once(folder, packed, monkeypatch):
    """Caught: one temporary name for all threads of a process."""
    with open(os.path.join(folder, "shd_train.h5.zip"), "wb") as f:
        f.write(packed)
    names, replace = [], os.replace
    monkeypatch.setattr(
        module.os, "replace", lambda a, b: (names.append(a), replace(a, b))
    )
    write = lambda _: SHD._write(
        digits, os.path.join(folder, "x"), lambda: io.BytesIO(packed)
    )
    digits = SHD(folder)
    names.clear()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(write, range(9)))
    assert len(set(names)) == 9
    assert sorted(os.listdir(folder)) == ["shd_train.h5", "shd_train.h5.zip", "x"]
