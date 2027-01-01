import hashlib
import os
import shutil
import uuid
import zipfile
from typing import Dict, Union
from urllib.request import urlopen

import numpy as np
import torch

from bindsnet.utils import time_steps


class SHD(torch.utils.data.Dataset):
    # language=rst
    """
    The Spiking Heidelberg Digits of `(Cramer et al. 2020)
    <https://doi.org/10.1109/TNNLS.2020.3044364>`_: the digits 0 to 9, spoken in English and
    in German, as spikes on 700 channels of a model of the inner ear. There are 20 classes,
    8,156 recordings for training and 2,264 for the test. Two of the 12 speakers are only in
    the test.

    Much of the information is in the timing of the spikes, so the set shows whether a
    network uses it. There is no part for validation: take one from the training part, and
    do not tune on the test.

    The files are read with ``h5py``, which BindsNET does not install:
    ``pip install h5py``. The data are under the licence CC BY 4.0.
    """

    url = "https://zenkelab.org/datasets/shd/"
    md5 = {
        "shd_train.h5.zip": "f3252aeb598ac776c1b526422d90eecb",
        "shd_test.h5.zip": "1503a5064faa34311c398fb0a1ed0a6f",
    }
    n_channels = 700

    def __init__(
        self,
        path: str,
        train: bool = True,
        download: bool = False,
        dt: float = 1.0,
        time: float = 1400.0,
    ) -> None:
        # language=rst
        """
        Reads one part of the set into memory.

        :param path: Directory of the files ``shd_train.h5`` and ``shd_test.h5``, or of
            their zip files.
        :param train: The training part if :code:`True`, else the test.
        :param download: Fetch the zip file (131 MB for training, 38 MB for the test) if it
            is not there.
        :param dt: Time step in ms, that of the network.
        :param time: Length of every sample in ms. The longest recording ends at 1,369 ms;
            half of them end by about 700 ms. What comes later is cut off.
        """
        super().__init__()
        if not 0 < dt <= time < float("inf"):
            raise ValueError(f"dt={dt} and time={time} give no time step")
        self.path, self.train, self.dt, self.time = path, train, dt, time
        self.steps = time_steps(time, dt)  # as many as Network.run makes

        try:  # before anything is fetched
            import h5py
        except ImportError as error:
            raise ImportError(
                "the Spiking Heidelberg Digits need h5py: pip install h5py"
            ) from error
        file = self._file(download)
        try:
            f = h5py.File(file, "r")
        except OSError as error:
            raise RuntimeError(
                f"{file} is damaged: delete it, and it is unpacked or fetched again"
            ) from error
        with f:
            # In seconds, in half precision: to 0.5 ms from 0.5 s on, to 1 ms from 1 s on.
            self._times = list(f["spikes/times"][:])
            self._channels = list(f["spikes/units"][:])
            self.labels = torch.from_numpy(f["labels"][:].astype(np.int64))
            self.speakers = torch.from_numpy(f["extra/speaker"][:].astype(np.int64))
            self.classes = [name.decode() for name in f["extra/keys"][:]]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, int]]:
        # language=rst
        """
        One recording: ``"spikes"``, a bool tensor ``[steps, 700]``, its ``"label"`` from 0
        to 19 (its word is ``classes[label]``), and its ``"speaker"``. Spikes of a channel
        that fall into the same step count as one. ``bindsnet.datasets.DataLoader`` makes
        batches ``[steps, batch, 700]``, as ``Network.run`` takes them.
        """
        # In double precision: a product in half precision would move spikes.
        ms = self._times[index].astype(np.float64) * 1000
        step = torch.from_numpy(np.floor(ms / self.dt + 1e-6).astype(np.int64))
        channel = torch.from_numpy(self._channels[index].astype(np.int64))
        inside = step < self.steps
        spikes = torch.zeros(self.steps, self.n_channels, dtype=torch.bool)
        spikes[step[inside], channel[inside]] = True
        return {
            "spikes": spikes,
            "label": int(self.labels[index]),
            "speaker": int(self.speakers[index]),
        }

    def _file(self, download: bool) -> str:
        # The unpacked file; from the zip file, or from the internet, if it is not there.
        name = f"shd_{'train' if self.train else 'test'}.h5"
        file = os.path.join(self.path, name)
        if os.path.isfile(file):
            return file
        packed = file + ".zip"
        if not os.path.isfile(packed):
            if not download:
                raise FileNotFoundError(
                    f"{file} is not there; download=True fetches it from {self.url}"
                )
            os.makedirs(self.path, exist_ok=True)
            source = self.url + name + ".zip"
            self._write(packed, lambda: urlopen(source, timeout=60), self._check)
        self._check(packed, name + ".zip")
        with zipfile.ZipFile(packed) as z:
            self._write(file, lambda: z.open(name))
        return file

    def _check(self, file: str, name: str) -> None:
        with open(file, "rb") as f:
            found = hashlib.file_digest(f, "md5").hexdigest()
        if found != self.md5[name]:
            raise RuntimeError(
                f"{name} in {self.path} is damaged, not complete or another version (md5 "
                f"{found}): delete it if it is there, and fetch it again"
            )

    def _write(self, file: str, source, check=None) -> None:
        # Under a name of its own until it is complete and checked, so that a stopped copy
        # is not taken for the file, and two that write at once do not meet.
        part = f"{file}.{uuid.uuid4().hex}.part"
        try:
            with source() as read, open(part, "wb") as write:
                shutil.copyfileobj(read, write)
            if check is not None:
                check(part, os.path.basename(file))
            os.replace(part, file)
        finally:
            if os.path.exists(part):
                os.remove(part)
