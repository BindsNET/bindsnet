import os
from abc import ABC
from typing import TYPE_CHECKING, Dict, Iterable, Optional, Union

import numpy as np
import torch

from bindsnet.network.nodes import Nodes
from bindsnet.network.topology import (
    AbstractConnection,
    AbstractMulticompartmentConnection,
)
from bindsnet.network.topology_features import AbstractFeature

if TYPE_CHECKING:
    from .network import Network


class AbstractMonitor(ABC):
    # language=rst
    """
    Abstract base class for state variable monitors.
    """


class Monitor(AbstractMonitor):
    # language=rst
    """
    Records state variables of interest.
    """

    def __init__(
        self,
        obj: Union[
            Nodes,
            AbstractConnection,
            AbstractMulticompartmentConnection,
            AbstractFeature,
        ],
        state_vars: Iterable[str],
        time: Optional[int] = None,
        batch_size: int = 1,
        device: str = "cpu",
        sparse: Optional[bool] = False,
    ):
        # language=rst
        """
        Constructs a ``Monitor`` object.

        :param obj: An object to record state variables from during network simulation.
        :param state_vars: Iterable of strings indicating names of state variables to record.
        :param time: If not ``None``, pre-allocate memory for state variable recording.
        :param device: Allow the monitor to be on different device separate from Network device
        """
        super().__init__()

        self.obj = obj
        self.state_vars = state_vars
        self.time = time
        self.batch_size = batch_size
        self.device = device
        self.sparse = sparse

        # if time is not specified the monitor variable accumulate the logs
        if self.time is None:
            self.device = "cpu"

        self.recording = []
        self.reset_state_variables()

    def get(self, var: str) -> torch.Tensor:
        # language=rst
        """
        Return recording to user.

        :param var: State variable recording to return.
        :return: Tensor of shape ``[time, n_1, ..., n_k]``, where ``[n_1, ..., n_k]`` is the shape of the recorded state
            variable. If ``time`` is ``None``, the logs are returned and the monitor
            is emptied.

        """
        if self.clean:
            return_logs = torch.empty(0, device=self.device)
        else:
            # If the actual run length is shorter than the preallocated time,
            # some placeholders remain and break torch.cat, so we drop them.
            entries = [e for e in self.recording[var] if torch.is_tensor(e)]
            if len(entries) == 0:
                return_logs = torch.empty(0, device=self.device)
            else:
                return_logs = torch.cat(entries, 0)
            if self.time is None:
                self.recording[var] = []
        return return_logs

    def record(self) -> None:
        # language=rst
        """
        Appends the current value of the recorded state variables to the recording.
        """
        self.clean = False
        for v in self.state_vars:
            data = getattr(self.obj, v).unsqueeze(0)
            # self.recording[v].append(data.detach().clone().to(self.device))
            record = torch.empty_like(
                data, device=self.device, requires_grad=False
            ).copy_(data, non_blocking=True)
            if self.sparse:
                record = record.to_sparse()
            self.recording[v].append(record)
            # remove the oldest element (first in the list)
            if self.time is not None:
                self.recording[v].pop(0)

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Resets recordings to empty lists.
        """
        if self.time is None:
            self.recording = {v: [] for v in self.state_vars}
        else:
            self.recording = {
                v: [[] for i in range(self.time)] for v in self.state_vars
            }
        self.clean = True


class NetworkMonitor(AbstractMonitor):
    # language=rst
    """
    Record state variables of all layers and connections.
    """

    # Whether ``state_vars`` was left out. (True for monitors pickled before 0.4.0, when
    # a ``MulticompartmentConnection`` had no ``w``.)
    _default_vars = True

    def __init__(
        self,
        network: "Network",
        layers: Optional[Iterable[str]] = None,
        connections: Optional[Iterable[str]] = None,
        state_vars: Optional[Iterable[str]] = None,
        time: Optional[int] = None,
    ):
        # language=rst
        """
        Constructs a ``NetworkMonitor`` object.

        :param network: Network to record state variables from.
        :param layers: Layers to record state variables from.
        :param connections: Connections to record state variables from.
        :param state_vars: List of strings indicating names of state variables to
            record. By default ``("v", "s", "w")``, without the weights of a
            ``MulticompartmentConnection`` that was not made by an ``MCC_`` function:
            name ``"w"`` to record these too.
        :param time: If not ``None``, pre-allocate memory for state variable recording.
        """
        super().__init__()

        self._default_vars = state_vars is None
        self.network = network
        self.layers = layers if layers is not None else list(self.network.layers.keys())
        self.connections = (
            connections
            if connections is not None
            else list(self.network.connections.keys())
        )
        self.state_vars = state_vars if state_vars is not None else ("v", "s", "w")
        self.time = time

        if self.time is not None:
            self.i = 0

        # Initialize empty recording.
        self.recording = {k: {} for k in self.layers + self.connections}

        # If no simulation time is specified, specify 0-dimensional recordings.
        if self.time is None:
            for v in self.state_vars:
                for l in self.layers:
                    if hasattr(self.network.layers[l], v):
                        self.recording[l][v] = torch.Tensor()

                for c in self.connections:
                    if self._records(self.network.connections[c], v):
                        self.recording[c][v] = torch.Tensor()

        # If simulation time is specified, pre-allocate recordings in memory for speed.
        else:
            for v in self.state_vars:
                for l in self.layers:
                    if hasattr(self.network.layers[l], v):
                        self.recording[l][v] = torch.zeros(
                            self.time, *getattr(self.network.layers[l], v).size()
                        )

                for c in self.connections:
                    if self._records(self.network.connections[c], v):
                        self.recording[c][v] = torch.zeros(
                            self.time, *getattr(self.network.connections[c], v).size()
                        )

    def _of_connection(self, c, v: str) -> torch.Tensor:
        # Recorded dense: torch cannot add a sparse step to the recording.
        data = getattr(self.network.connections[c], v)
        return (data.to_dense() if data.is_sparse else data).unsqueeze(0)

    def _records(self, connection, v: str) -> bool:
        # The weights at every step cost memory and time: those of the older classes, and
        # of the ``MCC_`` functions that replace them, are recorded as ever; those of
        # other multicompartment connections only when asked for.
        if v == "w" and self._default_vars:
            if not getattr(connection, "_old_habits", True):
                return False
        # ``b`` is None for good, ``activity`` only until the first step.
        return hasattr(connection, v) and not (v == "b" and connection.b is None)

    def get(
        self,
    ) -> Dict[
        str,
        Dict[
            str,
            Union[
                Nodes,
                AbstractConnection,
                AbstractMulticompartmentConnection,
                AbstractFeature,
            ],
        ],
    ]:
        # language=rst
        """
        Return entire recording to user.

        :return: Dictionary of dictionary of all layers' and connections' recorded
            state variables.
        """
        return self.recording

    def record(self) -> None:
        # language=rst
        """
        Appends the current value of the recorded state variables to the recording.
        """
        if self.time is None:
            for v in self.state_vars:
                for l in self.layers:
                    if hasattr(self.network.layers[l], v):
                        data = getattr(self.network.layers[l], v).unsqueeze(0).float()
                        self.recording[l][v] = torch.cat(
                            (self.recording[l][v].to(data.device), data), 0
                        )

                for c in self.connections:
                    if v in self.recording[c]:
                        data = self._of_connection(c, v)
                        self.recording[c][v] = torch.cat(
                            (self.recording[c][v].to(data.device), data), 0
                        )

        else:
            for v in self.state_vars:
                for l in self.layers:
                    if hasattr(self.network.layers[l], v):
                        data = getattr(self.network.layers[l], v).float().unsqueeze(0)
                        self.recording[l][v] = torch.cat(
                            (self.recording[l][v][1:].type(data.type()), data), 0
                        )

                for c in self.connections:
                    if v in self.recording[c]:
                        data = self._of_connection(c, v)
                        self.recording[c][v] = torch.cat(
                            (self.recording[c][v][1:].type(data.type()), data), 0
                        )

            self.i += 1

    def save(self, path: str, fmt: str = "npz") -> None:
        # language=rst
        """
        Write the recording dictionary out to file.

        :param path: The directory to which to write the monitor's recording.
        :param fmt: Type of file to write to disk. One of ``"pickle"`` or ``"npz"``.
        """
        if not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))

        if fmt == "npz":
            # Build a list of arrays to write to disk.
            arrays = {}
            for o in self.recording:
                if type(o) == tuple:
                    arrays.update(
                        {
                            "_".join(["-".join(o), v]): self.recording[o][v]
                            for v in self.recording[o]
                        }
                    )
                elif type(o) == str:
                    arrays.update(
                        {
                            "_".join([o, v]): self.recording[o][v]
                            for v in self.recording[o]
                        }
                    )

            np.savez_compressed(path, **arrays)

        elif fmt == "pickle":
            with open(path, "wb") as f:
                torch.save(self.recording, f)

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Resets recordings to empty ``torch.Tensors``.
        """
        # Reset to empty recordings
        self.recording = {k: {} for k in self.layers + self.connections}

        if self.time is not None:
            self.i = 0

        # If no simulation time is specified, specify 0-dimensional recordings.
        if self.time is None:
            for v in self.state_vars:
                for l in self.layers:
                    if hasattr(self.network.layers[l], v):
                        self.recording[l][v] = torch.Tensor()

                for c in self.connections:
                    if self._records(self.network.connections[c], v):
                        self.recording[c][v] = torch.Tensor()

        # If simulation time is specified, pre-allocate recordings in memory for speed.
        else:
            for v in self.state_vars:
                for l in self.layers:
                    if hasattr(self.network.layers[l], v):
                        self.recording[l][v] = torch.zeros(
                            self.time, *getattr(self.network.layers[l], v).size()
                        )

                for c in self.connections:
                    if self._records(self.network.connections[c], v):
                        self.recording[c][v] = torch.zeros(
                            self.time, *getattr(self.network.connections[c], v).size()
                        )
