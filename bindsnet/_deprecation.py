"""
Announces what a later release removes or changes, in one form, and holds the table of the
older connection classes and learning rules with what replaces them.
"""

import os
import sys
import warnings

SINCE = "0.4.0"
REMOVED = "0.5.0"

_GUIDE = "https://bindsnet-docs.readthedocs.io/guide/guide_moving.html"
_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep

_TOPOLOGY = "bindsnet.network.topology."
_RULES = "bindsnet.learning."
_NEW_RULES = "bindsnet.learning.MCC_learning."

_LAST_DIGITS = "MSTDP differs in the last digits"
_POOL = "w, b, norm, wmin and wmax raise an error, and were ignored before"
_CHANNELS = "learns the right weights with more than one input channel"
_LOCAL = _CHANNELS + ", and a given b is added"

# Old name: new name, and the main difference. All of them are in ``guide_moving.rst``.
REPLACED = {
    _TOPOLOGY + old: (_TOPOLOGY + new, differs)
    for old, new, differs in (
        ("Connection", "MCC_Connection", _LAST_DIGITS),
        (
            "SparseConnection",
            "MCC_SparseConnection",
            "learning changes only the stored weights, and norm works",
        ),
        (
            "MeanFieldConnection",
            "MCC_MeanFieldConnection",
            "a given b is added, and weights that are not given are drawn between wmin "
            "and wmax",
        ),
        ("Conv1dConnection", "MCC_Conv1dConnection", _CHANNELS),
        (
            "Conv2dConnection",
            "MCC_Conv2dConnection",
            "with a dilation above 1 the size of the target has to count it",
        ),
        (
            "Conv3dConnection",
            "MCC_Conv3dConnection",
            _CHANNELS
            + ", and with a kernel or padding that differs between dimensions",
        ),
        ("MaxPool1dConnection", "MCC_MaxPool1dConnection", _POOL),
        ("MaxPool2dConnection", "MCC_MaxPool2dConnection", _POOL),
        ("MaxPoo3dConnection", "MCC_MaxPool3dConnection", _POOL),
        (
            "LocalConnection",
            "MCC_LocalConnection",
            "reads the right inputs if height and width of the input differ; "
            + _LAST_DIGITS,
        ),
        ("LocalConnection1D", "MCC_LocalConnection1D", _LOCAL),
        ("LocalConnection2D", "MCC_LocalConnection2D", _LOCAL),
        ("LocalConnection3D", "MCC_LocalConnection3D", _LOCAL),
    )
}
REPLACED.update(
    {
        _RULES + rule: (_NEW_RULES + rule, differs)
        for rule, differs in (
            ("PostPre", None),
            ("WeightDependentPostPre", None),
            ("Hebbian", None),
            ("DiehlAndCook", None),
            (
                "MSTDP",
                "the last digits on Connection, SparseConnection, LocalConnection",
            ),
            ("MSTDPET", None),
            (
                "Rmax",
                "reads the trace of the spikes that have reached the target, so weights "
                "differ unless the network runs with one_step=True and the source layer is "
                "added first",
            ),
        )
    }
)

# The classes under all of these, which users build on for a class of their own.
BASES = {
    _TOPOLOGY + "AbstractConnection": "a shape in bindsnet.network.shapes",
    _RULES + "LearningRule": _NEW_RULES + "MCC_LearningRule",
}

_warned = set()


def announce(message: str) -> None:
    # language=rst
    """
    A ``FutureWarning``, which Python shows by default, at the line of the first caller
    outside the package.

    :param message: What will change, in which release, and what to do now.
    """
    level, frame = 2, sys._getframe(1)
    while frame.f_back is not None and os.path.abspath(
        frame.f_code.co_filename
    ).startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, FutureWarning, stacklevel=level)


def _old_name(cls: type):
    # The name in the tables of ``cls`` or of its nearest parent there.
    for parent in cls.__mro__:
        name = f"{parent.__module__}.{parent.__qualname__}"
        name = name.replace("bindsnet.learning.learning.", _RULES)
        if name == _RULES + "NoOp":  # every old connection makes one, unasked
            return None
        if name in REPLACED or name in BASES:
            return name
    return None


def warn_if_old(thing) -> None:
    # language=rst
    """
    Warns once per process and class if ``thing`` is a connection or a learning rule of a
    class in ``REPLACED``, or of a subclass of one of these or of ``BASES``.
    """
    cls = type(thing)
    old, this = _old_name(cls), f"{cls.__module__}.{cls.__qualname__}"
    if old is None or this in _warned:
        return
    if old in BASES:
        use = f"Make {cls.__name__} a subclass of {BASES[old]}."
    else:
        new, differs = REPLACED[old]
        use = f"Use {new}, which takes the same arguments. "
        use += f"Main difference: {differs or 'none'}."
    own = old.rpartition(".")[2] != cls.__name__
    parent = f", the parent of {cls.__name__}," if own else ""
    announce(
        f"{old}{parent} is deprecated since BindsNET {SINCE} and will be removed in "
        f"{REMOVED}. {use} See {_GUIDE}"
    )
    _warned.add(this)  # only now: with warnings as errors, the next one raises too


def warn_of_old_file(file_name, network) -> None:
    # language=rst
    """
    Warns if a network that was loaded whole has connections of the older kind: without
    their classes the file does not open.
    """
    connections = getattr(network, "connections", None) or {}
    old = {_old_name(type(c)) for c in connections.values()} - {None}
    if old:
        announce(
            f"{file_name} holds a network with {', '.join(sorted(old))}, which will be "
            f"removed in BindsNET {REMOVED}: the file will not open then. Build the "
            "network with the new connections, load the state_dict() of this one into it "
            f"and save that. See {_GUIDE}"
        )
