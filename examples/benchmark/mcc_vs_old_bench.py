"""
Old connection classes against their multicompartment twins, on the same seeded
networks.

Each side of a comparison is a code root (a checkout or worktree). The driver
starts one long-lived worker process per side with ``PYTHONPATH`` set to that root;
the worker prints the ``bindsnet`` it loaded and its commit, and the driver stops
if the path is not inside the root. Timed runs then alternate between the sides,
one run at a time, in alternating order.

    # one side (baseline):
    python examples/benchmark/mcc_vs_old_bench.py --root A --out results.json
    # before and after (the speed rule), or the same code twice (noise):
    python examples/benchmark/mcc_vs_old_bench.py --root A --root B --out cmp.json

Take timings under a lock file: ``--lock <file>`` holds it exclusively for each
workload in turn, so test suites (``flock -s``) can run between workloads; for a short
run, ``flock -x <file> python ...`` does the same.

Measured per workload and side:
* ``time``: seconds per simulated step, the median of ``--rounds`` timed runs. A run is
  ``--steps`` steps, or fewer for slow workloads (about ``--run-seconds`` per run,
  never fewer than 10 steps); the number is chosen once per workload and is the same
  for both sides;
* ``gpu_peak_mib``: ``torch.cuda.max_memory_allocated`` during a timed run;
* ``cpu_rss_mib``: maximum resident memory of a fresh process that imports the
  package, builds the network and runs it once (``--memory``), next to the same
  number for a process that only imports (``rss_import_only_mib``).
"""

import argparse
import fcntl
import gc
import json
import os
import re
import resource
import statistics
import subprocess
import sys
import time

N_IN, N_OUT, SPARSE_DENSITY = 784, 400, 0.1
INPUT_RATE = 0.05  # spike probability per input per step


def workloads(devices, batches):
    """Every workload as a dict. ``impl`` names the side of a twin pair."""
    out = []
    for dev in devices:
        for b in batches:
            for shape in ("dense", "sparse"):
                rules = ["none", "PostPre", "MSTDP", "WeightDependentPostPre", "Rmax"]
                rules.append("DiehlAndCook")
                for rule in rules:
                    impls = ["old", "mcc"]
                    if shape == "sparse" and b > 1:
                        # "mcc" stores one copy of the weights per sample
                        # (batch_size=b, as DiehlAndCook2015 does); this one shares
                        # a single copy (batch_size=1, the default of Weight).
                        impls.append("mcc_one_copy")
                    for impl in impls:
                        out.append(dict(shape=shape, rule=rule, impl=impl, batch=b))
            # "mcc" is the twin of the old class; the other two are the ``MeanField``
            # feature, which sums the weights of a target, and a plain weight of w / n.
            for impl in ("old", "mcc", "mcc_meanfield_feature", "mcc_meanfield_weight"):
                out.append(dict(shape="meanfield", rule="none", impl=impl, batch=b))
            for shape in (
                *("conv1d", "conv2d", "conv3d"),
                *("local", "local1d", "local2d", "local3d"),
            ):
                rules = ["none", "PostPre", "MSTDP", "MSTDPET"]
                rules.append("WeightDependentPostPre")
                if shape == "local":  # the only other old class that takes Rmax
                    rules.append("Rmax")
                for rule in rules:
                    for impl in ("old", "mcc"):
                        out.append(dict(shape=shape, rule=rule, impl=impl, batch=b))
                # The old rule takes no other shape than ``local``.
                for impl in ("old", "mcc") if shape == "local" else ("mcc",):
                    out.append(
                        dict(shape=shape, rule="DiehlAndCook", impl=impl, batch=b)
                    )
            for shape in ("maxpool1d", "maxpool2d", "maxpool3d"):
                for rule in ("none", "decay"):  # no rule: a decay of the counts
                    for impl in ("old", "mcc"):
                        out.append(dict(shape=shape, rule=rule, impl=impl, batch=b))
        for w in out:
            w.setdefault("device", dev)
    for w in out:
        w["name"] = f"{w['shape']}/{w['rule']}/{w['impl']}/b{w['batch']}/{w['device']}"
    return out


# ----------------------------------------------------------------------------
# Worker side: everything below imports bindsnet from PYTHONPATH.
# ----------------------------------------------------------------------------


def _source_target_shapes(shape):
    return {
        "dense": ((N_IN,), (N_OUT,)),
        "sparse": ((N_IN,), (N_OUT,)),
        "meanfield": ((N_IN,), (N_OUT,)),
        "conv1d": ((4, 200), (16, 196)),
        "conv2d": ((1, 28, 28), (16, 24, 24)),
        "conv3d": ((1, 12, 12, 12), (8, 10, 10, 10)),
        "local": ((N_IN,), (16 * 6 * 6,)),
        "local1d": ((4, 200), (8, 40)),
        "local2d": ((1, 28, 28), (16, 6, 6)),
        "local3d": ((1, 12, 12, 12), (8, 3, 3, 3)),
        "maxpool1d": ((16, 196), (16, 98)),
        "maxpool2d": ((16, 24, 24), (16, 12, 12)),
        "maxpool3d": ((8, 10, 10, 10), (8, 5, 5, 5)),
    }[shape]


def build(w):
    """Build the seeded network of workload ``w``; return (network, run kwargs)."""
    import torch

    from bindsnet.learning import MCC_learning as M
    from bindsnet.learning import learning as L
    from bindsnet.network import Network
    from bindsnet.network import topology as T
    from bindsnet.network import topology_features as tf
    from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes

    torch.manual_seed(0)
    src_shape, tgt_shape = _source_target_shapes(w["shape"])
    net = Network(dt=1.0, batch_size=w["batch"])
    # Rmax asks for neurons that spike at random, and for traces that add up.
    nodes = SRM0Nodes if w["rule"] == "Rmax" else LIFNodes
    traces = dict(traces=True, traces_additive=w["rule"] == "Rmax")
    net.add_layer(Input(shape=list(src_shape), **traces), "in")
    net.add_layer(nodes(shape=list(tgt_shape), **traces), "out")
    src, tgt = net.layers["in"], net.layers["out"]
    decay = 0.1 if w["rule"] == "decay" else None
    rule = "none" if w["rule"] == "decay" else w["rule"]
    old_rule = None if rule == "none" else getattr(L, rule)
    # Only for the twin: a root from before a rule was added can still time the old class.
    new_rule = None if rule == "none" or w["impl"] == "old" else getattr(M, rule)
    pairs = rule.endswith("PostPre") or rule == "DiehlAndCook"
    nu = (1e-4, 1e-2) if pairs else (1e-3, 1e-3)
    learn = {} if rule == "none" else {"update_rule": old_rule, "nu": nu}
    bounds = dict(wmin=0.0, wmax=1.0)

    if w["shape"] in ("dense", "sparse", "meanfield"):
        w0 = torch.rand(N_IN, N_OUT)
        if w["shape"] == "sparse":
            w0 = w0 * (torch.rand(N_IN, N_OUT) < SPARSE_DENSITY)
        if w["impl"] == "old":
            cls = {
                "dense": T.Connection,
                "sparse": T.SparseConnection,
                "meanfield": T.MeanFieldConnection,
            }[w["shape"]]
            wv = w0[0] if w["shape"] == "meanfield" else w0
            conn = cls(src, tgt, w=wv, **bounds, **learn)
        elif (w["shape"], w["impl"]) == ("meanfield", "mcc"):
            conn = T.MCC_MeanFieldConnection(src, tgt, w=w0[0], **bounds)
        else:
            kw = dict(range=[0.0, 1.0])
            if new_rule is not None:
                kw.update(learning_rule=new_rule, nu=list(nu))
            if w["impl"] == "mcc_meanfield_feature":
                pipeline = [
                    tf.MeanField(),
                    tf.Weight("w", w0[0].expand_as(w0).clone(), **kw),
                ]
            elif w["impl"] == "mcc_meanfield_weight":
                pipeline = [tf.Weight("w", (w0[0] / N_IN).expand_as(w0).clone(), **kw)]
            else:
                sparse = w["shape"] == "sparse"
                copies = 1 if w["impl"] == "mcc_one_copy" else w["batch"]
                pipeline = [tf.Weight("w", w0, sparse=sparse, batch_size=copies, **kw)]
            conn = T.MulticompartmentConnection(
                src, tgt, device=w["device"], pipeline=pipeline
            )
    elif w["shape"].startswith(("conv", "local")):
        # The same arguments for both; only the rule comes from the other module.
        old = w["impl"] == "old"
        name, k, stride = {
            "conv1d": ("Conv1dConnection", 5, 1),
            "conv2d": ("Conv2dConnection", 5, 1),
            "conv3d": ("Conv3dConnection", 3, 1),
            "local": ("LocalConnection", 8, 4),
            "local1d": ("LocalConnection1D", 5, 5),
            "local2d": ("LocalConnection2D", 8, 4),
            "local3d": ("LocalConnection3D", 4, 4),
        }[w["shape"]]
        if rule != "none":
            learn["update_rule"] = old_rule if old else new_rule
        if w["shape"] == "local":
            learn["input_shape"] = (28, 28)
        cls = getattr(T, name if old else f"MCC_{name}")
        n = tgt_shape[0] if len(tgt_shape) > 1 else 16
        conn = cls(
            src, tgt, kernel_size=k, stride=stride, n_filters=n, **bounds, **learn
        )
    else:
        dims = w["shape"][7:]
        name = f"MCC_MaxPool{dims}Connection"
        if w["impl"] == "old":  # the old 3D name has a typo
            name = f"MaxPoo{'' if dims == '3d' else 'l'}{dims}Connection"
        conn = getattr(T, name)(src, tgt, kernel_size=2, stride=2, decay=decay)
    net.add_connection(conn, "in", "out")
    net.to(w["device"])
    run_kw = {"reward": 1.0} if rule in ("MSTDP", "MSTDPET", "Rmax") else {}
    return net, run_kw


def _inputs(w, steps):
    import torch

    g = torch.Generator().manual_seed(1)
    src_shape, _ = _source_target_shapes(w["shape"])
    x = torch.rand(steps, w["batch"], *src_shape, generator=g) < INPUT_RATE
    return {"in": x.to(w["device"])}


def _sync(device):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def _free_last_workload(device):
    """Make sure the previous network is not counted in the next one's peak."""
    import torch

    gc.collect()  # networks hold reference cycles
    if device == "cuda":
        torch._C._cuda_clearCublasWorkspaces()  # 8 MiB, kept by the first matmul
        torch.cuda.empty_cache()
        left = torch.cuda.memory_allocated() / 2**20
        if left > 1:
            raise RuntimeError(f"{left:.0f} MiB left by the last workload")


def _prepare(w, steps):
    """Build the network and its inputs, and run once as warm-up."""
    net, run_kw = build(w)
    x = _inputs(w, steps)
    # Copies, because a network reset zeroes the last step of the caller's input.
    net.run(inputs={k: v.clone() for k, v in x.items()}, time=steps, **run_kw)
    net.reset_state_variables()
    return net, run_kw, x


def _timed_run(device, steps, net, run_kw, x):
    """One timed run: seconds per step and peak GPU memory without the inputs."""
    import torch

    x_run = {k: v.clone() for k, v in x.items()}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _sync(device)
    t0 = time.perf_counter()
    net.run(inputs=x_run, time=steps, **run_kw)
    _sync(device)
    elapsed = time.perf_counter() - t0
    net.reset_state_variables()
    gpu = None
    if device == "cuda":
        # The inputs live through the whole run and grow with the number of steps,
        # which calibration picks per workload: leave them out.
        inputs = sum(v.nbytes for d in (x, x_run) for v in d.values())
        gpu = (torch.cuda.max_memory_allocated() - inputs) / 2**20
    return dict(time=elapsed / steps, gpu_peak_mib=gpu)


def serve():
    """Long-lived worker: answers one JSON request per stdin line."""
    import torch

    import bindsnet

    root = os.path.dirname(os.path.dirname(os.path.abspath(bindsnet.__file__)))
    commit = subprocess.run(
        ["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if commit:
        dirty = subprocess.run(
            ["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        commit += "+dirty" if dirty else ""
    elif os.path.exists(os.path.join(root, "CODE_VERSION")):
        # A copy without .git (for example on the cluster) names its commit here.
        with open(os.path.join(root, "CODE_VERSION")) as f:
            commit = f.read().strip()
    hello = dict(
        bindsnet=bindsnet.__file__,
        commit=commit or "unknown",
        host=os.uname().nodename,
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )
    print(json.dumps(hello), flush=True)
    current = None  # ((workload name, steps), (network, run kwargs, inputs))
    for line in sys.stdin:
        req = json.loads(line)
        w, steps = req["workload"], req["steps"]
        try:
            if current is None or current[0] != (w["name"], steps):
                current = None
                _free_last_workload(w["device"])
                current = ((w["name"], steps), _prepare(w, steps))
            reply = _timed_run(w["device"], steps, *current[1])
        except Exception as e:  # recorded per workload, never hidden
            current = None
            reply = dict(error=f"{type(e).__name__}: {str(e)[:200]}")
        print(json.dumps(reply), flush=True)


def memory_once(w, steps):
    """Fresh process: import, build, run once, report maximum resident memory."""
    import torch  # noqa: F401

    import bindsnet  # noqa: F401

    if w is None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(json.dumps(dict(cpu_rss_mib=rss)))
        return
    try:
        net, run_kw = build(w)
        net.run(inputs=_inputs(w, steps), time=steps, **run_kw)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(json.dumps(dict(cpu_rss_mib=rss)))
    except Exception as e:
        print(json.dumps(dict(error=f"{type(e).__name__}: {str(e)[:200]}")))


# ----------------------------------------------------------------------------
# Driver side
# ----------------------------------------------------------------------------


def _env(root):
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _check_root(hello, root):
    path = os.path.realpath(hello["bindsnet"])
    if not path.startswith(os.path.realpath(root) + os.sep):
        sys.exit(f"STOP: side {root} loaded bindsnet from {path}, not from its root")


class Side:
    def __init__(self, label, root):
        self.label, self.root = label, os.path.abspath(root)
        self.proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=_env(self.root),
            cwd=self.root,
        )
        self.hello = json.loads(self.proc.stdout.readline())
        _check_root(self.hello, self.root)
        print(
            f"side {label}: {self.root}\n  bindsnet {self.hello['bindsnet']}\n"
            f"  commit {self.hello['commit']}  torch {self.hello['torch']}  "
            f"threads {self.hello['threads']}  cuda {self.hello['cuda']}",
            flush=True,
        )

    def time(self, w, steps):
        self.proc.stdin.write(json.dumps(dict(workload=w, steps=steps)) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def memory(self, w, steps):
        args = [sys.executable, os.path.abspath(__file__), "--memory-worker"]
        args += [json.dumps(w), str(steps)]
        out = subprocess.run(
            args, capture_output=True, text=True, env=_env(self.root), cwd=self.root
        )
        lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
        if not lines:
            return dict(error=(out.stderr.strip().splitlines() or ["no output"])[-1])
        return json.loads(lines[-1])

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", action="append", help="code root; give one or two")
    p.add_argument("--out", required=False, help="write results as JSON here")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument(
        "--steps",
        type=int,
        default=100,
        help="most steps per timed run; slow workloads use fewer (see --run-seconds)",
    )
    p.add_argument(
        "--run-seconds",
        type=float,
        default=1.5,
        help="target length of one timed run; steps = this / probed time per step, "
        "between 10 and --steps, chosen once from side A and used for both sides",
    )
    p.add_argument(
        "--lock",
        default="",
        help="hold an exclusive lock on this file while each workload is measured "
        "(instead of wrapping the whole run in flock -x)",
    )
    p.add_argument("--devices", default="cpu,cuda")
    p.add_argument("--batches", default="1,16,64")
    p.add_argument("--filter", default="", help="regex on workload names")
    p.add_argument("--memory", action="store_true", help="also measure CPU memory")
    p.add_argument(
        "--resume",
        action="store_true",
        help="keep the workloads already in --out (same sides) and measure the rest; "
        "for jobs that can be preempted",
    )
    p.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--memory-worker", nargs=2, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.serve:
        return serve()
    if a.memory_worker:
        w = json.loads(a.memory_worker[0])
        return memory_once(w, int(a.memory_worker[1]))

    import torch

    devices = [d for d in a.devices.split(",") if d]
    if "cuda" in devices and not torch.cuda.is_available():
        devices.remove("cuda")
    here = os.path.dirname(os.path.abspath(__file__))
    roots = a.root or [os.path.dirname(os.path.dirname(here))]
    if len(roots) > 2:
        sys.exit("give one or two --root")
    sides = [Side(chr(ord("A") + i), r) for i, r in enumerate(roots)]
    todo = [
        w
        for w in workloads(devices, [int(b) for b in a.batches.split(",")])
        if re.search(a.filter, w["name"])
    ]
    results = dict(
        sides={s.label: dict(root=s.root, **s.hello) for s in sides},
        steps=a.steps,
        rounds=a.rounds,
        started=time.strftime("%Y-%m-%d %H:%M:%S"),
        workloads=[],
    )
    if a.resume and a.out and os.path.exists(a.out):
        with open(a.out) as f:
            old = json.load(f)
        same = all(
            old["sides"].get(s.label, {}).get(k) == s.hello.get(k)
            for s in sides
            for k in ("bindsnet", "commit", "torch", "cuda")
        )
        if not same:
            sys.exit(f"STOP: {a.out} was measured with other sides; not resuming")
        old.setdefault("resumed", []).append(
            dict(
                at=time.strftime("%F %T"),
                **{s.label: s.hello.get("host") for s in sides},
            )
        )
        results = old
        done = {r["workload"]["name"] for r in results["workloads"]}
        todo = [w for w in todo if w["name"] not in done]
        print(f"resuming: {len(done)} workloads kept, {len(todo)} to go", flush=True)
    lock = open(a.lock, "a") if a.lock else None
    for i, w in enumerate(todo):
        if lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
        rec = dict(workload=w, load_before=os.getloadavg()[0])
        for s in sides:
            rec[s.label] = dict(times=[], gpu_peak_mib=None, error=None)
        # Steps per timed run: from a short probe on the first side that works.
        steps = a.steps
        for s in sides:
            probe = s.time(w, 10)
            if "error" in probe:
                rec[s.label]["error"] = probe["error"]
                continue
            steps = int(min(a.steps, max(10, a.run_seconds / probe["time"])))
            break
        rec["steps"] = steps
        for r in range(a.rounds):
            order = sides if r % 2 == 0 else sides[::-1]
            for s in order:
                if rec[s.label]["error"]:
                    continue
                reply = s.time(w, steps)
                if "error" in reply:
                    rec[s.label]["error"] = reply["error"]
                else:
                    rec[s.label]["times"].append(reply["time"])
                    rec[s.label]["gpu_peak_mib"] = reply["gpu_peak_mib"]
        if a.memory:
            for s in sides:
                rec[s.label]["cpu"] = s.memory(w, steps)
        rec["load_after"] = os.getloadavg()[0]
        if lock:
            fcntl.flock(lock, fcntl.LOCK_UN)
        line = f"[{i + 1}/{len(todo)}] {w['name']:<45s}"
        for s in sides:
            d = rec[s.label]
            if d["error"]:
                line += f"  {s.label}: {d['error'][:60]}"
                continue
            d["median"] = statistics.median(d["times"])
            line += f"  {s.label} {d['median'] * 1e3:8.3f} ms/step"
        if len(sides) == 2 and all("median" in rec[s.label] for s in sides):
            rec["ratio_B_over_A"] = rec["B"]["median"] / rec["A"]["median"]
            line += f"  B/A {rec['ratio_B_over_A']:.3f}"
        print(line + f"  load {rec['load_before']:.0f}", flush=True)
        rec["host"] = sides[0].hello.get("host")
        results["workloads"].append(rec)
        if a.out:  # written after every workload, so a stop keeps what was measured
            save_atomic(results, a.out)
    if a.memory:
        for s in sides:
            results["sides"][s.label]["rss_import_only_mib"] = s.memory(None, 0)
    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if a.out:
        save_atomic(results, a.out)
    for s in sides:
        s.close()


def save_atomic(obj, path):
    """Write JSON so that a kill at any moment leaves the old or the new file."""
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    d = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


if __name__ == "__main__":
    main()
