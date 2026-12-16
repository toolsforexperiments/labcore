# Protocols

A **protocol** is a tree of operations and (optional) conditions executed
in sequence. The simplest shape is one root branch with a flat list of
operations — that is what most real protocols use. Branches and conditions
are there for the smaller number of cases where the flow needs to be
dynamic.

This page assumes you have read {doc}`parameters` and {doc}`operations`.

## Configuring protocols

Call {py:func}`configure_protocols <labcore.protocols.configure_protocols>` once
at the top of your script or notebook, before instantiating any
{py:class}`ProtocolBase <labcore.protocols.base.ProtocolBase>`:

```python
from labcore.protocols import configure_protocols

configure_protocols(platform="DUMMY")  # in-memory, for tests and examples
# or
configure_protocols(platform="QICK")   # real RFSoC hardware
# or
configure_protocols(platform="OPX")    # Quantum Machines OPX
```

This is the global signal that tells parameters and operations which
platform-specific getter/setter to dispatch to. Instantiating a protocol
without first calling
{py:func}`configure_protocols <labcore.protocols.configure_protocols>` raises
`ValueError("Please choose a platform")`.

You only need to call this once per process. A notebook running
exploratory operations, a script running a full protocol, and a unit test
all pick their own platform at startup and stick with it.

### Where measurement data goes

`configure_protocols` also sets how `measure()` runs and saves each
operation's sweep. Both settings are optional; leaving one out keeps its
current value.

- `data_dir` — the folder data is saved under. The default is the current
  directory.
- `runner` — the function that runs and saves a sweep. It is called as
  `runner(sweep, data_dir, name)` and must return the folder the data was
  saved to (a `Path`); that becomes the operation's `data_loc`. The
  default runs labcore's `run_and_save_sweep`.

```python
from pathlib import Path

def my_runner(sweep, data_dir, name) -> Path:
    # e.g. run on a remote server, add metadata, ...
    ...

configure_protocols(platform="QICK", runner=my_runner, data_dir="data")
```

:::{note}
Change these settings only through `configure_protocols`. Assigning to a
name you imported, e.g. `from labcore.protocols.base import DATADIR` and
then `DATADIR = "data"`, does not change what `measure()` uses.
:::

## A simple protocol — the flat case

A protocol is a class that subclasses
{py:class}`ProtocolBase <labcore.protocols.base.ProtocolBase>`, sets a
`root_branch`, and pushes operations onto it. Here is
[`QubitTuneup`](https://github.com/toolsforexperiments/CQEDToolbox/blob/main/src/cqedtoolbox/protocols/qubit_tuneup.py)
from `CQEDToolbox`, which is exactly the flat case:

```python
from pathlib import Path

from labcore.protocols.base import ProtocolBase, BranchBase
from cqedtoolbox.protocols.operations import (
    ResonatorSpectroscopy, ResonatorSpectroscopyVsGain,
    SaturationSpectroscopy, PowerRabi, PiSpectroscopy,
    ResonatorSpectroscopyAfterPi, ReadoutCalibration,
    T1Operation, T2EOperation, T2ROperation,
)


class QubitTuneup(ProtocolBase):

    def __init__(self, params, geometry, report_path: Path | None = None):
        super().__init__(report_path)

        self.root_branch = BranchBase("QubitTuneup")
        self.root_branch.extend([
            ResonatorSpectroscopy(params, geometry),
            ResonatorSpectroscopyVsGain(params, geometry),
            SaturationSpectroscopy(params),
            PowerRabi(params),
            PiSpectroscopy(params),
            ResonatorSpectroscopyAfterPi(params, geometry),
            T1Operation(params),
            T2ROperation(params),
            T2EOperation(params),
            ReadoutCalibration(params),
        ])
```

A few things worth pointing out:

- The protocol's name is `self.__class__.__name__` by default — no need to
  set it explicitly. It shows up in logs and as the title of the report.
- `params` flows down to every operation. It is the persistence handle
  the parameters proxy through (typically an `instrumentserver`
  parameter-manager proxy on real hardware; `None` on `DUMMY`). See
  {doc}`parameters`.
- `geometry` is passed only to the resonator operations, which use it to
  pick the resonator fit model. It is a `ResonatorGeometry` member or its
  name as a string: `"hanger"`, `"reflection"` or `"transmission"`.
- `BranchBase.extend([...])` adds a list of operations in one call;
  `BranchBase.append(op)` adds them one at a time. Both return the branch
  so you can chain.

To run it:

```python
qt = QubitTuneup(params=my_proxy, geometry="hanger")
qt.execute()
```

## Running and inspecting a protocol

`execute()` walks the root branch, runs each operation through its full
lifecycle, and assembles a final HTML report. Three outputs are worth
checking:

```python
qt = QubitTuneup(params=my_proxy, geometry="hanger")
qt.execute()

qt.success           # True / False / None
                     # None means execute() was not called
qt.executed_items    # list of operations and conditions that actually ran
                     # (with their report_output filled in)
```

A protocol instance runs once. To run the protocol again, create a new
instance first; calling `execute()` a second time on the same instance
raises a `FileExistsError` (see "The protocol report" below).

```python
qt = QubitTuneup(params=my_proxy, geometry="hanger")
qt.execute()  # a new run with its own report folder
```

Before any operation runs, the protocol calls `verify_all_parameters()`,
which asks every input parameter to read from its persistence backend. If
any read raises (a missing parameter, an unset value), the protocol logs
the failure and exits with `success = False` without ever calling
`measure`. Correction parameters are skipped — there is no hardware to
verify them against.

If a particular operation's `correct()` returns `FAILURE`, the protocol
stops at that operation, sets `success = False`, and assembles a report
that includes everything that ran up to the failure.

## The protocol report

At the end of `execute()`, the protocol writes a self-contained HTML
report into a new folder under `protocol_reports/` in the current directory,
named with the same standard as measurement data:

```
protocol_reports/YYYY-MM-DD/YYYY-mm-ddTHHMMSS_<ID>-<ProtocolName>/<ProtocolName>_report.html
```

`ID` is the first 8 characters of a UUID. After `execute()`,
`protocol.report_path` points to the report that was written.

To write the report to a specific file instead, pass `report_path`. This
works like the `filepath` argument of `DDH5Writer`: the given file is used
as is and no dated folder is created.

```python
qt = QubitTuneup(
    params=my_proxy, geometry="hanger", report_path=Path("./tuneup_report.html")
)
```

Reports are never overwritten. If the report file already exists,
`execute()` raises a `FileExistsError` before running any operation. In
particular, calling `execute()` twice on the same protocol instance raises,
since the first run already set `report_path`; create a new instance to run
the protocol again.

The report has a table of contents linking to one section per operation
or condition that ran, in execution order. Inside each section you will
find:

- The operation's `report_output` rendered as Markdown
- Any figures the operation appended to its `figure_paths`, embedded
  inline as base64 data URIs (so the file stands on its own and is
  emailable)
- The check-results table the default `correct()` writes on every attempt
- Any "*old → new*" lines from registered success updates
- "ATTEMPT N" headers when an operation retried

```{image} ../../_static/protocols/qubit_tuneup_report.png
:alt: A QubitTuneup protocol report
:align: center
```

## Super-operations: a retry boundary around several operations

A
{py:class}`SuperOperationBase <labcore.protocols.base.SuperOperationBase>`
is a composite operation: a sequence of several operations that the
protocol treats as a single unit. The whole group shares one retry
boundary — if any sub-operation fails, the *super*-operation is what
retries, not the individual sub-operation.

```python
from labcore.protocols import SuperOperationBase

class CalibrationSuite(SuperOperationBase):
    def __init__(self, params):
        super().__init__()
        self.operations = [
            ResonatorSpectroscopy(params),
            PowerRabi(params),
            PiSpectroscopy(params),
        ]

    def evaluate(self) -> EvaluateResult:
        # called after all sub-operations have run
        # decide whether the calibration as a whole was good enough
        ...
```

A super-operation participates in a protocol the same way a regular
operation does — push it onto a branch alongside individual operations:

```python
self.root_branch.extend([
    CalibrationSuite(params),
    T1Operation(params),
])
```

Two things to keep in mind:

- A super-operation does **not** have its own `measure` / `load_data` /
  `analyze`. The sub-operations handle their own measurements; the super
  only sees the aggregate when its `evaluate` and `correct` run.
- Conditions are not allowed inside a super-operation. Use a regular
  branch if you need branching at that level.

A super-operation's `sweep` property returns its sub-operations' sweeps
appended in order, so you can run or nest the whole group as one sweep
(see {doc}`operations`).

The dummy package ships
[`DummySuperOperation`](https://github.com/toolsforexperiments/labcore/blob/main/src/labcore/testing/protocol_dummy/dummy_protocol.py)
as a runnable reference.

## Branches and conditions

For most protocols the root branch with `extend([...])` is all you need.
Branches become useful when you need conditional routing — different
sequences of operations depending on something measured earlier in the
run.

A {py:class}`Condition <labcore.protocols.base.Condition>` is a node in
the branch tree that evaluates a callable at runtime and routes execution
into one of two branches:

```python
from labcore.protocols.base import Condition, BranchBase

high_snr_branch = BranchBase("HighSNR")
high_snr_branch.append(PiSpectroscopy(params))

low_snr_branch = BranchBase("LowSNR")
low_snr_branch.append(PowerRabi(params))
low_snr_branch.append(PiSpectroscopy(params))

snr_check = Condition(
    condition=lambda: my_snr_param() > 5.0,
    true_branch=high_snr_branch,
    false_branch=low_snr_branch,
    name="SNR Check",
)

self.root_branch.extend([
    ResonatorSpectroscopy(params),
    snr_check,
])
```

When the protocol reaches `snr_check`, it calls the lambda, picks one of
the two branches, and walks into it. The unchosen branch is *not*
executed but is still validated by `verify_all_parameters` at startup —
parameter problems in either branch surface before the run begins.

The chosen branch's name and the condition outcome show up in the report
as their own section, so it is easy to see which path was taken.

## Where to read next

- {mod}`labcore.testing.protocol_dummy` is a runnable catalogue of small
  example operations and the `DummySuperOperation` protocol.
- [`CQEDToolbox/protocols/`](https://github.com/toolsforexperiments/CQEDToolbox/tree/main/src/cqedtoolbox/protocols)
  is the largest real-world toolbox built on labcore. It is currently
  undocumented but is a good source for full-shape parameter and
  operation examples.
