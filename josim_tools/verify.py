""" Verify if a circuit works """

import math
import os
import re
import tempfile
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import attr

from .formats import SpecFile
from .configuration import VerifyConfiguration

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .simulation import CircuitSimulator, CircuitSimulatorOuput

# NOTE (aether_sims fork): ``.simulation`` imports pyjosim at module scope, so
# it is imported lazily inside the classes below.  This keeps the pure helpers
# in this module (``thermalize_netlist``, ``rc_thermal_update``, ``qcs_score``
# consumers in optimize.py, ...) importable on machines that never built the
# C++ extension.


@attr.s(auto_attribs=True, frozen=True, slots=True)
class VerifierResult:
    """ The result of a verification with optional additional information

    The three trailing fields are optional thermal telemetry populated only by
    :class:`ThermalVerifier` (aether_sims fork); they default to ``None`` so
    existing callers and positional construction are unaffected.
    """

    succeed: bool
    failure_time: Optional[float] = None
    failure_point: Optional[List[int]] = None
    max_delta_t: Optional[Dict[str, float]] = None
    min_ic_ratio: Optional[Dict[str, float]] = None
    energy: Optional[Dict[str, float]] = None

    def __bool__(self) -> bool:
        """ Transforms the value into a boolean """
        return self.succeed


class Verifier:
    """ Verify that a circuit works given a spec file """

    simulator_: "CircuitSimulator"
    spec_file_: SpecFile
    threshold_: float

    def __init__(self, configuration: VerifyConfiguration):
        assert configuration.method == "spec_file"

        from .simulation import CircuitSimulator, PlotParameter

        self.simulator_ = CircuitSimulator(
            configuration.circuit_path, [])
        self.spec_file_ = SpecFile(configuration.file_path)
        self.threshold_ = configuration.threshold

        # Set traces to be in the right order
        names: List[str] = self.spec_file_.names()
        plot_parameters = [PlotParameter(name) for name in names]
        self.simulator_.change_traces(plot_parameters)

    def _simulate(self, params: Dict[str, float]) -> "CircuitSimulatorOuput":
        parameters: List[str] = []
        values: List[float] = []

        for key, value in params.items():
            parameters.append(key)
            values.append(value)

        self.simulator_.change_parameters(parameters)
        return self.simulator_.simulate(values)

    def verify(self, params: Optional[Dict[str, float]] = None) -> VerifierResult:
        """ Verify if the set of parameters works """

        # Manage default parameters
        if params is None:
            params = {}

        # Simulate
        output = self._simulate(params)

        time_steps = np.array(self.spec_file_.time())
        phase_flips = np.array(self.spec_file_.data())

        # Calibration
        calibration_phase_flips = np.array(phase_flips[0])
        calibration_samples = np.array(output.sample(time_steps[0]))

        num_steps = time_steps.shape[0]

        for index in range(1, num_steps):
            time_step = time_steps[index]

            samples = np.array(output.sample(float(time_step)))

            phase_flips_sampled = (samples - calibration_samples) / (2 * np.pi)
            phase_flips_compare = phase_flips[index] - calibration_phase_flips

            difference = np.abs(phase_flips_sampled - phase_flips_compare)

            comparisons = difference > self.threshold_

            if np.any(comparisons):
                return VerifierResult(
                    False, float(time_step), list(np.where(comparisons)[0])
                )

        return VerifierResult(True)

    def plot(self, params: Optional[Dict[str, float]] = None) -> None:
        """ Plot the results and times the circuit is being checked """

        # Manage default parameters
        if params is None:
            params = {}

        output = self._simulate(params)

        # Lazy import: keep plotting (and its matplotlib dependency) out of the
        # import path so ``verify`` / ``analysis`` can be used headless.
        import matplotlib.pyplot as plt

        plt.figure()

        # Plot vertical lines
        for sample_time in self.spec_file_.time():
            plt.axvline(float(sample_time))

        # Plot traces
        time_steps = output.time_steps
        for trace in output.traces:
            plt.plot(time_steps, trace.get_data(), label=trace.name)

        # Finish plot
        plt.legend()
        plt.show()


# ---------------------------------------------------------------------------
# Thermal-aware verification (aether_sims fork, spec P5 thermal verify)
# ---------------------------------------------------------------------------

# JoSIM engineering-notation suffixes (Misc::modifier).  ``std::stod`` first
# consumes the number (including any exponent), then the first character of
# the remainder selects the multiplier; anything else (units like "A", "ohm",
# "V") is ignored.
_ENG_SUFFIX = {
    "X": 1e6, "U": 1e-6, "N": 1e-9, "P": 1e-12, "F": 1e-15,
    "K": 1e3, "G": 1e9, "T": 1e12,
}

_NUMBER_RE = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(.*)$")


def parse_engineering(value: str) -> float:
    """Parse a JoSIM numeric literal (e.g. ``0.1mA``, ``100u``, ``2.5e-4``).

    Mirrors JoSIM's ``Misc::modifier``: the leading number is parsed as a
    float, then the first character of the remaining suffix selects a
    multiplier (``MEG``/``X`` = 1e6, ``M`` = 1e-3, ``U`` = 1e-6, ...); trailing
    unit letters ("A", "ohm", "V") are ignored.
    """
    match = _NUMBER_RE.match(value)
    if not match:
        raise ValueError(f"cannot parse numeric literal: {value!r}")
    number = float(match.group(1))
    suffix = match.group(2).strip().upper()
    if not suffix:
        return number
    if suffix.startswith("MEG"):
        return number * 1e6
    if suffix[0] == "M":
        return number * 1e-3
    return number * _ENG_SUFFIX.get(suffix[0], 1.0)


# ``.model <name> jj(<params>)`` (parenthesised) or ``.model <name> jj <params>``.
_JJ_MODEL_RE = re.compile(
    r"^(?P<head>\s*\.model\s+\S+\s+)(?P<type>jj)\b\s*"
    r"(?:\(\s*(?P<parbody>.*?)\s*\)|(?P<body>.*?))\s*$",
    re.IGNORECASE,
)


def thermalize_netlist(
    text: str,
    *,
    tc: float,
    t_bath: float,
    ictemp: Optional[str] = "weaklink",
    n: float = 1.5,
    pin_ic_at_bath: bool = True,
) -> str:
    """Rewrite every jj ``.model`` line for temperature-dependent operation.

    Adds (or overrides) ``tc=<tc>``, ``t=<t_bath>`` and, when ``ictemp`` is
    ``"weaklink"``, ``ictemp=weaklink`` and ``n=<n>`` so the forked JoSIM
    engine applies ``Ic(T) = ic0 * (1 - T/Tc)**n``.  With ``ictemp=None`` the
    engine's default BCS temperature dependence is used (in this fork BCS
    keeps Ic constant and only varies Rn with the gap).

    When ``pin_ic_at_bath`` is true and the law is ``weaklink``, the model
    ``icrit`` is rescaled to ``icrit / (1 - t_bath/tc)**n`` so the *effective*
    critical current at the bath temperature equals the original ``icrit`` --
    i.e. thermalizing a working netlist leaves its bath-temperature behaviour
    unchanged.  (No scaling is needed for BCS since Ic is T-independent there.)

    Handles case-insensitive ``.model`` lines and both ``icrit=`` and ``ic=``
    spellings; non-jj models are left untouched.  Determinism note: JoSIM only
    injects Johnson (thermal) noise when a *device line* carries ``TEMP=`` or
    a global ``.TEMP`` control exists -- model-level ``t=``/``tc=`` set here
    never create a noise source, so thermalized runs stay deterministic.
    """
    if t_bath >= tc:
        raise ValueError(f"t_bath ({t_bath}) must be below tc ({tc})")

    law = ictemp.lower() if ictemp is not None else None
    lines_out: List[str] = []
    for line in text.splitlines():
        match = _JJ_MODEL_RE.match(line)
        if match is None:
            lines_out.append(line)
            continue
        body = match.group("parbody")
        if body is None:
            body = match.group("body") or ""
        # Tokenize "key=value" pairs (comma and/or whitespace separated).
        tokens = [tok for tok in re.split(r"[\s,]+", body.strip()) if tok]
        pairs: List[List[str]] = []
        for tok in tokens:
            key, _, val = tok.partition("=")
            pairs.append([key, val])

        def set_param(key: str, value: str) -> None:
            for pair in pairs:
                if pair[0].upper() == key.upper():
                    pair[1] = value
                    return
            pairs.append([key, value])

        if pin_ic_at_bath and law == "weaklink":
            for pair in pairs:
                if pair[0].upper() in ("ICRIT", "IC"):
                    ic = parse_engineering(pair[1])
                    ic0 = ic / (1.0 - t_bath / tc) ** n
                    pair[1] = f"{ic0:.15g}"

        set_param("tc", f"{tc:.15g}")
        set_param("t", f"{t_bath:.15g}")
        if law == "weaklink":
            set_param("ictemp", "weaklink")
            set_param("n", f"{n:.15g}")

        new_body = ", ".join(f"{k}={v}" for k, v in pairs)
        lines_out.append(f"{match.group('head')}{match.group('type')}({new_body})")
    return "\n".join(lines_out) + ("\n" if text.endswith("\n") else "")


def rc_thermal_update(
    temperature: float,
    power: float,
    dt: float,
    *,
    t_bath: float,
    c_th: float,
    g_th: float,
) -> float:
    """One exact-exponential step of the lumped junction RC node.

    Integrates ``c_th * dT/dt = P - g_th * (T - t_bath)`` over ``dt`` with the
    dissipated power ``P`` held constant, which has the closed form::

        T(t+dt) = T_inf + (T(t) - T_inf) * exp(-g_th * dt / c_th)
        T_inf   = t_bath + P / g_th

    Exact for constant ``P``, unconditionally stable for any ``dt``.
    """
    t_inf = t_bath + power / g_th
    return t_inf + (temperature - t_inf) * math.exp(-g_th * dt / c_th)


def _enumerate_jj_labels(text: str) -> List[str]:
    """All expanded JJ device labels of a netlist (JoSIM naming).

    Mirrors JoSIM's subcircuit expansion: a junction ``B1`` inside subcircuit
    instance ``X2`` (itself inside ``X3``) gets the label ``B1|X2|X3``.  All
    labels are uppercased like JoSIM's parser.  ``+`` continuation lines are
    joined before scanning.
    """
    # Join continuation lines, drop comments/blank lines, uppercase.
    raw: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("*") or stripped.startswith(";"):
            continue
        if stripped.startswith("+") and raw:
            raw[-1] += " " + stripped[1:]
        else:
            raw.append(stripped)
    lines = [ln.upper() for ln in raw]

    # Pass 1: collect subcircuit bodies.
    subckts: Dict[str, List[List[str]]] = {}
    main: List[List[str]] = []
    current: Optional[str] = None
    for line in lines:
        tokens = line.split()
        if tokens[0] == ".SUBCKT":
            current = tokens[1]
            subckts[current] = []
            continue
        if tokens[0] == ".ENDS":
            current = None
            continue
        if tokens[0].startswith("."):
            continue
        (subckts[current] if current is not None else main).append(tokens)

    def labels_of(device_lines: List[List[str]], seen: Tuple[str, ...]) -> List[str]:
        out: List[str] = []
        for tokens in device_lines:
            first = tokens[0]
            if first.startswith("B"):
                out.append(first)
            elif first.startswith("X"):
                # The subcircuit name is whichever token names a known subckt.
                name = next((t for t in tokens[1:] if t in subckts), None)
                if name is None or name in seen:  # unknown or recursive
                    continue
                inner = labels_of(subckts[name], seen + (name,))
                out.extend(f"{lbl}|{first}" for lbl in inner)
        return out

    return labels_of(main, ())


class ThermalVerifier:
    """Spec-file verification with an electro-thermal stepped co-simulation.

    Same contract as :class:`Verifier` (same spec-file 2-pi phase-multiple
    check, same truthy :class:`VerifierResult`), but the circuit is run through
    the forked engine's stepped API with one lumped RC thermal node per JJ::

        c_th * dT/dt = P_jj - g_th * (T - t_bath)

    Every junction starts at ``t_bath``; each step its temperature is pushed
    down into the device (``set_jj_temperature``) and its dissipated power is
    pulled back up (``jj_power``) to advance the RC node (exact-exponential
    update, see :func:`rc_thermal_update`).  The junction phases named in the
    spec file are sampled per step (``jj_phase``) to reconstruct the phase
    traces the plain :class:`Verifier` reads from the batch output.

    When ``thermalize`` is true the netlist's jj models are rewritten via
    :func:`thermalize_netlist` (with Ic pinned at the bath temperature) before
    simulation; set it to false if the netlist already carries ``t=``/``tc=``.

    Determinism: model-level ``t=``/``tc=`` do *not* enable JoSIM's Johnson
    noise -- the engine only builds a NOISE source when a device line carries
    ``TEMP=`` or a global ``.TEMP`` control card is present, neither of which
    this class introduces.  Runs are therefore bit-reproducible.

    Parameter updates reuse ``CircuitSimulator.write_file_with_updated_parameters``
    (the same ``.PARAM`` substitution path the optimizer uses).
    """

    def __init__(
        self,
        configuration: VerifyConfiguration,
        *,
        t_bath: float = 77.0,
        tc: float = 90.0,
        ictemp: Optional[str] = "weaklink",
        n: float = 1.5,
        c_th: float = 1e-12,
        g_th: float = 1e-4,
        thermalize: bool = True,
        max_restarts: int = 30,
    ):
        assert configuration.method == "spec_file"

        from .simulation import CircuitSimulator

        self.configuration_ = configuration
        self.simulator_ = CircuitSimulator(configuration.circuit_path, [])
        self.spec_file_ = SpecFile(configuration.file_path)
        self.threshold_ = configuration.threshold

        self.t_bath_ = t_bath
        self.tc_ = tc
        self.ictemp_ = ictemp
        self.n_ = n
        self.c_th_ = c_th
        self.g_th_ = g_th
        self.thermalize_ = thermalize
        self.max_restarts_ = max_restarts

    def _prepared_netlist(self, params: Dict[str, float]) -> str:
        """The circuit text with updated ``.PARAM`` values, thermalized."""
        names = list(params.keys())
        values = [params[name] for name in names]
        self.simulator_.change_parameters(names)
        fd, path = tempfile.mkstemp(suffix=".cir")
        os.close(fd)
        try:
            self.simulator_.write_file_with_updated_parameters(path, values)
            with open(path, "rt") as handle:
                text = handle.read()
        finally:
            os.unlink(path)
        if self.thermalize_:
            text = thermalize_netlist(
                text, tc=self.tc_, t_bath=self.t_bath_,
                ictemp=self.ictemp_, n=self.n_,
            )
        return text

    def _build(self, pyjosim, text: str):
        """Parse ``text`` and build the stepped pipeline (Input, Matrix, Simulation)."""
        fd, path = tempfile.mkstemp(suffix=".cir")
        try:
            with os.fdopen(fd, "w") as handle:
                handle.write(text)
            inp = pyjosim.Input(pyjosim.AnalysisType.Voltage, 0, True)
            inp.parse_input(path)
            # Plots are unused on the stepped path (phases are sampled through
            # jj_phase); clearing them avoids spurious trace bookkeeping.
            inp.clear_all_plots()
            if len(inp.parameters) > 0:
                inp.parameters.parse()
            inp.parse_models()
            netlist = inp.netlist
            netlist.expand_subcircuits()
            netlist.expand_maindesign()
            inp.identify_simulation()
            matrix = pyjosim.Matrix(inp)
            simulation = pyjosim.Simulation.stepped(inp, matrix)
            return inp, matrix, simulation
        finally:
            os.unlink(path)

    def verify(self, params: Optional[Dict[str, float]] = None) -> VerifierResult:
        """ Verify if the set of parameters works (thermal-aware) """
        import pyjosim

        if params is None:
            params = {}

        text = self._prepared_netlist(params)
        inp, matrix, sim = self._build(pyjosim, text)

        jj_labels = _enumerate_jj_labels(text)
        spec_labels = [name.upper() for name in self.spec_file_.names()]

        # Sanity-check every enumerated / spec label against the engine (a
        # missing junction reads back Ic == 0).
        for label in set(jj_labels) | set(spec_labels):
            if sim.jj_ic(matrix, label) == 0.0:
                raise RuntimeError(
                    f"junction {label!r} not found in the expanded netlist"
                )

        t_bath, c_th, g_th = self.t_bath_, self.c_th_, self.g_th_

        def fresh(dt: float):
            temp = {label: t_bath for label in jj_labels}
            for label in jj_labels:
                sim.set_jj_temperature(matrix, label, t_bath)
            ic_bath = {label: sim.jj_ic(matrix, label) for label in jj_labels}
            return (
                temp,
                ic_bath,
                dict(ic_bath),                       # running min Ic
                {label: 0.0 for label in jj_labels},  # max delta-T
                {label: 0.0 for label in jj_labels},  # energy
                [],                                   # times
                {label: [] for label in spec_labels},  # phases
            )

        dt = sim.step_size()
        temp, ic_bath, min_ic, max_dt, energy, times, phases = fresh(dt)
        restarts = 0
        i = 0
        while i < sim.sim_size():
            # Push node temperatures down into the junctions.
            for label in jj_labels:
                sim.set_jj_temperature(matrix, label, temp[label])
            # Advance one electrical step; handle a D7 timestep reduction by
            # replaying from t=0 at the finer step with fresh thermal state.
            if sim.step(i, matrix):
                sim.reduce_and_restart(inp, matrix)
                restarts += 1
                if restarts > self.max_restarts_:
                    raise RuntimeError("runaway timestep reduction in ThermalVerifier")
                dt = sim.step_size()
                temp, ic_bath, min_ic, max_dt, energy, times, phases = fresh(dt)
                i = 0
                continue
            # Pull power / live Ic up and advance each junction's RC node.
            for label in jj_labels:
                live_ic = sim.jj_ic(matrix, label)
                if live_ic < min_ic[label]:
                    min_ic[label] = live_ic
                power = sim.jj_power(matrix, label)
                energy[label] += power * dt
                temp[label] = rc_thermal_update(
                    temp[label], power, dt,
                    t_bath=t_bath, c_th=c_th, g_th=g_th,
                )
                delta = temp[label] - t_bath
                if delta > max_dt[label]:
                    max_dt[label] = delta
            # Sample the spec-file junction phases for the 2-pi check.
            for label in spec_labels:
                phases[label].append(sim.jj_phase(matrix, label))
            times.append(i * dt)
            i += 1
        sim.finish()

        telemetry = dict(
            max_delta_t=max_dt,
            min_ic_ratio={
                label: (min_ic[label] / ic_bath[label]) if ic_bath[label] else 0.0
                for label in jj_labels
            },
            energy=energy,
        )

        # Exactly the Verifier.verify check: calibrate at the first spec time
        # point, then threshold the absolute difference of 2-pi phase flips
        # (the bi-directional probe assertion).
        trace_times = np.asarray(times)
        trace_data = [np.asarray(phases[label]) for label in spec_labels]

        time_steps = np.array(self.spec_file_.time())
        phase_flips = np.array(self.spec_file_.data())

        def sample(when: float) -> np.ndarray:
            return np.array(
                [np.interp(when, trace_times, data) for data in trace_data]
            )

        calibration_phase_flips = np.array(phase_flips[0])
        calibration_samples = sample(float(time_steps[0]))

        num_steps = time_steps.shape[0]

        for index in range(1, num_steps):
            time_step = time_steps[index]

            samples = sample(float(time_step))

            phase_flips_sampled = (samples - calibration_samples) / (2 * np.pi)
            phase_flips_compare = phase_flips[index] - calibration_phase_flips

            difference = np.abs(phase_flips_sampled - phase_flips_compare)

            comparisons = difference > self.threshold_

            if np.any(comparisons):
                return VerifierResult(
                    False, float(time_step), list(np.where(comparisons)[0]),
                    **telemetry,
                )

        return VerifierResult(True, **telemetry)
