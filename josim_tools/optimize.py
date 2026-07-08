""" Optimization routines and containers """

import math
from typing import Any, List, Optional, Tuple, Dict
from multiprocessing import cpu_count

import attr
import numpy as np
np.seterr(divide='ignore', invalid='ignore')
from scipy.optimize import differential_evolution, OptimizeResult
from scipy.spatial.distance import cdist as scipy_cdist

from .configuration import (
    VerifyConfiguration,
    MarginAnalysisConfiguration,
    OptimizeConfiguration,
    OptimizerParameterConfiguration,
)
from .analysis import MarginAnalysis, print_margin_analysis_result, find_critical_margins


# ---------------------------------------------------------------------------
# qCS-style design centering (aether_sims fork, clean-room re-implementation)
# ---------------------------------------------------------------------------

def qcs_score(
    margins: Dict[str, Tuple[float, float]],
    asymmetry_weight: float = 0.25,
) -> float:
    """The qCS-style critical-margin score of a margin-analysis result.

    ``margins`` maps each parameter to its failure-boundary multipliers
    ``(lo, hi)`` around the current nominal (``lo < 1 < hi``, the format
    returned by :meth:`MarginAnalysis.analyse`).  For each parameter the
    one-sided relative margins are ``u = hi - 1`` and ``l = 1 - lo`` and the
    per-parameter score is::

        s_p = sqrt(u * l) - asymmetry_weight * abs(u - l)

    the geometric mean of the two sides minus an asymmetry penalty.  The
    overall score is ``min_p s_p`` (critical-margin style).  The TODO spec
    pins the *form* of this objective but not the weight; ``0.25`` is this
    implementation's default.

    Degenerate intervals (``u`` or ``l`` <= 0) contribute a zero geometric
    term (the asymmetry penalty still applies), so a parameter sitting on a
    failure boundary scores <= 0.
    """
    if not margins:
        raise ValueError("qcs_score requires at least one parameter margin")
    score = float("inf")
    for lo, hi in margins.values():
        upper = hi - 1.0
        lower = 1.0 - lo
        geometric = math.sqrt(max(upper, 0.0) * max(lower, 0.0))
        s_p = geometric - asymmetry_weight * abs(upper - lower)
        if s_p < score:
            score = s_p
    return score


def geometric_recenter(
    nominals: Dict[str, float],
    margins: Dict[str, Tuple[float, float]],
) -> Dict[str, float]:
    """Re-centred nominals: the geometric midpoint of each working interval.

    In multiplier space the circuit works on ``[lo, hi]`` around the current
    nominal, so the re-centring update is::

        new_nominal = old_nominal * sqrt(lo * hi)

    which is the midpoint of ``[ln lo, ln hi]`` in log-multiplier space.
    """
    out: Dict[str, float] = {}
    for key, nominal in nominals.items():
        lo, hi = margins[key]
        out[key] = nominal * math.sqrt(lo * hi)
    return out


def _log_distance(point: Dict[str, float], origin: Dict[str, float]) -> float:
    """Euclidean distance in log-multiplier space from ``origin``."""
    return math.sqrt(
        sum(math.log(point[key] / origin[key]) ** 2 for key in origin)
    )


@attr.s(auto_attribs=True, frozen=True, slots=True)
class CenteringResult:
    """ The result of a design-centering run """

    nominals: Dict[str, float]
    multipliers: Dict[str, float]
    rounds: List[Dict[str, Any]]
    score_before: float
    score_after: float
    converged: bool


class DesignCenteringOptimizer:
    """qCS-style design centering on top of :class:`MarginAnalysis`.

    Clean-room re-implementation of the qCS design-centering methodology (no
    qCS code available): each round runs a margin scan around the current
    nominals, scores it with :func:`qcs_score`, and proposes the geometric
    midpoint of every parameter's working interval
    (:func:`geometric_recenter`).  A round is accepted only if the score does
    not decrease; when the candidate and current scores tie within ``1e-3``
    the point closer (in log-multiplier space) to the *original* starting
    nominals wins (the Euclidean tie-break).

    Termination (``converged`` flag):

    * the largest per-parameter update satisfies
      ``max_p |ln(sqrt(lo_p * hi_p))| < converge``  -> ``converged=True``;
    * a candidate is rejected on score (the current point is the fixed point
      of the deterministic accept rule at the scan resolution -- no further
      move exists)  -> ``converged=True``;
    * the candidate fails verification outright (the geometric update jumped
      outside the working region, usually a sign of mis-set scan caps), or
      ``max_rounds`` is exhausted while still accepting moves
      -> ``converged=False``.

    Parameters
    ----------
    verify_config, margin_config
        Passed through to :class:`MarginAnalysis` for the scans.
    parameters
        Maps parameter name to its starting nominal value.
    asymmetry_weight
        Penalty weight in :func:`qcs_score` (the TODO spec pins the objective
        form but not the weight; default 0.25).
    converge
        Convergence threshold on ``max_p |ln(update multiplier)|``.
    max_rounds
        Maximum number of re-centring rounds.
    num_threads
        Threads for the margin scans.  Forced to 1 when a custom ``verifier``
        is injected (multiprocessing workers would silently rebuild a plain
        Verifier from ``verify_config``).
    verifier
        Optional injected verifier (e.g. :class:`~josim_tools.verify.
        ThermalVerifier`) used for both the margin scans and the candidate
        pre-checks; default builds the plain spec-file ``Verifier``.
    """

    def __init__(
        self,
        verify_config: VerifyConfiguration,
        margin_config: MarginAnalysisConfiguration,
        parameters: Dict[str, float],
        *,
        asymmetry_weight: float = 0.25,
        converge: float = 0.01,
        max_rounds: int = 6,
        num_threads: int = 1,
        verifier=None,
    ):
        assert max_rounds >= 1
        assert num_threads >= 1

        self.parameters_ = dict(parameters)
        self.asymmetry_weight_ = asymmetry_weight
        self.converge_ = converge
        self.max_rounds_ = max_rounds
        self.num_threads_ = num_threads if verifier is None else 1
        self.margin_analysis_ = MarginAnalysis(
            verify_config, margin_config, verifier=verifier
        )

    # Tolerance below which two scores count as a tie (see class docstring).
    tie_tolerance = 1e-3

    def _analyse(self, nominals: Dict[str, float]) -> Dict[str, Tuple[float, float]]:
        return self.margin_analysis_.analyse(nominals, self.num_threads_)

    def center(self) -> CenteringResult:
        """ Run the design-centering loop and return the re-centred nominals """

        original = dict(self.parameters_)
        current = dict(self.parameters_)

        current_margins = self._analyse(current)
        current_score = qcs_score(current_margins, self.asymmetry_weight_)
        score_before = current_score

        rounds: List[Dict[str, Any]] = [{
            "nominals": dict(current),
            "margins": dict(current_margins),
            "score": current_score,
            "accepted": True,
        }]

        converged = False

        for _ in range(self.max_rounds_):
            update = {
                key: math.sqrt(lo * hi)
                for key, (lo, hi) in current_margins.items()
            }
            max_log_update = max(abs(math.log(m)) for m in update.values())
            if max_log_update < self.converge_:
                converged = True
                break

            candidate = {
                key: value * update[key] for key, value in current.items()
            }

            # The margin scan asserts a valid starting point; pre-check so a
            # bad candidate is rejected instead of raising.
            if not self.margin_analysis_.verifier_.verify(candidate):
                rounds.append({
                    "nominals": candidate,
                    "margins": None,
                    "score": None,
                    "accepted": False,
                })
                break

            candidate_margins = self._analyse(candidate)
            candidate_score = qcs_score(candidate_margins, self.asymmetry_weight_)

            # Accept only if the score does not decrease; within the tie
            # tolerance the point closer to the original nominals (Euclidean
            # distance in log-multiplier space) wins.
            if candidate_score < current_score:
                accepted = False
            elif candidate_score - current_score <= self.tie_tolerance:
                accepted = (
                    _log_distance(candidate, original)
                    < _log_distance(current, original)
                )
            else:
                accepted = True

            rounds.append({
                "nominals": dict(candidate),
                "margins": dict(candidate_margins),
                "score": candidate_score,
                "accepted": accepted,
            })

            if not accepted:
                # Deterministic fixed point of the accept rule: re-running
                # would propose (and reject) the same candidate again.
                converged = True
                break

            current = candidate
            current_margins = candidate_margins
            current_score = candidate_score

        multipliers = {
            key: current[key] / original[key] for key in original
        }

        return CenteringResult(
            nominals=current,
            multipliers=multipliers,
            rounds=rounds,
            score_before=score_before,
            score_after=current_score,
            converged=converged,
        )


class NumpyVectorArray:
    """ Dynamic array of numpy arrays """

    # data.shape == (num_arrays_in_vector, array_size)
    data_: np.ndarray

    size_: int

    def __init__(self, array_size: int, default_allocation: int = 4):
        assert default_allocation >= 0
        self.size_ = 0
        self.data_ = np.empty((default_allocation, array_size))

    def append(self, array: np.ndarray) -> None:
        """ Append the array to the vector """

        size = self.size()
        capacity = self.capacity()

        new_size = size + 1

        if new_size > capacity:
            if capacity == 0:
                new_capacity = 1
            else:
                new_capacity = capacity * 2

            new_data = np.empty((new_capacity, self.array_size()))
            new_data[:size] = self.view()
            self.data_ = new_data

        self.data_[size] = array
        self.size_ += 1

    def append_list(self, list_of_arrays: List[np.ndarray]) -> None:
        """ Append all items in array to the vector """
        for array in list_of_arrays:
            self.append(array)

    def size(self) -> int:
        """ Returns the number of arrays in the vector """
        out = self.size_
        assert out >= 0
        return out

    def capacity(self) -> int:
        """ Returns the capacity of vector """
        return self.data_.shape[0]

    def array_size(self) -> int:
        """ Returns the array size of the vector """
        return self.data_.shape[1]

    def view(self) -> np.ndarray:
        """ Returns a view of the data """
        out = self.data_[: self.size(), :]
        out.flags.writeable = False
        return out


class OptimizeState:
    """ State required during optimization """

    guessed_points_: NumpyVectorArray
    points_of_failure_: NumpyVectorArray

    def __init__(self, num_parameters: int):
        self.guessed_points_ = NumpyVectorArray(num_parameters)
        self.points_of_failure_ = NumpyVectorArray(num_parameters)

    def add_guess(self, guessed_point: np.ndarray) -> None:
        """ Add a guess """
        self.guessed_points_.append(guessed_point)

    def add_point_of_failure(self, point_of_failure: np.ndarray) -> None:
        """ Add a point of failure """
        self.points_of_failure_.append(point_of_failure)

    def add_points_of_failure(self, points_of_failure: List[np.ndarray]) -> None:
        """ Add multiple points of failure """
        self.points_of_failure_.append_list(points_of_failure)

    def guessed_points(self) -> np.ndarray:
        """ Returns a view to the guessed points """
        return self.guessed_points_.view()

    def points_of_failure(self) -> np.ndarray:
        """ Returns a view to the points of failure """
        return self.points_of_failure_.view()


class OptimizerParameter:
    """ Optimizer parameter """

    minimum_: Optional[float]
    maximum_: Optional[float]

    adjustable_: bool
    testable_: bool

    def __init__(
        self,
        minimum: Optional[float] = None,
        maximum: Optional[float] = None,
        adjustable: bool = True,
        testable: bool = True,
    ):

        assert adjustable or testable

        if minimum is not None:
            assert minimum >= 0

        self.minimum_ = minimum
        self.maximum_ = maximum
        self.adjustable_ = adjustable
        self.testable_ = testable

    @property
    def minimum(self) -> float:
        """ Returns the parameter minimum """
        if self.minimum_ is None:
            return 0

        return self.minimum_

    @property
    def maximum(self) -> float:
        """ Returns the parameter maximum """
        if self.maximum_ is None:
            return float("inf")

        return self.maximum_

    @property
    def adjustable(self) -> bool:
        """ Returns wether the parameter is adjustable """
        return self.adjustable_

    @property
    def testable(self) -> bool:
        """ Returns wether the parameter is testable """
        return self.testable_

    def adjust_boundaries(self, boundaries: Tuple[float, float]) -> Tuple[float, float]:
        """ Adjusts the boundaries to account for min and max """
        assert self.adjustable_
        assert boundaries[0] < boundaries[1]
        assert boundaries[0] < self.maximum
        assert boundaries[1] > self.minimum

        lower = max(boundaries[0], self.minimum)
        upper = min(boundaries[1], self.maximum)

        return (lower, upper)


class Optimizer:
    """ Class that handles the optimization """

    parameters_: Dict[str, OptimizerParameter]

    state_: OptimizeState

    converge_: float
    search_radius_: float
    max_iterations_: int

    margin_analysis_: MarginAnalysis
    num_parameters_: int
    num_margin_threads_: int
    orig_margin_: float = 0.0
    opt_margin_: float = 0.0

    verbose = False
    verbose_ = False
    debug_ = False

    keys_: List[str]
    ones_: np.ndarray
    config: OptimizeConfiguration

    def __init__(
        self,
        verify_config: VerifyConfiguration,
        margin_config: MarginAnalysisConfiguration,
        optimize_config: OptimizeConfiguration,
        optimize_parameters: Dict[str, OptimizerParameterConfiguration],
        verbose
    ):
        self.margin_analysis_ = MarginAnalysis(verify_config, margin_config)

        self.converge_ = optimize_config.converge
        self.search_radius_ = optimize_config.search_radius
        self.max_iterations_ = optimize_config.max_iterations
        self.config = optimize_config

        self.parameters_ = {}
        for key, item in optimize_parameters.items():
            self.parameters_[key] = OptimizerParameter(item.min, item.max)

        self.keys_ = list(optimize_parameters.keys())

        self.num_margin_threads_ = min(2 * self.num_parameters(), cpu_count())

        self.state_ = OptimizeState(self.num_parameters())
        self.ones_ = np.ones((1, self.num_parameters()))
        self.verbose = verbose

    def num_parameters(self) -> int:
        """ Returns the number of parameters """
        return len(self.parameters_)

    def _analyze_point(self, point: Dict[str, float]) -> None:
        """ Analyze the point and update state """

        if self.verbose:
            print("Analyzing point")

        keys = self.keys_
        data = np.empty((self.num_parameters()), float)

        for index, key in enumerate(keys):
            data[index] = point[key]

        if self.verbose:
            print("  Adding point to list of guesses")
        self.state_.add_guess(data)

        if self.verbose:
            print("  Doing margin analysis of point:")
            print()
        
        margin_output = self.margin_analysis_.analyse(point, self.num_margin_threads_)
        if self.verbose:
            print_margin_analysis_result(margin_output)
        else:
            margin_params, margin = find_critical_margins(margin_output)
            if (self.orig_margin_ == 0.0):
                self.orig_margin_ = margin
                self.opt_margin_ = margin
            elif margin > self.opt_margin_:
                self.opt_margin_ = margin

        max_search = self.margin_analysis_.max_search
        min_search = self.margin_analysis_.min_search

        if self.verbose:
            print()
            print("  Adding all margin boundaries to points of failure")
        for index, key in enumerate(keys):
            initial = data[index]

            min_margin, max_margin = margin_output[key]

            if not np.isclose(min_margin, min_search):
                data[index] = initial * min_margin
                self.state_.add_point_of_failure(data)

            if not np.isclose(max_margin, max_search):
                data[index] = initial * max_margin
                self.state_.add_point_of_failure(data)

            data[index] = initial

        if self.verbose:
            print("  Finished analyzing point")

    def _get_guess_boundaries(
        self, current_best_point: np.ndarray
    ) -> List[Tuple[float, float]]:

        boundaries: List[Tuple[float, float]] = []

        for index, key in enumerate(self.keys_):
            xi = float(current_best_point[index])
            min_boundary = (1 - self.search_radius_) * xi
            max_boundary = (1 + self.search_radius_) * xi

            boundary = (min_boundary, max_boundary)

            boundary = self.parameters_[key].adjust_boundaries(boundary)

            boundaries.append(boundary)

        if self.debug_:
            print("  Debug: Boundaries:")
            for index, key in enumerate(self.keys_):
                print("    {}: {}".format(key, boundaries[index]))

        return boundaries

    def _score(self, x_array: np.ndarray) -> np.ndarray:
        if len(x_array.shape) == 1:
            x_array = x_array.reshape((1, -1))

        num = x_array.shape[0]
        out = np.empty((num), dtype=float)

        for i in range(num):
            x = x_array[i]
            assert x.shape == (self.num_parameters(),)

            samples = self.state_.points_of_failure() / x[np.newaxis, :]
            distances = scipy_cdist(self.ones_, samples)
            out[i] = float(np.min(distances))

        return out * 100

    def _cost(self, x_array: np.ndarray) -> np.ndarray:
        return -self._score(x_array)

    def _best_point(self) -> np.ndarray:
        guessed_points = self.state_.guessed_points()
        scores = self._score(guessed_points)
        max_index = np.argmax(scores)
        best_point = guessed_points[max_index]
        return best_point

    def _next_guess(self, current_best_point: np.ndarray) -> np.ndarray:
        if self.verbose:
            print("Determining next guess")

        if self.verbose:
            print("  Computing guess boundaries")
        guess_boundaries = self._get_guess_boundaries(current_best_point)

        if self.verbose:
            print("  Starting differential evolution routine", flush=True)
        # result: OptimizeResult = differential_evolution(
        #     self._score, guess_boundaries, workers=-1
        # )
        result: OptimizeResult = differential_evolution(
            self._cost, guess_boundaries, workers=1, popsize=25, maxiter=10000
        )

        if self.verbose_:
            print("  Verbose: Differential evolution completed")
            print("    number of function evaluations: {}".format(result.nfev))
            print("    number of iterations: {}".format(result.nit))

        if not result.success:
            print()
            print("ERROR: unable to determine next guess with differential evolution")
            print("  message: {}".format(result.message))
            exit(-1)

        next_guess = result.x

        if self.verbose:
            print("  Next guess found")
            print("    value = {}".format(next_guess))
            print("    estimated score = {}".format(float(self._score(next_guess))))
            print(flush=True)

        return next_guess

    def _array_to_dict(self, array: np.ndarray) -> Dict[str, float]:
        out: Dict[str, float] = {}

        for index, key in enumerate(self.keys_):
            out[key] = array[index]

        return out

    def _dict_to_array(self, parameters: Dict[str, float]) -> np.ndarray:
        out: List[float] = []

        for key in self.keys_:
            out.append(parameters[key])

        return np.array(out)

    def optimize(self, x0: Dict[str, float]) -> None:

        print("Starting value optimization")
        self._analyze_point(x0)
        best_point = self._dict_to_array(x0)
        iteration = 1

        UP = "\x1B[3A"
        CLR = "\x1B[0K"
        if not self.verbose:
            print(f"Progress: {iteration}/{self.max_iterations_}{CLR}\n\n")
        # Iterate
        while iteration < self.max_iterations_:
            if self.verbose:
                print("Starting iteration {}".format(iteration), flush=True)
            iteration += 1

            best_point = self._best_point()
            best_score = float(self._score(best_point))

            if self.verbose:
                print("Current best:")
                print("  point: {}".format(best_point))
                print("  score: {}".format(best_score), flush=True)
            else:
                print("{0}Iteration: {1}/{2}{3}\nOriginal Critical Margin: {4:>4.1f}%{3}\nOptimized Critical Margin: {5:>4.1f}%".format(
                    UP, iteration, self.max_iterations_, CLR, self.orig_margin_ * 100, self.opt_margin_ * 100
                ))

            output_file = self.config.output
            if output_file is not None:
                if self.verbose:
                    print("Writing current best point to file")
                self.margin_analysis_.verifier_.simulator_.write_file_with_updated_parameters(
                    output_file + ".current", best_point
                )

            next_guess = self._next_guess(best_point)
            estimated_score = float(self._score(next_guess))

            if self.verbose:
                print("Verifying next guess", flush=True)
            next_guess_dict = self._array_to_dict(next_guess)
            valid: bool = self.margin_analysis_.verifier_.verify(next_guess_dict)

            if not valid:
                if self.verbose:
                    print("Adding invalid guess to known points of failure")
                self.state_.add_point_of_failure(next_guess)
                if self.verbose:
                    print("Skipping analysis of invalid point")
                continue

            self._analyze_point(next_guess_dict)

            actual_score = float(self._score(next_guess))
            estimation_error = estimated_score - actual_score

            if self.verbose:
                print("Guess score estimation error: {}".format(estimation_error))

            if estimation_error < self.converge_:
                print("Convergence reached")
                break

            if self.config.target_margin is not None:
                if self.opt_margin_ >= self.config.target_margin:
                    print("Target Margin reached")
                    break

        if iteration >= self.max_iterations_:
            print("Reached maximum number of iterations")

        optimized_point = self._best_point()
        optimized_score = float(self._score(optimized_point))

        print("Optimized:")
        print("  point: {}".format(optimized_point))
        print("  score: {}".format(optimized_score))

        return optimized_point
