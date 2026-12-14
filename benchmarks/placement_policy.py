"""Pure queue-pressure policy for the opt-in D/B benchmark only."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class PolicyProfile:
    sample_seconds: int = 1
    window_seconds: int = 10
    maximum_gap_seconds: int = 2
    pressure_samples: int = 5
    scale_up_windows: int = 3
    scale_down_windows: int = 6
    residence_seconds: int = 90
    maximum_attempts: int = 4
    add_seconds: int = 390
    remove_seconds: int = 210
    compensation_seconds: int = 30


PROFILE = PolicyProfile()


@dataclass(frozen=True)
class Observation:
    at: float
    placement: str
    members: frozenset[str]
    healthy: bool
    small_active: int | None
    small_queued: int | None
    generation: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Decision:
    at: float
    action: str
    reason: str
    target: str | None = None

    def to_dict(self):
        return asdict(self)


class QueuePolicy:
    """Samples occupy [boundary-10, boundary); decisions use no future data."""

    def __init__(self, *, active_end=720, profile=PROFILE):
        self.profile = profile
        self.active_end = active_end
        self.samples = {}
        self.window = 0
        self.last_at = None
        self.last_commit = None
        self.streak = 0
        self.candidate = None
        self.attempts = 0
        self.pending = False
        self.disabled = False
        self.identity = None

    def settled(self, at, *, succeeded):
        self.pending = False
        self.streak = 0
        self.candidate = None
        self.samples.clear()
        if succeeded:
            self.last_commit = at
        else:
            self.disabled = True

    def observe(self, row):
        p = self.profile
        if (type(row.at) not in (int, float) or not math.isfinite(row.at)
                or row.at < 0 or self.last_at is not None and row.at <= self.last_at):
            raise ValueError("Observation timestamps must be finite and increasing")
        self.last_at = row.at
        window = int(row.at // p.window_seconds)
        expected = {"small-0", "large-0"} | ({"small-1"} if row.placement == "B" else set())
        valid = (row.placement in {"D", "B"} and row.members == expected
                 and row.healthy and type(row.small_active) is int and row.small_active >= 0
                 and type(row.small_queued) is int and row.small_queued >= 0)
        identity = (row.placement, row.generation)
        if self.identity is not None and identity != self.identity:
            self.streak = 0
            self.samples.clear()
        self.identity = identity
        result = None
        if window > self.window:
            if valid:
                result = self._evaluate(window * p.window_seconds,
                                        contiguous=window == self.window + 1)
            else:
                self.streak = 0
                self.candidate = None
            self.samples.clear()
            self.window = window
        slot = int(row.at % p.window_seconds)
        if slot in self.samples:
            valid = False
        self.samples[slot] = (row, valid)
        return result

    def _evaluate(self, at, *, contiguous):
        p = self.profile

        def hold(reason, *, reset=True):
            if reset:
                self.streak = 0
                self.candidate = None
            return Decision(at, "hold", reason)

        if self.disabled:
            return hold("disabled_after_operation_failure")
        if at >= self.active_end:
            return hold("active_window_ended")
        if self.pending:
            return hold("operation_pending")
        if self.attempts >= p.maximum_attempts:
            return hold("attempt_limit")
        ordered = sorted((value[0] for value in self.samples.values()), key=lambda row: row.at)
        if (not contiguous or len(ordered) != p.window_seconds
                or not all(value[1] for value in self.samples.values())
                or any(b.at - a.at > p.maximum_gap_seconds for a, b in zip(ordered, ordered[1:]))):
            return hold("invalid_window")
        source = ordered[-1].placement
        if source == "D":
            eligible = sum(row.small_queued > 0 for row in ordered) >= p.pressure_samples
            target, needed, budget = "B", p.scale_up_windows, p.add_seconds
        else:
            eligible = all(row.small_queued == 0 and row.small_active <= 1 for row in ordered)
            target, needed, budget = "D", p.scale_down_windows, p.remove_seconds
        if not eligible:
            return hold("threshold_not_met")
        self.streak = self.streak + 1 if self.candidate == target else 1
        self.candidate = target
        if self.last_commit is not None and at - self.last_commit < p.residence_seconds:
            return hold("minimum_residence", reset=False)
        if self.streak < needed:
            return hold("awaiting_windows", reset=False)
        if at + budget + p.compensation_seconds > self.active_end:
            return hold("insufficient_operation_budget")
        self.pending = True
        self.attempts += 1
        self.streak = 0
        return Decision(at, "transition", "sustained_queue_pressure" if target == "B"
                        else "sustained_low_occupancy", target)
