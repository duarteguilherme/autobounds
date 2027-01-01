"""Solver results independent of SCIP models and compatibility dictionaries."""
from dataclasses import dataclass
from copy import deepcopy


@dataclass(frozen=True)
class EndpointResult:
    primal: float | None = None
    dual: float | None = None
    time: float | None = None
    end: int = -1

    @classmethod
    def from_dict(cls, result):
        return cls(**{name: result[name] for name in cls.__dataclass_fields__ if name in result})

    def to_dict(self):
        return {name: value for name in self.__dataclass_fields__
                if (value := getattr(self, name)) is not None}


@dataclass(frozen=True)
class SolverResult:
    lower: EndpointResult
    upper: EndpointResult
    width: float
    relative_gap: float
    dgps: dict | None = None

    def legacy_bounds(self):
        return self.lower.to_dict(), self.upper.to_dict(), self.width, self.relative_gap

    def to_legacy(self):
        bounds = self.legacy_bounds()
        return bounds if self.dgps is None else (bounds, deepcopy(self.dgps))

    def report(self, *, tolerance=1e-5):
        """Return finite JSON values and classify both numerical endpoints.

        The outer interval comes from dual bounds only. Convergence requires
        coherent bounds and two finite absolute gaps within tolerance.
        """
        from math import isfinite

        if isinstance(tolerance, bool) or not isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")

        def finite(value):
            return float(value) if value is not None and isfinite(value) else None

        def endpoint(record):
            primal, dual = finite(record.primal), finite(record.dual)
            gap = None if primal is None or dual is None else finite(abs(primal - dual))
            return dict(primal=primal, dual=dual, time=finite(record.time),
                        end=int(record.end), gap=gap)

        lower, upper = endpoint(self.lower), endpoint(self.upper)
        interval = None
        status = "unfinished"
        if lower["end"] == upper["end"] == 0:
            status = "infeasible"
        elif 0 in (lower["end"], upper["end"]):
            status = "inconsistent" if 1 in (lower["end"], upper["end"]) else "unfinished"
        else:
            lo, hi = lower["dual"], upper["dual"]
            primals = [x["primal"] for x in (lower, upper) if x["primal"] is not None]
            if ((lo is not None and hi is not None and lo > hi)
                    or any((lo is not None and p < lo - tolerance)
                           or (hi is not None and p > hi + tolerance) for p in primals)):
                status = "inconsistent"
            elif lo is not None and hi is not None:
                interval = [lo, hi]
                if all(x["gap"] is not None and x["gap"] <= tolerance for x in (lower, upper)):
                    status = "converged"
        return dict(status=status, lower=lower, upper=upper, outer=interval,
                    tolerance=float(tolerance))


def print_point_bounds(result):
    """Display the common numerical endpoints for point and interval solves."""
    print("Point estimates\n")
    print(f"Dual: [{result['point lb dual']}, {result['point ub dual']}]")
    print(f"Primal: [{result['point lb primal']}, {result['point ub primal']}]")
