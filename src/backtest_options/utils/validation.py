"""Pydantic-backed validators and reusable field types for strategy, risk, and margin parameters."""

from __future__ import annotations

from datetime import time
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BeforeValidator, ConfigDict, Field, StrictInt, TypeAdapter

from .time import parse_time

if TYPE_CHECKING:
    from ..models.chain import ExpiryCycle

EXPIRY_CYCLES: tuple[str, ...] = ("ANY", "MONTHLY", "WEEKLY")
EXECUTION_ORDERS: tuple[str, ...] = ("buy_first", "as_given", "simultaneous")

MODEL_CONFIG = ConfigDict(arbitrary_types_allowed=True)


def _abs_float(v: Any) -> Any:
    return abs(v) if not isinstance(v, bool) and isinstance(v, (int, float)) else v


def _neg_abs_float(v: Any) -> Any:
    return -abs(v) if not isinstance(v, bool) and isinstance(v, (int, float)) else v


def _abs_int(v: Any) -> Any:
    return abs(v) if not isinstance(v, bool) and isinstance(v, int) else v


PositiveInt = Annotated[StrictInt, Field(ge=1)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
UnitIntervalFloat = Annotated[float, Field(gt=0.0, le=1.0)]
AbsFloat = Annotated[float, BeforeValidator(_abs_float)]
NegAbsFloat = Annotated[float, BeforeValidator(_neg_abs_float)]
AbsInt = Annotated[int, BeforeValidator(_abs_int)]
OptionType = Annotated[Literal["CE", "PE"], BeforeValidator(lambda v: str(v).upper())]
Direction = Annotated[Literal["long", "short"], BeforeValidator(lambda v: str(v).lower())]
ExpiryCycleType = Annotated[
    Literal["ANY", "MONTHLY", "WEEKLY"], BeforeValidator(lambda v: str(v).upper())
]
ExecutionOrderType = Literal["buy_first", "as_given", "simultaneous"]
NormalizedTime = Annotated[time | None, BeforeValidator(parse_time)]

_EXPIRY_CYCLE_ADAPTER: TypeAdapter[Any] = TypeAdapter(ExpiryCycleType)
_EXECUTION_ORDER_ADAPTER: TypeAdapter[Any] = TypeAdapter(ExecutionOrderType)


def check_expiry_cycle(cycle: str) -> ExpiryCycle:
    """Normalize and validate an expiry cycle filter (``'ANY'``, ``'MONTHLY'``, ``'WEEKLY'``)."""

    return _EXPIRY_CYCLE_ADAPTER.validate_python(cycle)


def check_execution_order(value: str) -> None:
    """Validate a margin order execution sequence."""

    _EXECUTION_ORDER_ADAPTER.validate_python(value)
