"""Pydantic v1 / v2 compatibility helpers so MENSURA works cleanly on Pydantic 1.10.x and 2.x."""

from __future__ import annotations

from typing import Any, Callable

import pydantic
from pydantic import BaseModel

PYDANTIC_MAJOR: int = int(pydantic.__version__.split(".")[0])
PYDANTIC_V2: bool = PYDANTIC_MAJOR >= 2

if PYDANTIC_V2:
    from pydantic import ConfigDict, field_validator, model_validator

    class MensuraBaseModel(BaseModel):
        """Base model forbidding extra fields and serializing enum values (Pydantic v2)."""

        model_config = ConfigDict(extra="forbid", use_enum_values=True)

else:
    from pydantic import root_validator, validator  # type: ignore[no-redef]

    class MensuraBaseModel(BaseModel):  # type: ignore[no-redef]
        """Base model forbidding extra fields and serializing enum values (Pydantic v1)."""

        class Config:
            extra = "forbid"
            use_enum_values = True


def compat_field_validator(*fields: str) -> Callable[[Callable[..., Any]], Any]:
    """Cross-version field validator decorator for Pydantic v1 and v2."""
    if PYDANTIC_V2:
        def _dec(fn: Callable[..., Any]) -> Any:
            return field_validator(*fields)(classmethod(fn))
        return _dec
    return validator(*fields)  # type: ignore[no-any-return]


def model_to_dict(obj: BaseModel) -> dict[str, Any]:
    """Serialize a Pydantic model to a Python dict without v2 deprecation warnings."""
    if PYDANTIC_V2:
        return obj.model_dump()  # type: ignore[attr-defined,no-any-return]
    return obj.dict()


def model_json_schema(cls: type[BaseModel]) -> dict[str, Any]:
    """Export JSON Schema from a Pydantic model class on v1 or v2."""
    if PYDANTIC_V2:
        return cls.model_json_schema()  # type: ignore[attr-defined,no-any-return]
    return cls.schema()
