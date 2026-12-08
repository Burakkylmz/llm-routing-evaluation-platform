"""Generic, versioned rubric description used by deterministic and judge evaluators."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .checks import CheckSuite, SafeCode


class RubricDimension(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: SafeCode
    # Shown to an LLM judge and reviewers; must not contain case data.
    description: Annotated[str, Field(min_length=1, max_length=600)]
    pass_definition: Annotated[str, Field(min_length=1, max_length=600)]


class Rubric(BaseModel):
    """Dimensions are reported separately; there is deliberately no blended score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: SafeCode
    dimensions: tuple[RubricDimension, ...] = Field(min_length=1)
    # Applied to every case in addition to the case's own checks.
    global_checks: CheckSuite = CheckSuite()

    @model_validator(mode="after")
    def consistent(self) -> Self:
        names = [dimension.name for dimension in self.dimensions]
        if len(names) != len(set(names)):
            raise ValueError("DUPLICATE_RUBRIC_DIMENSION")
        if self.global_checks.dimensions() - set(names):
            raise ValueError("GLOBAL_CHECK_UNKNOWN_DIMENSION")
        return self

    @property
    def dimension_names(self) -> tuple[str, ...]:
        return tuple(dimension.name for dimension in self.dimensions)
