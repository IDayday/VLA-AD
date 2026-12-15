from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, FiniteFloat, TypeAdapter, model_validator


class Box(BaseModel):
    left: FiniteFloat
    top: FiniteFloat
    right: FiniteFloat
    bottom: FiniteFloat

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.left >= self.right or self.top >= self.bottom:
            raise ValueError("unordered box")
        return self


class Guidance(BaseModel):
    frame_id: str
    status: Literal["ok"]
    box: Box
    direction: Literal["left", "right", "up", "down", "hold"]
    scene: Literal["portrait", "landscape", "night", "macro"]


class NoGuidance(BaseModel):
    frame_id: str
    status: Literal["no_guidance"]
    reason: Literal["low_light", "no_subject", "low_confidence"]


analysis_response = TypeAdapter(Annotated[Guidance | NoGuidance, Field(discriminator="status")])
