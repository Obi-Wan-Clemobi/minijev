"""Request shapes of the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Req(BaseModel):
    state: object = Field(..., description="Text, or any JSON value")
    questions: dict[str, dict]
    mode: str = "packed"
    settings: dict = Field(default_factory=dict, description="Settings overrides, e.g. {'temp_noul': 2.72}")
    minimal: bool = Field(False, description="Return the frozen minimal response (no debug, questions, settings)")
    unsure_below: float | None = Field(None, ge=0, le=1, description="Confidence below this gives the label 'unsure'")
    logprobs: bool = Field(False, description="With minimal: include the probabilities of each answer")


class CompareReq(Req):
    methods: list[str] = ["readout", "logprobs_cached", "generate_cached", "generate_json"]


class ModelReq(BaseModel):
    name: str


class FlowRun(BaseModel):
    flow: dict
    query: str
    mode: str = "packed"
    settings: dict = Field(default_factory=dict)
