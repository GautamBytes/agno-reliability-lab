"""Recorded examples available from the workbench, independent of the capture API."""
from dataclasses import dataclass
from typing import Literal

from backend.flight_recorder.schema import FlightFixture, RecordedModelFrame

Workflow = Literal["webhook", "inventory"]


@dataclass(frozen=True)
class Recording:
    stem: str
    argument: str
    original: str
    changed: str
    mutation: str

    @property
    def filename(self) -> str:
        return f"{self.stem}.replay.json"

    def candidate(self, fixture: FlightFixture) -> list[RecordedModelFrame]:
        frames = [frame.model_copy(deep=True) for frame in fixture.model_calls]
        for frame in frames:
            for call in frame.response_tool_calls:
                if call.arguments.get(self.argument) == self.original:
                    call.arguments[self.argument] = self.changed
                    return frames
        raise ValueError(f"Recording lacks a matching {self.argument} lookup.")


RECORDINGS: dict[Workflow, Recording] = {
    "webhook": Recording("webhook_v3", "api_version", "v3", "v2", "v3_to_v2_argument_drift"),
    "inventory": Recording("inventory", "sku", "A17", "B28", "sku_argument_drift"),
}
