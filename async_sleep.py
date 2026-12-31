"""Provides a ComfyUI node to suspend a workflow execution asynchronously."""

import asyncio
import time
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io
from comfy.utils import ProgressBar


class AsyncSleep(io.ComfyNode):
    """Suspends a workflow execution asynchronously."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        data_template = io.MatchType.Template("data")
        return io.Schema(
            node_id="AsyncSleep",
            display_name="Sleep Asynchronously",
            category="utilitites",
            inputs=[
                io.MatchType.Input(
                    "input",
                    template=data_template,
                    tooltip=(
                        "Any input. "
                        "This node starts sleeping when input data is ready."
                    ),
                ),
                io.Float.Input(
                    "seconds",
                    default=1.0,
                    min=0.0,
                    step=0.1,
                    tooltip="Duration of time to sleep in seconds.",
                ),
            ],
            outputs=[
                io.MatchType.Output(
                    template=data_template,
                    id="output",
                    tooltip=(
                        "Data fed from input. "
                        "The output is made ready after finished sleeping."
                    ),
                ),
            ],
            description=(
                "Suspends a workflow execution asynchronously. "
                "Other nodes may be executed when this node is sleeping."
            ),
        )

    @classmethod
    async def execute(cls, input, seconds: float) -> io.NodeOutput:
        # if seconds <= 0.0, this node yields execution then keeps going.
        started = time.monotonic()
        goal = started + seconds
        progress = ProgressBar(max(seconds, 0.0))
        while True:
            progress.update_absolute(time.monotonic() - started)
            await asyncio.sleep(max(min(goal - time.monotonic(), 0.1), 0.0))
            if time.monotonic() >= goal:
                break
        return io.NodeOutput(input)


class AsyncSleepExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[AsyncSleep]]:
        return [AsyncSleep]


async def comfy_entrypoint() -> AsyncSleepExtension:
    return AsyncSleepExtension()
