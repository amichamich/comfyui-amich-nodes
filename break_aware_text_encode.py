"""\"Break-aware Text Encode\" ComfyUI custom node.

\"Break-aware Text Encode\" is a variant of \"CLIP Text Encode (Prompt)\"
(CLIPTextEncode) that supports BREAK-syntax.
The prompt text is split at all-capital string \"BREAK\",
each prompt segments are encoded separately,
then the resulting conditionings are concatenated.

The intention is to simulate the behavior of A1111.
The feature may be useful if used for a CLIP text encoder,
which has a limit of 75 tokens.
"""

import re
from functools import reduce
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io
from nodes import CLIPTextEncode, ConditioningConcat


class BreakAwareTextEncode(io.ComfyNode):
    """CLIPTextEncode variant that supports BREAK-syntax."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            "BreakAwareTextEncode",
            display_name="Break-aware Text Encode",
            category="model/conditioning",
            inputs=[
                io.String.Input(
                    "text",
                    multiline=True,
                    dynamic_prompts=True,
                    tooltip="The text to be encoded.",
                    lazy=True,
                ),
                io.Clip.Input(
                    "clip",
                    tooltip="The CLIP model used for encoding the text.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    tooltip=(
                        "A conditioning containing the encoded text "
                        "used to guide the diffusion model."
                    ),
                ),
            ],
            description=(
                "Encodes a text prompt using a text encoder (e.g., CLIP) "
                "to create a conditioning. "
                "This node supports so-called BREAK-syntax. "
                "That is, the prompt is split at all-capital BREAK, "
                "each prompt segments are encoded separately, "
                "then the resulting conditionings are concatenated."
            ),
        )

    @classmethod
    def execute(cls, clip, text) -> io.NodeOutput:
        segments = re.split(r"\bBREAK\b", text)
        conditionings = [
            _text_encode(text=segment, clip=clip)
            for segment in segments
        ]
        concatenated = reduce(_conditioning_concat, conditionings)
        return io.NodeOutput(concatenated)


def _get_comfy_node_function(node, output: int = -1):
    """Get a Python function for a ComfyUI node.

    Args:
        node: A class for a ComfyUI node (either v1 or v3.)
        output: The base 0 index of the output pin
            for use as the return value of the returned function, or
            -1 to let the returned function return values from all output pins
            as a sequence.

    Returns:
        A Python function object for a ComfyUI node functionality.
        You can pass input values as keyword arguments to the function,
        or you can also pass them as positional arguments
        if you know the ordering in the node's source code
        (rather than the ordering on the workflow editor UI).

    Note:
        The current implementation and behavior is an overkill
        for the purpose of implementing BreakAwareTextEncode.
        Also, use cases other than those required by BreakAwareTextEncode
        are untested.
        Be very careful if you are reusing this function for other purposes.
    """

    function = getattr(node, node.FUNCTION)
    if output < 0:
        return lambda *args, **kwargs: function(*args, **kwargs)
    else:
        return lambda *args, **kwargs: function(*args, **kwargs)[output]


_text_encode = _get_comfy_node_function(CLIPTextEncode(), 0)
_conditioning_concat = _get_comfy_node_function(ConditioningConcat(), 0)


class BreakAwareTextEncodeExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[BreakAwareTextEncode]]:
        return [BreakAwareTextEncode]


async def comfy_entrypoint() -> BreakAwareTextEncodeExtension:
    return BreakAwareTextEncodeExtension()
