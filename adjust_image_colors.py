from typing import Never
from typing_extensions import override

import torch

from comfy_api.latest import ComfyExtension, io


class AdjustImageColors(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=cls.__name__,
            display_name="Adjust Image Colors",
            description=(
                "Adjust image colors "
                "by auto white-balancing and color range expansion."
            ),
            category="image/color",
            inputs=[
                io.Image.Input(
                    "image",
                ),
                io.Float.Input(
                    "whitening",
                    default=0.050,
                    min=0.000,
                    max=1.000,
                    step=0.001,
                    tooltip=(
                        "Strength of white-balance color compensation. "
                        "0.0 makes no white-balancing, "
                        "and larger values make colors more balanced."
                    ),
                ),
                io.Float.Input(
                    "thresholding",
                    default=0.020,
                    min=0.000,
                    max=1.000,
                    step=0.001,
                    tooltip=(
                        "Ratio of pixels allowed for thresholding "
                        "when expanding color values. "
                        "0.0 makes no thresholding, "
                        "and 1.0 allows all pixels for thresholding."
                    ),
                ),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(
        cls, image: torch.Tensor, whitening: float, thresholding: float
    ) -> io.NodeOutput:
        result_list: list[torch.Tensor] = []
        for i in image:
            if whitening > 0.0:
                i = _white_balance(i, whitening)
            i = _expand_color_values(i, thresholding)
            result_list.append(i)
        result_tensor = torch.stack(result_list)
        return io.NodeOutput(result_tensor)


def _white_balance(image: torch.Tensor, whitening: float) -> torch.Tensor:
    """White-balance an image.

    This method currently balances colors by the gray world method.
    That is, color channels are raised or lowered separately
    so that their average values get closer,
    making the average color over the image gets closer to a neutral gray.
    It may or may not give a good result depending on the nature of the image.

    The returned image may contain color values outside 0.0 to 1.0.

    Args:
        image: An RGB image in a torch.Tensor of sizes (Height, Width, RGB).
            This Tensor is unchanged during the operation.
        whitening: A whitening strength.
            Its effective range is between 0.0 and 1.0 (inclusive).
            1.0 means the whole white-balancing, i.e.,
            the average color values of all channels (RGB) will be same.
            0.0 means no white-balancing, i.e.,
            the input image will be unchanged.
    Returns:
        An updated image.
    """

    mean = torch.mean(image, (0, 1))
    half = image.new_tensor(0.5)
    strength = image.new_tensor(whitening)
    return image - (mean - half) * strength


def _expand_color_values(image: torch.Tensor, thresholding: float) -> torch.Tensor:
    """Expand color values of an image.

    This method expand the color values
    so that they make use of their full range of 0.0 to 1.0
    by adjusting their _contrast_ and _brightness_.
    The clipping factor controls the thresholding.

    Args:
        image: An RGB image in a torch.Tensor of sizes (Height, Width, RGB).
            Color values may be in any range, i.e.,
            color values may exceed the standard range of 0.0 to 1.0.
            This Tensor is unchanged during the operation.
        thresholding: A factor to control the thresholding of the result.
            Its effective range is between 0.0 and 1.0 (inclusive).
            It is the ratio of number of pixels
            whose color values will be clipped by thresholding.
            0.0 makes no thresholding, and
            1.0 makes all pixels can be subject for thresholding.
    Returns:
        An updated image.
        Its color values are guaranteed in the range 0.0 to 1.0 (inclusive).
    """

    num_channels = image.size(2)  # usually 3: R/G/B
    num_pixels = image.size(0) * image.size(1)  # Height * Width
    clipped_thresholding = max(min(thresholding, 1.0), 0.0)
    threshold_place = int(num_pixels * clipped_thresholding) // 2

    # Find the low and high threshold values,
    # which are the max and min color values
    # that will be subject for the color value clipping.
    if threshold_place == 0:
        # num_clippable_positions == 0 means no threasholding.
        # The clipped min/max value is the overall min/max value,
        # so that the final clipping does nothing.
        lo_threshold = torch.min(image).item()
        hi_threshold = torch.max(image).item()
    else:
        # We allow at most num_clippable_positions pixels for threasholding
        # for each color channel (RGB) and for each (high or low) end.
        flat = torch.reshape(image, (num_pixels, num_channels))
        min_k_values, _ = torch.topk(flat, threshold_place, dim=0, largest=False)
        max_k_values, _ = torch.topk(flat, threshold_place, dim=0, largest=True)
        lo_threshold = torch.min(min_k_values[-1]).item()
        hi_threshold = torch.max(max_k_values[-1]).item()

    zero = image.new_tensor(0.0)
    one = image.new_tensor(1.0)
    MIN_VALUE_GAP = 1 / pow(2, 10)
    if hi_threshold - lo_threshold < MIN_VALUE_GAP:
        # max and min color values (almost) overlap,
        # perhaps due to very low dynamic range of input.
        # Switch to the simple thresholding operation
        # to avoid harmful overflows or a zero-division.
        mid_value = (hi_threshold + lo_threshold) / 2.0
        updated = torch.where(image < mid_value, zero, one)
    else:
        # Expand the color values
        # in the range clipped_min_value to clipped_max_value
        # to the range 0.0 to 1.0,
        # then clip the exceeding values.
        offset = image.new_tensor(lo_threshold)
        scale = image.new_tensor(1.0 / (hi_threshold - lo_threshold))
        updated = torch.clamp((image - offset) * scale, min=zero, max=one)
    return updated


class AdjustImageColorsExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[AdjustImageColors]]:
        return [AdjustImageColors]


async def comfy_entrypoint() -> ComfyExtension:
    return AdjustImageColorsExtension()
