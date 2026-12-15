import importlib
import pkgutil
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io


class AmichExtension(ComfyExtension):
    """ComfyExtension node containing all nodes in comfy-amich-nodes."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        nodes = []
        for info in pkgutil.iter_modules(__path__):
            module = importlib.import_module(f"{__name__}.{info.name}")
            if hasattr(module, "comfy_entrypoint"):
                extension = await module.comfy_entrypoint()
                list = await extension.get_node_list()
                nodes.extend(list)
        return nodes


async def comfy_entrypoint() -> ComfyExtension:
    """Return the description of comfy-amich-nodes.

    ComfyUI calls this function during its initialization.

    Returns:
        An object describing this node pack (comfy-amich-nodes).
    """
    return AmichExtension()
