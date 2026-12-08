"""\"Get ComfyUI Version\" ComfyUI custom node.

"Get ComfyUI Version" node gets the internal ComfyUI version information
out of the ComfyUI itself,
and returns it in two versions: a simple text string and an EXTRA_METADATA.
The latter is compatible with "Save Image w/ Metadata Universal" custom node,
providing an easy way to record the ComfyUI version as a metadata.

The returned information includes a git commit hash
if the ComfyUI instance is run out of a git working tree,
and if the git CLI command is available in the environment.

Example:
    "ComfyUI 0.46.0 (a277b5b)"
"""

import subprocess
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io
import comfyui_version


@io.comfytype(io_type="EXTRA_METADATA")
class io_ExtraMetadata(io.ComfyTypeIO):
    """EXTRA_METADATA ComfyType.

    EXTRA_METADATA really belongs to the
    ComfyUI_SaveImageWithMetaDataUniversal package.
    However, it is written in an older extension spec. and
    lacks the ComfyType definition for it.
    """

    Type = dict[str, str]


class GetComfyUIVersion(io.ComfyNode):
    """\"Get ComfyUI Version\" node implementation."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=cls.__name__,
            display_name="Get ComfyUI Version",
            description="Get the current ComfyUI Version.",
            category="SaveImageWithMetaDataUniversal",
            outputs=[
                io.String.Output(),
                io_ExtraMetadata.Output(),
            ],
        )

    @classmethod
    def execute(cls) -> io.NodeOutput:
        version = "ComfyUI " + comfyui_version.__version__
        hash = _get_comfyui_commit_hash()
        if hash:
            version += " (" + hash[:7] + ")"
        return io.NodeOutput(version, {"Version": version})


_is_commit_hash_cached = False
_cached_commit_hash = None


def _get_comfyui_commit_hash():
    """Get the git commit hash of ComfyUI.

    This function uses an external git CLI to get the commit hash
    of the ComfyUI.
    The returned value is internally cached
    to avoid repeated invocations of the external command.

    Returns:
        Full commit hash of 40 characters.
        If the commit hash is unknown
        (e.g. git CLI is unavailable
        or ComfyUI is not started from a git working tree),
        This function returns None.
    """

    global _is_commit_hash_cached, _cached_commit_hash
    if not _is_commit_hash_cached:
        _cached_commit_hash = _do_get_comfyui_commit_hash()
        _is_commit_hash_cached = True
    return _cached_commit_hash


def _do_get_comfyui_commit_hash():
    """Run git CLI to get the commit hash of HEAD."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=".", text=True
        ).strip()
    except Exception:
        return None


class GetComfyUIVersionExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [GetComfyUIVersion]


async def comfy_entrypoint() -> ComfyExtension:
    return GetComfyUIVersionExtension()
