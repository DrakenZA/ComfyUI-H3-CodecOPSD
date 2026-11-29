from comfy_api.latest import ComfyExtension
from .nodes import CodecOPSDAddGuide, CodecOPSDModel, CodecOPSDReference


class H3CodecOPSDExtension(ComfyExtension):
    async def get_node_list(self):
        return [CodecOPSDReference, CodecOPSDAddGuide, CodecOPSDModel]


async def comfy_entrypoint():
    return H3CodecOPSDExtension()

