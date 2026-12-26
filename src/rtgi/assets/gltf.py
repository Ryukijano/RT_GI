"""Minimal glTF 2.0 loader: triangle meshes, node transforms and base-colour textures."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..scene import Mesh

TEXTURED = 100  # material `tex` code that tells the shader to sample the texture array

_COMPONENT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.array(node.get("scale", (1, 1, 1)), float)
    matrix[:3, 3] = node.get("translation", (0, 0, 0))
    return matrix


class GltfScene:
    """Parses a .gltf file. `mesh` holds everything in world space; `images` lists texture paths."""

    def __init__(self, path, skip_materials=()):
        self.root = Path(path).parent
        self.doc = json.loads(Path(path).read_text())
        self.buffers = [(self.root / b["uri"]).read_bytes() for b in self.doc["buffers"]]
        self.images = [self.root / image["uri"] for image in self.doc.get("images", [])]
        self.skip = set(skip_materials)
        self.mesh = Mesh()
        for node in self.doc["scenes"][self.doc.get("scene", 0)]["nodes"]:
            self._add_node(node, np.eye(4))

    def _accessor(self, index):
        accessor = self.doc["accessors"][index]
        view = self.doc["bufferViews"][accessor["bufferView"]]
        dtype, width, count = _COMPONENT[accessor["componentType"]], _WIDTH[accessor["type"]], accessor["count"]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        packed = width * np.dtype(dtype).itemsize
        stride = view.get("byteStride", packed)
        raw = np.frombuffer(self.buffers[view["buffer"]], np.uint8, (count - 1) * stride + packed, start)
        rows = np.lib.stride_tricks.as_strided(raw, (count, packed), (stride, 1))
        return np.ascontiguousarray(rows).view(dtype).reshape(count, width)

    def _material(self, index):
        material = self.doc["materials"][index]
        pbr = material.get("pbrMetallicRoughness", {})
        texture = pbr.get("baseColorTexture")
        layer = self.doc["textures"][texture["index"]]["source"] if texture else 0
        return self.mesh.mat(
            material["name"],
            pbr.get("baseColorFactor", (1, 1, 1, 1))[:3],
            rough=pbr.get("roughnessFactor", 1.0),
            metal=pbr.get("metallicFactor", 1.0),
            spec=1.0,
            tex=TEXTURED if texture else 0,
            tex_id=layer,
        )

    def _add_node(self, index, parent):
        node = self.doc["nodes"][index]
        world = parent @ _node_matrix(node)
        for child in node.get("children", []):
            self._add_node(child, world)
        if "mesh" not in node:
            return
        for primitive in self.doc["meshes"][node["mesh"]]["primitives"]:
            if self.doc["materials"][primitive["material"]]["name"] in self.skip:
                continue
            attributes = primitive["attributes"]
            positions = self._accessor(attributes["POSITION"]) @ world[:3, :3].T + world[:3, 3]
            normals = self._accessor(attributes["NORMAL"]) @ np.linalg.inv(world[:3, :3])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
            self.mesh.tris(
                positions,
                self._accessor(primitive["indices"]),
                self._material(primitive["material"]),
                n=normals,
                uv=self._accessor(attributes["TEXCOORD_0"]),
            )


def texture_array(device, images, size=1024):
    """Uploads images as one sRGB texture array with mips, plus a neutral roughness/metalness array."""
    import slangpy as spy

    layers = [np.asarray(Image.open(p).convert("RGBA").resize((size, size), Image.LANCZOS)) for p in images]
    usage = spy.TextureUsage.shader_resource

    def upload(data, fmt, mips):
        texture = device.create_texture(
            type=spy.TextureType.texture_2d_array,
            format=fmt,
            width=data[0].shape[1],
            height=data[0].shape[0],
            array_length=len(data),
            mip_count=mips,
            usage=usage,
        )
        encoder = device.create_command_encoder()
        for layer, image in enumerate(data):
            for mip in range(mips):
                level = np.array(
                    Image.fromarray(image).resize([max(1, s >> mip) for s in image.shape[1::-1]], Image.BOX)
                )
                encoder.upload_texture_data(texture, layer=layer, mip=mip, data=level)
        device.submit_command_buffer(encoder.finish())
        device.wait()
        return texture

    base = upload(layers, spy.Format.rgba8_unorm_srgb, int(np.log2(size)) + 1)
    neutral = upload([np.array([[[0, 255, 255, 255]]], np.uint8)] * len(layers), spy.Format.rgba8_unorm, 1)
    sampler = device.create_sampler(
        address_u=spy.TextureAddressingMode.wrap, address_v=spy.TextureAddressingMode.wrap, max_anisotropy=1
    )
    return base, neutral, sampler
