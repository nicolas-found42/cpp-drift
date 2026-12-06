#!/usr/bin/env python3
"""Detailed GLB scanner for car meshes, with a side-by-side comparison against our own model.

    python3 tools/glb_scan.py MODEL.glb
    python3 tools/glb_scan.py MODEL.glb --compare OURS.glb [--html report.html] [--json report.json]
    python3 tools/glb_scan.py OURS.glb --brief --check      # exit 1 if it does not measure up

Reads one binary glTF (.glb) and reports its container, node hierarchy, parts, primitives,
materials, textures and geometry, then measures it as a car: wheelbase, tracks, tyre radius,
overhangs, envelope, and a cross-section every 5 cm. With --compare, a second GLB (ours, from
tools/car_glb) is set against the first after both are put on their wheelbase: dimensions,
triangle budget per surface, station-by-station sections, surface deviation both ways, and
wireframe overlays. Standard library only (Python 3.9+); nothing is written unless asked.

Frames (--frame): negz      Y-up, facing -Z, +X right (carmodels exports and car_glb; default)
                   posz      Y-up, facing +Z (glTF's own convention)
                   xforward  X forward, Y up, Z right (rx7drift car-local)
"""

import argparse
import base64
import json
import math
import os
import re
import struct
import sys
import zlib
from collections import Counter, defaultdict

COMPONENT = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4),
             5126: ("f", 4)}
CTYPES = {5120: "i8", 5121: "u8", 5122: "i16", 5123: "u16", 5125: "u32", 5126: "f32"}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
MODES = {0: "POINTS", 1: "LINES", 2: "LINE_LOOP", 3: "LINE_STRIP", 4: "TRIANGLES",
         5: "TRIANGLE_STRIP", 6: "TRIANGLE_FAN"}

# car frame (X forward, Y up, Z right) <- file frame
FRAMES = {
    "negz": lambda x, y, z: (-z, y, x),
    "posz": lambda x, y, z: (z, y, -x),
    "xforward": lambda x, y, z: (x, y, z),
}

# Surface classes, in the order classify() tests them. EXTERIOR is the body's envelope.
EXTERIOR = ("paint", "glass", "lamp", "textured", "trim", "plate")
CLASSES = EXTERIOR + ("underbody", "interior", "metal", "rubber", "rim", "other")
TYRE_TOKENS = {"tire", "tires", "tyre", "tyres"}
RIM_TOKENS = {"wheel", "wheels", "rim", "rims", "caliper", "calipers", "brakes"}
INTERIOR_SLOTS = ("interior", "seats", "steer_whl", "door_l_int", "door_r_int")
CHASSIS_SLOTS = ("arm", "shock", "axle", "guider", "intercooler", "subbum")


def tokens(*names):
    """Lower-case words of one or more names, split on anything that is not a letter or digit."""
    out = set()
    for name in names:
        out.update(t for t in re.split(r"[^a-z0-9]+", (name or "").lower()) if t)
    return out


def classify(slot, shader, name, node):
    """Surface class of a primitive from its part slot, source shader, material and node names."""
    s = (shader or "").lower()
    n = (name or "").lower()
    sl = (slot or "").lower()
    toks = tokens(slot, node)
    if "rubber" in s or n == "rubber" or toks & TYRE_TOKENS:
        return "rubber"
    if toks & RIM_TOKENS or s.startswith("rim"):
        return "rim"
    if "carpaint" in s or "paint" in n:
        return "paint"
    if ("light" in s or "lamp" in s or "lamp" in n or "bumpedglass" in s or "taillight" in n
            or "chmsl" in n or "reflector" in n):
        return "lamp"
    if ("glass" in s and "opaque" not in s) or n == "glass":
        return "glass"
    if "plate" in s:
        return "plate"
    if "chrome" in s or "metal" in s or n in ("metal", "chrome", "brakerotor"):
        return "metal"
    if "interior" in s or "leather" in s or "carpet" in s or sl.startswith(INTERIOR_SLOTS):
        return "interior"
    if ("underbody" in s or "enginebay" in s or "subframe" in s or sl.startswith(CHASSIS_SLOTS)):
        return "underbody"
    if "bumpspec" in s or "spec" in s:
        return "textured"
    if "blackmatte" in s or "trim" in s or "grill" in s or n in ("trim", "glosstrim", "matte"):
        return "trim"
    return "other"


# --------------------------------------------------------------------------------------------
# GLB container
# --------------------------------------------------------------------------------------------

class GlbError(Exception):
    pass


class Glb:
    """A parsed .glb: the JSON chunk, the BIN chunk, and typed accessor reads."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            data = f.read()
        self.size = len(data)
        magic, version, length = struct.unpack_from("<III", data, 0)
        if magic != 0x46546C67:
            raise GlbError("%s: not a GLB (magic %08x)" % (path, magic))
        if version != 2:
            raise GlbError("%s: GLB version %d, expected 2" % (path, version))
        if length != self.size:
            raise GlbError("%s: header length %d != file size %d" % (path, length, self.size))
        self.chunks = []
        off = 12
        while off < length:
            clen, ctype = struct.unpack_from("<II", data, off)
            off += 8
            if off + clen > length:
                raise GlbError("%s: chunk of %d bytes overruns the file" % (path, clen))
            self.chunks.append((ctype, off, clen))
            off += clen
        types = [c[0] for c in self.chunks]
        if not types or types[0] != 0x4E4F534A:
            raise GlbError("%s: first chunk is not JSON" % path)
        if len(types) > 1 and types[1] != 0x004E4942:
            raise GlbError("%s: BIN chunk does not follow the JSON chunk" % path)
        first = self.chunks[0]
        self.doc = json.loads(data[first[1]:first[1] + first[2]].decode("utf-8"))
        self.bin = b""
        for ctype, off, clen in self.chunks[1:]:
            if ctype == 0x004E4942:
                self.bin = data[off:off + clen]
        self._cache = {}

    def accessor(self, index):
        """Accessor `index` as a list of float tuples; stride, sparse and normalized handled."""
        if index in self._cache:
            return self._cache[index]
        acc = self.doc["accessors"][index]
        ncomp = NCOMP[acc["type"]]
        fmt, csize = COMPONENT[acc["componentType"]]
        count = acc["count"]
        rows = [None] * count
        if "bufferView" in acc:
            bv = self.doc["bufferViews"][acc["bufferView"]]
            base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = bv.get("byteStride", ncomp * csize)
            if base + stride * (count - 1) + ncomp * csize > len(self.bin):
                raise GlbError("%s: accessor %d overruns the BIN chunk" % (self.path, index))
            if stride == ncomp * csize:
                flat = struct.unpack_from("<" + fmt * ncomp * count, self.bin, base)
                rows = [flat[i * ncomp:(i + 1) * ncomp] for i in range(count)]
            else:
                one = struct.Struct("<" + fmt * ncomp).unpack_from
                rows = [one(self.bin, base + i * stride) for i in range(count)]
        if "sparse" in acc:
            sp = acc["sparse"]
            ifmt = COMPONENT[sp.get("componentType", 5125)][0]
            n = sp["count"]
            iv = self.doc["bufferViews"][sp["indices"]["bufferView"]]
            idx = struct.unpack_from("<" + ifmt * n, self.bin,
                                     iv.get("byteOffset", 0) + sp["indices"].get("byteOffset", 0))
            vv = self.doc["bufferViews"][sp["values"]["bufferView"]]
            vals = struct.unpack_from("<" + fmt * ncomp * n, self.bin,
                                      vv.get("byteOffset", 0) + sp["values"].get("byteOffset", 0))
            for k, i in enumerate(idx):
                rows[i] = vals[k * ncomp:(k + 1) * ncomp]
        if acc.get("normalized"):
            bits = csize * 8
            if acc["componentType"] in (5120, 5122):
                scale = 1.0 / (2 ** (bits - 1) - 1)
                rows = [tuple(max(c * scale, -1.0) for c in r) for r in rows]
            else:
                scale = 1.0 / (2 ** bits - 1)
                rows = [tuple(c * scale for c in r) for r in rows]
        elif fmt != "f":
            rows = [tuple(float(c) for c in r) for r in rows]
        if any(r is None for r in rows):
            raise GlbError("%s: accessor %d leaves values undefined" % (self.path, index))
        self._cache[index] = rows
        return rows

    def image_size(self, index):
        """(width, height) of embedded image `index` from its PNG, JPEG or DDS header, else None."""
        img = self.doc["images"][index]
        if "bufferView" not in img:
            return None
        bv = self.doc["bufferViews"][img["bufferView"]]
        raw = self.bin[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack_from(">II", raw, 16)
        if raw[:2] == b"\xff\xd8":
            off = 2
            while off + 9 < len(raw):
                if raw[off] != 0xFF:
                    off += 1
                    continue
                if raw[off + 1] in (0xC0, 0xC1, 0xC2):
                    h, w = struct.unpack_from(">HH", raw, off + 5)
                    return (w, h)
                off += 2 + struct.unpack_from(">H", raw, off + 2)[0]
        if raw[:4] == b"DDS ":
            h, w = struct.unpack_from("<II", raw, 12)
            return (w, h)
        return None


# --------------------------------------------------------------------------------------------
# Matrices (column-major, like glTF)
# --------------------------------------------------------------------------------------------

IDENTITY = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def mat_mul(a, b):
    return tuple(sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4)) for c in range(4)
                 for r in range(4))


def mat_det(m):
    return (m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9])
            + m[8] * (m[1] * m[6] - m[2] * m[5]))


def node_matrix(node):
    if "matrix" in node:
        return tuple(float(v) for v in node["matrix"])
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    r = (1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0.0,
         2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0.0,
         2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0.0,
         0.0, 0.0, 0.0, 1.0)
    sx, sy, sz = node.get("scale", (1.0, 1.0, 1.0))
    t = node.get("translation", (0.0, 0.0, 0.0))
    s = (sx, 0.0, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 0.0, sz, 0.0, t[0], t[1], t[2], 1.0)
    return mat_mul(s, r)


def xform(m, p):
    return (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
            m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14])


def xform_normal(m, n):
    """Direction by the inverse transpose, so non-uniform node scales keep normals true."""
    m00, m01, m02 = m[0], m[4], m[8]
    m10, m11, m12 = m[1], m[5], m[9]
    m20, m21, m22 = m[2], m[6], m[10]
    det = (m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20)
           + m02 * (m10 * m21 - m11 * m20))
    if abs(det) < 1e-20:
        return n
    k = 1.0 / det
    cx = k * ((m11 * m22 - m12 * m21) * n[0] + (m02 * m21 - m01 * m22) * n[1]
              + (m01 * m12 - m02 * m11) * n[2])
    cy = k * ((m12 * m20 - m10 * m22) * n[0] + (m00 * m22 - m02 * m20) * n[1]
              + (m02 * m10 - m00 * m12) * n[2])
    cz = k * ((m10 * m21 - m11 * m20) * n[0] + (m01 * m20 - m00 * m21) * n[1]
              + (m00 * m11 - m01 * m10) * n[2])
    length = math.sqrt(cx * cx + cy * cy + cz * cz)
    return (cx / length, cy / length, cz / length) if length > 1e-12 else n


# --------------------------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------------------------

class Prim:
    __slots__ = ("node_index", "node", "mesh", "index", "material", "material_name", "shader",
                 "slot", "bone", "cls", "matrix", "det", "positions", "normals", "uvs", "tris",
                 "attrs", "index_type", "mode", "aabb")


def split_slot(node_name):
    """('body', 'resource_root', 0) from '.../body_lod_0.xrsc@resource_root/model0'."""
    if "@" not in node_name:
        return node_name, "", None
    path, rest = node_name.split("@", 1)
    bone, _, model = rest.partition("/")
    return part_name(path), bone, int(model[5:]) if model.startswith("model") else None


def part_name(path):
    """Short part or material name: the last path step without .xrsc and _lod_N."""
    base = os.path.basename(path)
    if base.endswith(".xrsc"):
        base = base[:-5]
    if "_lod_" in base:
        base = base.split("_lod_")[0]
    parts = path.split("/")
    if len(parts) > 2 and parts[0] == "shared" and parts[1] == "resources":
        base = parts[2]
    return base


def short_name(node_name):
    """'body@resource_root/model0' for the carmodels exports; the name itself otherwise."""
    if "@" not in node_name:
        return node_name
    path, rest = node_name.split("@", 1)
    return part_name(path) + "@" + rest


def material_short(name):
    """'door_l0/shader25' for the carmodels exports; the name itself otherwise."""
    if ".xrsc/" not in name:
        return name
    path, shader = name.split(".xrsc/", 1)
    return part_name(path) + "/" + shader


def image_short(name):
    """'body/swatch_dkgray.dds/1138688' for the carmodels exports; the name itself otherwise."""
    for marker in (".dds/", ".xtl/", ".xtp/"):
        if marker in name:
            path, rest = name.split(marker, 1)
            return part_name(path) + "/" + marker[1:] + rest
    return name


def build_prims(glb):
    """Every triangle primitive with its vertices in world (file) space."""
    doc = glb.doc
    nodes = doc.get("nodes", [])
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", ()):
            parent[c] = i
    world = [None] * len(nodes)
    for i in range(len(nodes)):
        chain = []
        j = i
        while j is not None and world[j] is None:
            chain.append(j)
            j = parent.get(j)
        base = world[j] if j is not None and world[j] is not None else IDENTITY
        for k in reversed(chain):
            base = mat_mul(base, node_matrix(nodes[k]))
            world[k] = base
    materials = doc.get("materials", [])
    prims = []
    for i, n in enumerate(nodes):
        if "mesh" not in n:
            continue
        slot, bone, _ = split_slot(n.get("name", "node%d" % i))
        m = world[i]
        det = mat_det(m)
        for j, p in enumerate(doc["meshes"][n["mesh"]].get("primitives", ())):
            prim = Prim()
            prim.node_index, prim.node = i, n.get("name", "node%d" % i)
            prim.mesh, prim.index, prim.slot, prim.bone = n["mesh"], j, slot, bone
            prim.matrix, prim.det = m, det
            prim.material = p.get("material")
            mat = materials[prim.material] if prim.material is not None else None
            prim.material_name = mat.get("name", "") if mat else ""
            prim.shader = ((mat.get("extras") or {}).get("sourceShader") if mat else None) or ""
            prim.cls = classify(slot, prim.shader, part_name(prim.material_name), prim.node)
            prim.mode = MODES.get(p.get("mode", 4), str(p.get("mode")))
            prim.attrs = {}
            pos = glb.accessor(p["attributes"]["POSITION"])
            prim.positions = [xform(m, q) for q in pos]
            nrm = p["attributes"].get("NORMAL")
            prim.normals = [xform_normal(m, q) for q in glb.accessor(nrm)] if nrm is not None else None
            uv = p["attributes"].get("TEXCOORD_0")
            prim.uvs = glb.accessor(uv) if uv is not None else None
            for k, a in p["attributes"].items():
                acc = doc["accessors"][a]
                prim.attrs[k] = (acc["type"], acc["componentType"], acc["count"],
                                 bool(acc.get("normalized")))
            if "indices" in p:
                prim.index_type = doc["accessors"][p["indices"]]["componentType"]
                flat = [int(c) for r in glb.accessor(p["indices"]) for c in r]
            else:
                prim.index_type = None
                flat = list(range(len(pos)))
            prim.tris = [(flat[k], flat[k + 1], flat[k + 2]) for k in range(0, len(flat) - 2, 3)]
            if prim.mode == "TRIANGLES" and det < 0:
                prim.tris = [(a_, c_, b_) for a_, b_, c_ in prim.tris]
            xs = [q[0] for q in prim.positions]
            ys = [q[1] for q in prim.positions]
            zs = [q[2] for q in prim.positions]
            prim.aabb = ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))) if xs else None
            prims.append(prim)
    return prims, world


def visible_triangles(tris, res=0.004):
    """Indices of the triangles that are the nearest surface at some 4 mm cell when the car is
    seen from both sides, from above and from both ends: its outside. The cabin, the floor pan
    and hidden structure are always behind something and drop out, which is what lets two models
    with different part layouts be compared surface to surface. A triangle too small to cover a
    cell centre (a finely tessellated lamp, a badge) stays when it lies on the nearest surface
    of the cell its centre falls in."""
    def side(x, y, z):
        return (x, y)

    def top(x, y, z):
        return (x, z)

    def end(x, y, z):
        return (z, y)

    seen = set()
    for project, axis, sign in ((side, 2, 1.0), (side, 2, -1.0), (top, 1, 1.0),
                                (end, 0, 1.0), (end, 0, -1.0)):
        uv = [project(*v) for t in tris for v in t]
        u0, v0 = min(p[0] for p in uv), min(p[1] for p in uv)
        w = int((max(p[0] for p in uv) - u0) / res) + 1
        h = int((max(p[1] for p in uv) - v0) / res) + 1
        depth = [-1e30] * (w * h)
        index = [-1] * (w * h)
        for ti, (a, b, c) in enumerate(tris):
            ua, va = project(*a)
            ub, vb = project(*b)
            uc, vc = project(*c)
            area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
            if abs(area) < 1e-14:
                continue
            inv = 1.0 / area
            da, db, dc = a[axis] * sign, b[axis] * sign, c[axis] * sign
            i0 = max(0, int((min(ua, ub, uc) - u0) / res))
            i1 = min(w - 1, int((max(ua, ub, uc) - u0) / res))
            j0 = max(0, int((min(va, vb, vc) - v0) / res))
            j1 = min(h - 1, int((max(va, vb, vc) - v0) / res))
            for i in range(i0, i1 + 1):
                u = u0 + (i + 0.5) * res
                for j in range(j0, j1 + 1):
                    v = v0 + (j + 0.5) * res
                    l0 = ((uc - ub) * (v - vb) - (vc - vb) * (u - ub)) * inv  # weight of a
                    l1 = ((ua - uc) * (v - vc) - (va - vc) * (u - uc)) * inv  # weight of b
                    l2 = ((ub - ua) * (v - va) - (vb - va) * (u - ua)) * inv  # weight of c
                    if l0 >= 0 and l1 >= 0 and l2 >= 0:
                        k = j * w + i
                        d = l0 * da + l1 * db + l2 * dc
                        if d > depth[k]:
                            depth[k] = d
                            index[k] = ti
        seen.update(i for i in index if i >= 0)
        for ti, (a, b, c) in enumerate(tris):
            if ti in seen:
                continue
            ua, va = project(*a)
            ub, vb = project(*b)
            uc, vc = project(*c)
            i = int(((ua + ub + uc) / 3.0 - u0) / res)
            j = int(((va + vb + vc) / 3.0 - v0) / res)
            if 0 <= i < w and 0 <= j < h:
                d = (a[axis] + b[axis] + c[axis]) * sign / 3.0
                if d >= depth[j * w + i] - res:
                    seen.add(ti)
    return seen


# --------------------------------------------------------------------------------------------
# Model: a GLB measured as a car
# --------------------------------------------------------------------------------------------

class Model:
    def __init__(self, path, frame="negz", label=None):
        self.path = path
        self.label = label or os.path.basename(path)
        self.frame = frame
        self.glb = Glb(path)
        self.prims, self.world = build_prims(self.glb)
        self.scale = 1.0
        self.wheels = self.find_wheels()
        self.wheelbase = None
        self.axles, self.track, self.tire_radius, self.tire_width = {}, {}, {}, {}
        self.align()
        self.body_tris = []   # exterior triangles in car space, door mirrors left out
        self.shape_tris = []  # exterior + tyres + rims: what the eye reads as the car
        self.low_tris = []    # everything but wheels and interior: for the lowest body point
        self.mirror_verts = []
        self.shoulder_half_width = 0.0
        self.build_shapes()

    # -- frames -------------------------------------------------------------------------------
    def to_car(self, p):
        x, y, z = FRAMES[self.frame](*p)
        return ((x - self.origin[0]) * self.scale, (y - self.origin[1]) * self.scale,
                (z - self.origin[2]) * self.scale)

    def to_car_direction(self, n):
        """A normal or other direction into the car frame: the same rotation as to_car, no
        origin, back to unit length."""
        x, y, z = FRAMES[self.frame](*n)
        length = math.sqrt(x * x + y * y + z * z) or 1.0
        return (x / length, y / length, z / length)

    def set_scale(self, scale):
        if scale != self.scale:
            self.scale = scale
            self.build_shapes()

    # -- wheels -------------------------------------------------------------------------------
    def find_wheels(self):
        """Wheel centres from extras.wheels, else from the bounds of wheel-like nodes (file frame)."""
        found = []
        seen = set()
        extras = self.glb.doc.get("extras") or {}
        listed = extras.get("wheels")
        for w in (listed if isinstance(listed, list) else ()):
            t = w.get("translation")
            if not t:
                continue
            key = tuple(round(c, 3) for c in t)
            if key in seen:
                continue  # the carmodels exports list the rim and the tyre of one axle twice
            seen.add(key)
            sizing = w.get("sizing") or {}
            found.append({"bone": w.get("bone") or w.get("slot") or "", "centre": tuple(t),
                          "lo": None, "hi": None,
                          "tire_radius": sizing.get("tire_radius"), "width": sizing.get("width")})
        if not found:
            # Tyres define the wheels; rims, calipers and brakes join the tyre they sit in.
            tyres, others = defaultdict(list), defaultdict(list)
            for p in self.prims:
                if p.cls == "rubber" and (tokens(p.slot, p.node) & TYRE_TOKENS or "axl_" in p.node.lower()):
                    tyres[p.node].append(p)
                elif p.cls == "rim" and (tokens(p.slot, p.node) & RIM_TOKENS or "axl_" in p.node.lower()):
                    others[p.node].append(p)
            if not tyres:
                tyres, others = others, {}
            for node, ps in tyres.items():
                lo = [min(p.aabb[0][k] for p in ps) for k in range(3)]
                hi = [max(p.aabb[1][k] for p in ps) for k in range(3)]
                found.append({"bone": node, "centre": tuple((lo[k] + hi[k]) * 0.5 for k in range(3)),
                              "lo": lo, "hi": hi, "tire_radius": None, "width": None})
            for node, ps in others.items():
                lo = [min(p.aabb[0][k] for p in ps) for k in range(3)]
                hi = [max(p.aabb[1][k] for p in ps) for k in range(3)]
                centre = tuple((lo[k] + hi[k]) * 0.5 for k in range(3))
                for w in found:
                    if all(abs(w["centre"][k] - centre[k]) < 0.3 for k in range(3)):
                        w["lo"] = [min(w["lo"][k], lo[k]) for k in range(3)]
                        w["hi"] = [max(w["hi"][k], hi[k]) for k in range(3)]
                        break
        permute = FRAMES[self.frame]
        for w in found:
            w["centre"] = permute(*w["centre"])
            if w["lo"] is not None:
                w["lo"], w["hi"] = permute(*w["lo"]), permute(*w["hi"])
        return found

    def align(self):
        """Puts the origin at the mid-wheelbase on the ground; +X points to the front axle."""
        wheels = self.wheels
        if len(wheels) >= 2:
            xs = sorted(w["centre"][0] for w in wheels)
            gap, split = 0.0, None
            for a_, b_ in zip(xs, xs[1:]):
                if b_ - a_ > gap:
                    gap, split = b_ - a_, 0.5 * (a_ + b_)
            if split is None:
                split = 0.5 * (xs[0] + xs[-1])
            front = [w for w in wheels if w["centre"][0] > split]
            rear = [w for w in wheels if w["centre"][0] <= split]
            if not front or not rear:
                front, rear = wheels[:len(wheels) // 2], wheels[len(wheels) // 2:]
            fx = sum(w["centre"][0] for w in front) / len(front)
            rx = sum(w["centre"][0] for w in rear) / len(rear)
            if fx < rx:
                front, rear, fx, rx = rear, front, rx, fx
            zc = 0.5 * (sum(w["centre"][2] for w in front) / len(front)
                        + sum(w["centre"][2] for w in rear) / len(rear))
            ground = min((w["lo"][1] for w in wheels if w["lo"]), default=None)
            if ground is None:
                rubber = [FRAMES[self.frame](*q)[1] for p in self.prims if p.cls == "rubber"
                          for q in p.positions]
                ground = min(rubber) if rubber else 0.0
            self.origin = (0.5 * (fx + rx), ground, zc)
            self.wheelbase = fx - rx
            for axle, group in (("front", front), ("rear", rear)):
                zs = [w["centre"][2] - zc for w in group]
                self.track[axle] = (max(zs) - min(zs)) if len(zs) > 1 else 2 * abs(zs[0])
                self.axles[axle] = fx if axle == "front" else rx
                for w in group:
                    if w["tire_radius"] is None and w["hi"] is not None:
                        w["tire_radius"] = 0.5 * (w["hi"][1] - w["lo"][1])
                    if w["width"] is None and w["hi"] is not None:
                        w["width"] = abs(w["hi"][2] - w["lo"][2])
                    if w["tire_radius"] and axle not in self.tire_radius:
                        self.tire_radius[axle] = w["tire_radius"]
                    if w["width"] and axle not in self.tire_width:
                        self.tire_width[axle] = w["width"]
        else:
            permute = FRAMES[self.frame]
            corners = [permute(*p.aabb[k]) for p in self.prims if p.aabb for k in (0, 1)]
            lo = [min(c[k] for c in corners) for k in range(3)]
            hi = [max(c[k] for c in corners) for k in range(3)]
            self.origin = (0.5 * (lo[0] + hi[0]), lo[1], 0.5 * (lo[2] + hi[2]))

    # -- shapes -------------------------------------------------------------------------------
    def build_shapes(self):
        """Triangles in car space. `skin_tris` is what the eye can reach from outside (seen from
        both sides, above and both ends), `body_tris` the skin without the door mirrors,
        `shape_tris` the body plus tyres and rims, `low_tris` the lowest body structure."""
        to_car = self.to_car
        candidates, wheel_tris, low = [], [], []
        for p in self.prims:
            if p.cls == "interior" or not p.tris:
                continue
            pts = [to_car(q) for q in p.positions]
            tris = [(pts[a], pts[b], pts[c]) for a, b, c in p.tris]
            if p.cls in ("rim", "rubber"):
                wheel_tris.extend(tris)
                continue
            candidates.extend(tris)
            if p.cls != "metal":
                low.extend(tris)
        keep = visible_triangles(candidates)
        self.skin_tris = [candidates[i] for i in sorted(keep)]
        self.culled = len(candidates) - len(self.skin_tris)
        cand = tri_verts(self.skin_tris)
        # The shoulder is a robust width of the lower door skin: the 90th percentile of the
        # widest point per 5 cm station. Door mirrors stand proud of it above the belt line;
        # they are reported on their own and left out of the body's width.
        side = defaultdict(list)
        for c in cand:
            if 0.30 <= c[1] <= 0.60:
                side[round(c[0] / 0.05)].append(abs(c[2]))
        self.shoulder_half_width = quantile(sorted(max(v) for v in side.values() if len(v) >= 5), 0.9)
        mirror = {c for c in cand if c[1] > 0.60 and abs(c[2]) > self.shoulder_half_width + 0.008}
        self.mirror_verts = sorted(mirror)
        self.body_tris = [t for t in self.skin_tris
                          if not (t[0] in mirror or t[1] in mirror or t[2] in mirror)]
        self.shape_tris = self.body_tris + wheel_tris
        self.low_tris = low


# --------------------------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------------------------

def tri_verts(tris):
    return {v for t in tris for v in t}


def bounds(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def quantile(values, q):
    if not values:
        return float("nan")
    return values[min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))]


def edge_stats(tris):
    """Vertices, edges, valence and edge lengths of a triangle soup: the wireframe itself."""
    verts = {}
    edges = Counter()
    lengths = []
    for a, b, c in tris:
        ia = verts.setdefault(a, len(verts))
        ib = verts.setdefault(b, len(verts))
        ic = verts.setdefault(c, len(verts))
        for u, v, pu, pv in ((ia, ib, a, b), (ib, ic, b, c), (ic, ia, c, a)):
            edges[(u, v) if u < v else (v, u)] += 1
            lengths.append(math.dist(pu, pv))
    lengths.sort()
    use = Counter(edges.values())
    return {"vertices": len(verts), "triangles": len(tris), "edges": len(edges),
            "boundary": use.get(1, 0), "manifold": use.get(2, 0),
            "nonmanifold": sum(n for k, n in use.items() if k > 2),
            "edge_mean": sum(lengths) / len(lengths) if lengths else 0.0,
            "edge_median": quantile(lengths, 0.5), "edge_p05": quantile(lengths, 0.05),
            "edge_p95": quantile(lengths, 0.95), "edge_max": lengths[-1] if lengths else 0.0}


def normal_agreement(prims):
    """(agreeing, total) vertex normals against their triangle's winding (> 0 dot)."""
    agree = total = 0
    for p in prims:
        if not p.normals or not p.tris:
            continue
        pos, nrm = p.positions, p.normals
        for a, b, c in p.tris:
            pa, pb, pc = pos[a], pos[b], pos[c]
            ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
            vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            for i in (a, b, c):
                n = nrm[i]
                total += 1
                if n[0] * nx + n[1] * ny + n[2] * nz > 0:
                    agree += 1
    return agree, total


def symmetry(points, tol=0.001):
    """Share of vertices with a partner mirrored across the centre plane z = 0."""
    grid = defaultdict(list)
    for p in points:
        grid[(round(p[0] / 0.02), round(p[1] / 0.02))].append(p[2])
    hit = 0
    for p in points:
        for z in grid.get((round(p[0] / 0.02), round(p[1] / 0.02)), ()):
            if abs(z + p[2]) <= tol:
                hit += 1
                break
    return hit / len(points) if points else float("nan")


def vehicle_dims(model):
    pts = tri_verts(model.body_tris)
    dims = {}
    if not pts:
        return dims
    lo, hi = bounds(pts)
    k = model.scale
    cabin = [p[1] for p in pts if -0.9 <= p[0] <= 0.5]
    low = tri_verts(model.low_tris)
    dims.update({
        "length": hi[0] - lo[0], "width": 2 * max(abs(lo[2]), abs(hi[2])), "height": hi[1],
        "roof": max(cabin) if cabin else float("nan"), "min_x": lo[0], "max_x": hi[0],
        "front_overhang": hi[0] - model.axles.get("front", 0.0) * k,
        "rear_overhang": model.axles.get("rear", 0.0) * k - lo[0],
        "clearance": min(p[1] for p in low) if low else float("nan"),
        "wheelbase": (model.wheelbase or float("nan")) * k,
        "track_front": model.track.get("front", float("nan")) * k,
        "track_rear": model.track.get("rear", float("nan")) * k,
        "tyre_radius_front": model.tire_radius.get("front", float("nan")) * k,
        "tyre_radius_rear": model.tire_radius.get("rear", float("nan")) * k,
        "tyre_width_front": model.tire_width.get("front", float("nan")) * k,
        "tyre_width_rear": model.tire_width.get("rear", float("nan")) * k,
    })
    if model.mirror_verts:
        mz = max(abs(p[2]) for p in model.mirror_verts)
        mx = [p[0] for p in model.mirror_verts]
        dims["mirror_span"] = 2 * mz
        dims["mirror_x"] = (min(mx), max(mx))
    return dims


DIM_ROWS = [
    ("length", "overall length"), ("width", "width, mirrors off"), ("height", "height, top of body"),
    ("roof", "roof over the cabin"), ("wheelbase", "wheelbase"), ("track_front", "track, front"),
    ("track_rear", "track, rear"), ("front_overhang", "overhang, front"),
    ("rear_overhang", "overhang, rear"), ("clearance", "lowest body point"),
    ("tyre_radius_front", "tyre radius, front"), ("tyre_radius_rear", "tyre radius, rear"),
    ("tyre_width_front", "tyre width, front"), ("tyre_width_rear", "tyre width, rear"),
    ("mirror_span", "mirror-to-mirror span"),
]

BANDS = ((0.30, 0.50), (0.50, 0.70), (0.70, 0.90), (0.90, 1.10))
SECTION_KEYS = ("roof", "width", "w0", "w1", "w2", "w3", "floor")


def sections(tris, step=0.05, span=2.5):
    """One cross-section per station: roof, lowest point, widest |z| and |z| per height band."""
    count = int(round(2 * span / step)) + 1
    stations = [round(-span + i * step, 6) for i in range(count)]
    buckets = [[] for _ in stations]
    for t in tris:
        x0 = min(t[0][0], t[1][0], t[2][0])
        x1 = max(t[0][0], t[1][0], t[2][0])
        i0 = max(0, int(math.ceil((x0 + span) / step - 1e-9)))
        i1 = min(count - 1, int((x1 + span) / step + 1e-9))
        for i in range(i0, i1 + 1):
            buckets[i].append(t)
    out = []
    for i, x in enumerate(stations):
        roof = floor = width = None
        band = [0.0] * len(BANDS)
        for a, b, c in buckets[i]:
            pts = []
            for p, q in ((a, b), (b, c), (c, a)):
                dp, dq = p[0] - x, q[0] - x
                if (dp <= 0 < dq) or (dq <= 0 < dp):
                    t_ = dp / (dp - dq)
                    pts.append((p[1] + t_ * (q[1] - p[1]), p[2] + t_ * (q[2] - p[2])))
            if len(pts) < 2:
                continue
            (y0, z0), (y1, z1) = pts[0], pts[-1]
            az0, az1 = abs(z0), abs(z1)
            roof = y0 if roof is None else max(roof, y0, y1)
            floor = y0 if floor is None else min(floor, y0, y1)
            width = az0 if width is None else max(width, az0, az1)
            # The segment may cross a band diagonally, so sample it every centimetre.
            n = 1 + int(math.hypot(y1 - y0, z1 - z0) / 0.01)
            for s in range(n + 1):
                f = s / n
                y = y0 + f * (y1 - y0)
                az = az0 + f * (az1 - az0)
                for bi, (b0, b1) in enumerate(BANDS):
                    if b0 <= y < b1:
                        if az > band[bi]:
                            band[bi] = az
                        break
        if roof is None:
            out.append(None)
            continue
        row = {"x": x, "roof": roof, "floor": floor, "width": width}
        for bi in range(len(BANDS)):
            row["w%d" % bi] = band[bi]
        out.append(row)
    return out


def point_triangle_distance(p, a, b, c):
    """Closest Point on Triangle (Ericson, Real-Time Collision Detection), squared-free."""
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    apx, apy, apz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0 and d2 <= 0:
        return math.sqrt(apx * apx + apy * apy + apz * apz)
    bpx, bpy, bpz = p[0] - b[0], p[1] - b[1], p[2] - b[2]
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0 and d4 <= d3:
        return math.sqrt(bpx * bpx + bpy * bpy + bpz * bpz)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return math.sqrt((apx - v * abx) ** 2 + (apy - v * aby) ** 2 + (apz - v * abz) ** 2)
    cpx, cpy, cpz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0 and d5 <= d6:
        return math.sqrt(cpx * cpx + cpy * cpy + cpz * cpz)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return math.sqrt((apx - w * acx) ** 2 + (apy - w * acy) ** 2 + (apz - w * acz) ** 2)
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return math.sqrt((bpx + w * (cpx - bpx)) ** 2 + (bpy + w * (cpy - bpy)) ** 2
                         + (bpz + w * (cpz - bpz)) ** 2)
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    return math.sqrt((apx - v * abx - w * acx) ** 2 + (apy - v * aby - w * acy) ** 2
                     + (apz - v * abz - w * acz) ** 2)


class TriangleGrid:
    """Uniform grid over a triangle soup for nearest-surface queries."""

    def __init__(self, tris, cell=0.08):
        self.tris = tris
        self.cell = cell
        self.grid = defaultdict(list)
        floor = math.floor
        for ti, (a, b, c) in enumerate(tris):
            x0, x1 = floor(min(a[0], b[0], c[0]) / cell), floor(max(a[0], b[0], c[0]) / cell)
            y0, y1 = floor(min(a[1], b[1], c[1]) / cell), floor(max(a[1], b[1], c[1]) / cell)
            z0, z1 = floor(min(a[2], b[2], c[2]) / cell), floor(max(a[2], b[2], c[2]) / cell)
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    for iz in range(z0, z1 + 1):
                        self.grid[(ix, iy, iz)].append(ti)

    def nearest(self, p):
        cell = self.cell
        cx, cy, cz = math.floor(p[0] / cell), math.floor(p[1] / cell), math.floor(p[2] / cell)
        grid, tris = self.grid, self.tris
        best = float("inf")
        for ring in range(1, 80):
            for ix in range(cx - ring, cx + ring + 1):
                for iy in range(cy - ring, cy + ring + 1):
                    for iz in range(cz - ring, cz + ring + 1):
                        if ring > 1 and abs(ix - cx) < ring and abs(iy - cy) < ring and abs(iz - cz) < ring:
                            continue
                        for ti in grid.get((ix, iy, iz), ()):
                            a, b, c = tris[ti]
                            d = point_triangle_distance(p, a, b, c)
                            if d < best:
                                best = d
            if best <= (ring - 1) * cell:
                break
        return best


REGIONS = (("nose", 1.40, 9.0), ("front fenders and hood", 0.50, 1.40), ("cabin", -0.50, 0.50),
           ("rear quarter and hatch", -1.50, -0.50), ("tail", -9.0, -1.50))


def region_of(x):
    for name, lo, hi in REGIONS:
        if lo <= x < hi:
            return name
    return "cabin"


def summarise(values):
    if not values:
        return {"n": 0}
    values = sorted(values)
    return {"n": len(values), "mean": sum(values) / len(values), "median": quantile(values, 0.5),
            "p90": quantile(values, 0.9), "max": values[-1]}


def deviation(model_from, model_to, max_samples=24000):
    """Distance from each of `model_from`'s exterior vertices to `model_to`'s exterior surface,
    summarised per body region and per surface class."""
    grid = TriangleGrid(model_to.body_tris)
    cls_of = {}
    for p in model_from.prims:
        if p.cls in EXTERIOR:
            for v in p.positions:
                cls_of[model_from.to_car(v)] = p.cls
    samples = sorted(tri_verts(model_from.body_tris))
    stride = max(1, len(samples) // max_samples)
    per_region = defaultdict(list)
    per_class = defaultdict(list)
    for v in samples[::stride]:
        d = grid.nearest(v)
        per_region[region_of(v[0])].append(d)
        per_class[cls_of.get(v, "?")].append(d)
    per_region["all"] = [d for ds in per_region.values() for d in ds]
    return ({k: summarise(v) for k, v in per_region.items()},
            {k: summarise(v) for k, v in per_class.items()})


# --------------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------------

def fmt(v, digits=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return ("%." + str(digits) + "f") % v


def table(headers, rows, align=None):
    align = align or ["<"] * len(headers)
    cells = [[str(c) for c in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in cells:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    out = []
    for vals in [headers] + cells:
        out.append("  ".join((("%-" if align[i] == "<" else "%") + str(widths[i]) + "s") % v
                             for i, v in enumerate(vals)).rstrip())
    return "\n".join(out)


def report_container(g):
    doc = g.doc
    print("== %s" % g.path)
    print("file        %d bytes, %d chunk(s): %s" % (
        g.size, len(g.chunks),
        ", ".join("%s %d" % ({0x4E4F534A: "JSON", 0x004E4942: "BIN"}.get(t, "%08x" % t), n)
                  for t, _, n in g.chunks)))
    asset = doc.get("asset", {})
    print("asset       glTF %s, generator %s" % (asset.get("version"), asset.get("generator")))
    if doc.get("extensionsUsed"):
        print("extensions  used %s%s" % (", ".join(doc["extensionsUsed"]),
                                        ", required " + ", ".join(doc["extensionsRequired"])
                                        if doc.get("extensionsRequired") else ""))
    extras = doc.get("extras") or {}
    if extras:
        brief = [k for k in extras if not isinstance(extras[k], (list, dict))]
        print("extras      " + ", ".join("%s=%s" % (k, json.dumps(extras[k])[:60]) for k in brief[:10]))
        print("            parts=%d wheels=%d sources=%d" % (len(extras.get("parts", ())),
                                                           len(extras.get("wheels", ())),
                                                           len(extras.get("sources", ()))))
        for line in extras.get("claim_limits", ()):
            print("  limit     %s" % line)
    print("scene       %s, %d node(s), %d mesh(es), %d material(s), %d accessor(s), %d buffer view(s)" % (
        doc.get("scene", 0), len(doc.get("nodes", ())), len(doc.get("meshes", ())),
        len(doc.get("materials", ())), len(doc.get("accessors", ())), len(doc.get("bufferViews", ()))))
    for b in doc.get("buffers", ()):
        if "uri" in b:
            print("buffer      %d bytes from %s" % (b.get("byteLength", 0), b["uri"][:60]))
    referenced = sum(bv.get("byteLength", 0) for bv in doc.get("bufferViews", ()))
    if g.bin:
        print("bin chunk   %d bytes, %d referenced by buffer views (%.1f%%)" % (
            len(g.bin), referenced, 100.0 * referenced / len(g.bin)))
    if doc.get("skins") or doc.get("animations"):
        print("skins %d, animations %d" % (len(doc.get("skins", ())), len(doc.get("animations", ()))))
    print()


def report_nodes(g, prims):
    print("== nodes (world bounds from node matrices)")
    by_node = defaultdict(list)
    for p in prims:
        by_node[p.node_index].append(p)
    rows = []
    for i, n in enumerate(g.doc.get("nodes", ())):
        ps = by_node.get(i)
        if ps:
            lo = [min(p.aabb[0][k] for p in ps) for k in range(3)]
            hi = [max(p.aabb[1][k] for p in ps) for k in range(3)]
            size = " x ".join("%.3f" % (hi[k] - lo[k]) for k in range(3))
            at = "(%.3f, %.3f, %.3f)" % tuple((lo[k] + hi[k]) / 2 for k in range(3))
            tris = sum(len(p.tris) for p in ps)
        else:
            size, at, tris = "", "", 0
        if "matrix" in n:
            pose = "matrix"
        else:
            pose = " ".join("%s=%s" % (k, json.dumps([round(v, 4) for v in n[k]]))
                            for k in ("translation", "rotation", "scale") if k in n) or "identity"
        rows.append(("%d" % i, short_name(n.get("name") or ""), "mesh %s" % n.get("mesh", "-"),
                     pose[:60], tris, size, at))
    print(table(["#", "name", "mesh", "pose", "tris", "world size (m)", "centre"], rows,
                [">", "<", "<", "<", ">", "<", "<"]))
    print()


def report_prims(g, prims):
    print("== primitives")
    rows = []
    for p in prims:
        attrs = ", ".join("%s:%s×%d%s" % (k, CTYPES[v[1]], v[2], "n" if v[3] else "")
                          for k, v in p.attrs.items())
        rows.append((short_name(p.node), "%d.%d" % (p.mesh, p.index), p.mode[:7],
                     material_short(p.material_name), p.shader[:18], p.cls, attrs[:70],
                     {5121: "u8", 5123: "u16", 5125: "u32", None: "none"}[p.index_type], len(p.tris)))
    print(table(["node", "mesh", "mode", "material", "shader", "class", "attributes", "idx", "tris"],
                rows, ["<", ">", "<", "<", "<", "<", "<", "<", ">"]))
    print()


def report_materials(g):
    mats = g.doc.get("materials", ())
    print("== materials (%d)" % len(mats))
    rows = []
    for i, m in enumerate(mats):
        pbr = m.get("pbrMetallicRoughness", {})
        bc = pbr.get("baseColorFactor", (1, 1, 1, 1))
        tex = ["%s=%d" % (k[:5], v["index"]) for k, v in pbr.items()
               if isinstance(v, dict) and "index" in v]
        other = [k for k in m if k.endswith("Texture") or k.startswith("KHR_")]
        rows.append(("%d" % i, material_short(m.get("name", "")), (m.get("extras") or {}).get("sourceShader", ""),
                     "(%.2f, %.2f, %.2f, %.2f)" % tuple(bc), pbr.get("metallicFactor", 1),
                     pbr.get("roughnessFactor", 1), m.get("alphaMode", "OPAQUE"),
                     "yes" if m.get("doubleSided") else "no", ",".join(tex)[:40],
                     ",".join(other)[:40]))
    print(table(["#", "name", "shader", "base colour", "met", "rough", "alpha", "2-sided",
                 "textures", "other maps"], rows, [">", "<", "<", "<", ">", ">", "<", "<", "<", "<"]))
    print()


def report_textures(g):
    doc = g.doc
    print("== textures and images")
    if not doc.get("images"):
        print("none\n")
        return
    rows = []
    for i, im in enumerate(doc["images"]):
        size = g.image_size(i)
        bv = doc["bufferViews"][im["bufferView"]] if "bufferView" in im else None
        used = sum(1 for m in doc.get("materials", ()) for k, v in m.items()
                   if isinstance(v, dict) and "index" in v and doc.get("textures")
                   and doc["textures"][v["index"]].get("source") == i)
        rows.append(("%d" % i, image_short(im.get("name", "")), im.get("mimeType", ""),
                     "%dx%d" % size if size else "?", bv["byteLength"] if bv else 0, used))
    print(table(["#", "name", "mime", "pixels", "bytes", "materials"], rows,
                [">", "<", "<", "<", ">", ">"]))
    for i, s in enumerate(doc.get("samplers", ())):
        print("sampler %d  %s" % (i, json.dumps(s)))
    print()


def report_accessors(g):
    doc = g.doc
    print("== accessors and buffer views")
    comps = Counter()
    types = Counter()
    norm = sparse = minmax = strided = 0
    for a in doc.get("accessors", ()):
        comps[CTYPES[a["componentType"]]] += 1
        types[a["type"]] += 1
        norm += bool(a.get("normalized"))
        sparse += "sparse" in a
        minmax += "min" in a and "max" in a
    for bv in doc.get("bufferViews", ()):
        strided += "byteStride" in bv
    print("%d accessors: %s; %s; %d normalized, %d sparse, %d with min/max; "
          "%d buffer views, %d strided\n" % (
              len(doc.get("accessors", ())), ", ".join("%s x%d" % kv for kv in sorted(comps.items())),
              ", ".join("%s x%d" % kv for kv in sorted(types.items())), norm, sparse, minmax,
              len(doc.get("bufferViews", ())), strided))


def class_tris(model, cls):
    return [(p.positions[a], p.positions[b], p.positions[c]) for p in model.prims if p.cls == cls
            for a, b, c in p.tris]


def report_geometry(model):
    print("== geometry of %s" % model.label)
    rows = []
    for cls in CLASSES:
        ps = [p for p in model.prims if p.cls == cls]
        tris = class_tris(model, cls)
        if not tris:
            continue
        es = edge_stats(tris)
        agree, total = normal_agreement(ps)
        rows.append((cls, len(ps), es["triangles"], es["vertices"], es["edges"], es["edge_median"],
                     es["edge_p95"], 100.0 * es["manifold"] / max(1, es["edges"]),
                     100.0 * agree / total if total else float("nan")))
    print(table(["class", "prims", "tris", "verts", "edges", "edge median", "edge p95", "2-face %",
                 "normals agree %"],
                [(r[0],) + tuple(fmt(v) if isinstance(v, float) else v for v in r[1:]) for r in rows],
                ["<", ">", ">", ">", ">", ">", ">", ">", ">"]))
    all_tris = [t for cls in CLASSES for t in class_tris(model, cls)]
    es = edge_stats(all_tris)
    agree, total = normal_agreement(model.prims)
    sym = symmetry(tri_verts(model.body_tris))
    print("all: %d triangles, %d welded vertices, %d edges (%d boundary, %d shared by two faces, "
          "%d by three or more); edge length median %.3f, p95 %.3f, max %.3f m; vertex normals "
          "agree with winding %.1f%%; skin mirror symmetry %.1f%%" % (
              es["triangles"], es["vertices"], es["edges"], es["boundary"], es["manifold"],
              es["nonmanifold"], es["edge_median"], es["edge_p95"], es["edge_max"],
              100.0 * agree / total if total else 0.0, 100.0 * sym))
    print("outside skin: %d triangles reach the eye from the sides, top or ends; %d body triangles "
          "(cabin, floor pan, hidden structure) are always behind them; shoulder half-width %.3f m; "
          "%d door-mirror vertices set apart\n" % (
              len(model.skin_tris), model.culled, model.shoulder_half_width,
              len(model.mirror_verts)))


def report_vehicle(model):
    print("== %s as a car (X forward, Y up, Z right; origin at the mid-wheelbase on the ground)"
          % model.label)
    if model.wheels:
        print("wheels       " + "; ".join("%s at (%.3f, %.3f, %.3f)%s%s" % (
            w["bone"], w["centre"][0] - model.origin[0], w["centre"][1] - model.origin[1],
            w["centre"][2] - model.origin[2],
            ", r=%.3f" % w["tire_radius"] if w.get("tire_radius") else "",
            ", w=%.3f" % w["width"] if w.get("width") else "") for w in model.wheels))
    else:
        print("wheels       none found (no extras.wheels, no wheel-like nodes)")
    dims = vehicle_dims(model)
    for key, label in DIM_ROWS:
        if key in dims:
            print("%-28s %s m" % (label, fmt(dims[key])))
    if "mirror_x" in dims:
        print("%-28s x %.3f..%.3f m, tip at |z| %.3f" % ("door mirrors", dims["mirror_x"][0],
                                                        dims["mirror_x"][1], dims["mirror_span"] / 2))
    print()
    print("-- parts in car frame (metres from the origin)")
    rows = []
    by_slot = defaultdict(list)
    for p in model.prims:
        by_slot[(p.slot, p.bone)].append(p)
    for (slot, bone), ps in sorted(by_slot.items(), key=lambda kv: -sum(len(p.tris) for p in kv[1])):
        pts = {model.to_car(q) for p in ps for q in p.positions}
        if not pts:
            continue
        lo, hi = bounds(pts)
        classes = Counter()
        for p in ps:
            classes[p.cls] += len(p.tris)
        rows.append((slot, bone[:22], len(ps), sum(len(p.tris) for p in ps), len(pts),
                     "%.2f..%.2f" % (lo[0], hi[0]), "%.2f..%.2f" % (lo[1], hi[1]),
                     "%.2f..%.2f" % (lo[2], hi[2]),
                     " ".join("%s:%d" % (c, n) for c, n in classes.most_common(4))))
    print(table(["part", "bone", "prims", "tris", "verts", "x", "y", "z", "classes"], rows,
                ["<", "<", ">", ">", ">", "<", "<", "<", "<"]))
    print()
    return dims


def report_sections(model, secs, every=2):
    step = secs[1]["x"] - secs[0]["x"] if secs[1] and secs[0] else 0.05
    print("-- cross-sections every %.2f m of the outside skin, mirrors off: roof, widest |z|, "
          "|z| by height band (m), lowest point" % step)
    rows = []
    for s in secs[::every]:
        if s is None:
            continue
        rows.append(("x=%+.2f" % s["x"], fmt(s["roof"]), fmt(s["width"]), fmt(s["w0"]), fmt(s["w1"]),
                     fmt(s["w2"]), fmt(s["w3"]), fmt(s["floor"])))
    print(table(["station", "roof y", "max|z|", "|z| .30-.50", "|z| .50-.70", "|z| .70-.90",
                 "|z| .90-1.10", "lowest y"], rows, ["<"] + [">"] * 7))
    print()


def scan(model, verbose=True):
    report_container(model.glb)
    if verbose:
        report_nodes(model.glb, model.prims)
        report_prims(model.glb, model.prims)
        report_materials(model.glb)
        report_textures(model.glb)
        report_accessors(model.glb)
    report_geometry(model)
    dims = report_vehicle(model)
    secs = sections(model.body_tris)
    report_sections(model, secs)
    return {"dims": dims, "sections": secs}


# --------------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------------

def compare(model, ours, step, scale=True):
    """`model` is the one under study; `ours` is ours. Both sit on their wheelbase."""
    factor = 1.0
    if scale and model.wheelbase and ours.wheelbase:
        factor = ours.wheelbase / model.wheelbase
        native = model.wheelbase
        model.set_scale(factor)
    print("== %s against %s" % (model.label, ours.label))
    print("frames       %s / %s; each origin at its mid-wheelbase on the ground" % (model.frame, ours.frame))
    if factor != 1.0:
        print("scale        %s x %.5f so its %.3f m wheelbase matches our %.3f m (--no-scale keeps "
              "its native size)" % (model.label, factor, native, ours.wheelbase))
    else:
        print("scale        1 (wheelbases %.3f / %.3f m)" % (model.wheelbase or 0.0, ours.wheelbase or 0.0))
    dm, do = vehicle_dims(model), vehicle_dims(ours)
    print()
    print("-- dimensions (m)")
    rows = []
    for key, label in DIM_ROWS:
        if key not in dm and key not in do:
            continue
        vm, vo = dm.get(key, float("nan")), do.get(key, float("nan"))
        rows.append((label, fmt(vm), fmt(vo), "%+.0f" % (1000 * (vo - vm)) if not math.isnan(vo - vm) else "-",
                     "%+.1f" % (100.0 * (vo - vm) / vm) if vm and not math.isnan(vm) else "-"))
    print(table(["", model.label[:20], ours.label[:20], "ours - model, mm", "change %"], rows,
                ["<", ">", ">", ">", ">"]))
    print()
    print("-- triangle budget by surface")
    rows = []
    for cls in CLASSES:
        tm = sum(len(p.tris) for p in model.prims if p.cls == cls)
        to = sum(len(p.tris) for p in ours.prims if p.cls == cls)
        if tm or to:
            rows.append((cls, tm, to, to - tm))
    rows.append(("all", sum(len(p.tris) for p in model.prims), sum(len(p.tris) for p in ours.prims),
                 sum(len(p.tris) for p in ours.prims) - sum(len(p.tris) for p in model.prims)))
    print(table(["class", model.label[:20], ours.label[:20], "ours - model"], rows, ["<", ">", ">", ">"]))
    print()
    print("-- wireframe density of the outside skin")
    rows = []
    for m in (model, ours):
        es = edge_stats(m.body_tris)
        rows.append((m.label[:20], es["triangles"], es["vertices"], es["edges"], fmt(es["edge_median"]),
                     fmt(es["edge_p05"]), fmt(es["edge_p95"]), fmt(es["edge_mean"])))
    print(table(["", "tris", "verts", "edges", "edge median", "edge p05", "edge p95", "edge mean"],
                rows, ["<"] + [">"] * 7))
    print()
    sm, so = sections(model.body_tris, step), sections(ours.body_tris, step)
    print("-- cross-sections every %.2f m: model / ours - model (m)" % step)
    rows = []
    worst = []
    for rm, ro in zip(sm, so):
        if rm is None and ro is None:
            continue
        if rm is None or ro is None:
            rows.append(("x=%+.2f" % (rm or ro)["x"], "only in %s" % (model.label if rm else ours.label)))
            continue
        delta = {k: ro[k] - rm[k] for k in SECTION_KEYS}
        rows.append(("x=%+.2f" % rm["x"],) + tuple(
            "%s / %+.3f" % (fmt(rm[k]), delta[k]) for k in SECTION_KEYS))
        worst.append((abs(delta["roof"]), delta["roof"], rm["x"], "roof"))
        worst.append((abs(delta["width"]), delta["width"], rm["x"], "width"))
    print(table(["station", "roof/Δ", "max|z|/Δ", ".30-.50/Δ", ".50-.70/Δ", ".70-.90/Δ", ".90-1.10/Δ",
                 "lowest/Δ"], rows[::max(1, len(rows) // 40)], ["<"] + [">"] * 7))
    worst.sort(reverse=True)
    print("largest roof and width differences, ours - model:")
    for _, delta, x, k in worst[:8]:
        print("  %-6s at x=%+.2f   %+.3f m" % (k, x, delta))
    print()
    print("-- surface deviation (m): each exterior vertex of one to the other's exterior surface")
    (reg_mo, cls_mo), (reg_om, cls_om) = deviation(model, ours), deviation(ours, model)
    print("   columns read  model -> ours / ours -> model")
    rows = []
    for name in [r[0] for r in REGIONS] + ["all"]:
        a_, b_ = reg_mo.get(name, {}), reg_om.get(name, {})
        rows.append((name, "%s / %s" % (fmt(a_.get("mean")), fmt(b_.get("mean"))),
                     "%s / %s" % (fmt(a_.get("median")), fmt(b_.get("median"))),
                     "%s / %s" % (fmt(a_.get("p90")), fmt(b_.get("p90"))),
                     "%s / %s" % (fmt(a_.get("max")), fmt(b_.get("max"))),
                     "%d / %d" % (a_.get("n", 0), b_.get("n", 0))))
    print(table(["region", "mean", "median", "p90", "max", "samples"], rows, ["<"] + [">"] * 5))
    rows = []
    for cls in EXTERIOR:
        if cls in cls_mo or cls in cls_om:
            a_, b_ = cls_mo.get(cls, {}), cls_om.get(cls, {})
            rows.append((cls, fmt(a_.get("mean")), fmt(a_.get("p90")), fmt(b_.get("mean")),
                         fmt(b_.get("p90")), "%d / %d" % (a_.get("n", 0), b_.get("n", 0))))
    print(table(["by class", "model->ours mean", "model->ours p90", "ours->model mean",
                 "ours->model p90", "samples"], rows, ["<"] + [">"] * 5))
    print()
    return {"scale": factor, "dims": (dm, do), "sections": (sm, so),
            "deviation": (reg_mo, reg_om, cls_mo, cls_om)}


# --------------------------------------------------------------------------------------------
# Drawing: wireframe SVG and silhouette difference
# --------------------------------------------------------------------------------------------

def unique_edges(tris, cap=12000):
    """Edges of a triangle soup as position pairs, thinned to at most `cap`."""
    verts = {}
    edges = set()
    for a, b, c in tris:
        ia = verts.setdefault(a, len(verts))
        ib = verts.setdefault(b, len(verts))
        ic = verts.setdefault(c, len(verts))
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            edges.add((u, v) if u < v else (v, u))
    idx = list(verts)
    edges = sorted(edges)
    if len(edges) > cap:
        stride = len(edges) / cap
        edges = [edges[int(i * stride)] for i in range(cap)]
    return [(idx[u], idx[v]) for u, v in edges]


VIEWS = {
    "side": (lambda x, y, z: (x, y), "side, from the right (nose to the right)"),
    "top": (lambda x, y, z: (x, z), "top (nose to the right)"),
    "front": (lambda x, y, z: (z, y), "front (right side of the car on the left)"),
    "three-quarter": None,
}


def iso(x, y, z):
    yaw, pitch = math.radians(150.0), math.radians(24.0)  # nose toward the viewer, left of centre
    u = x * math.cos(yaw) - z * math.sin(yaw)
    w = x * math.sin(yaw) + z * math.cos(yaw)
    return (u, y * math.cos(pitch) - w * math.sin(pitch))


VIEWS["three-quarter"] = (iso, "three-quarter")

COLOURS = ("#d97706", "#2563eb")  # model amber, ours blue


def write_wireframe_svg(path, models, view, size_px, title=None):
    """One view: each model's exterior edges in its own colour on shared axes and a metre grid."""
    project, name = VIEWS[view]
    pts = [project(*v) for m in models for v in tri_verts(m.body_tris)]
    lo = (min(p[0] for p in pts), min(p[1] for p in pts))
    hi = (max(p[0] for p in pts), max(p[1] for p in pts))
    w_px, h_px = size_px
    margin = 36
    scale = min((w_px - 2 * margin) / (hi[0] - lo[0]), (h_px - 2 * margin) / (hi[1] - lo[1]))

    def to_px(p):
        return (margin + (p[0] - lo[0]) * scale, h_px - margin - (p[1] - lo[1]) * scale)

    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
           'font-family="Menlo, monospace" font-size="11">' % (w_px, h_px, w_px, h_px)]
    out.append('<rect width="%d" height="%d" fill="white"/>' % (w_px, h_px))
    lx = margin
    for m, colour in zip(models, COLOURS):
        out.append('<rect x="%d" y="22" width="14" height="3" fill="%s"/><text x="%d" y="27" fill="#222">%s</text>'
                   % (lx, colour, lx + 18, m.label))
        lx += 40 + 7 * len(m.label)
    if title:
        out.append('<text x="%d" y="14" fill="#444">%s</text>' % (margin, title))
    gx = math.ceil(lo[0] * 2) / 2
    while gx <= hi[0]:
        x, _ = to_px((gx, lo[1]))
        out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#e6e6e6"/>'
                   % (x, margin, x, h_px - margin))
        out.append('<text x="%.1f" y="%d" fill="#888" font-size="10">%+.1f</text>' % (x + 2, h_px - 6, gx))
        gx += 0.5
    gy = math.ceil(lo[1] * 2) / 2
    while gy <= hi[1]:
        _, y = to_px((lo[0], gy))
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e6e6e6"/>'
                   % (margin, y, w_px - margin, y))
        out.append('<text x="%d" y="%.1f" fill="#888" font-size="10">%.1f</text>' % (margin + 2, y - 2, gy))
        gy += 0.5
    if view != "front":
        for axle, ax in sorted(models[0].axles.items()):
            u = project(ax, 0.0, 0.0)[0]
            x, _ = to_px((u, lo[1]))
            out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#999" stroke-dasharray="4 3"/>'
                       % (x, margin, x, h_px - margin))
            out.append('<text x="%.1f" y="%d" fill="#666" font-size="10">%s axle</text>' % (x + 3, margin + 12, axle))
    if view != "top":
        _, y = to_px((lo[0], 0.0))
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#333"/>' % (margin, y, w_px - margin, y))
    for m, colour in zip(models, COLOURS):
        cache = {}
        segs = []
        for u, v in unique_edges(m.body_tris):
            pu = cache.get(u)
            if pu is None:
                pu = cache[u] = to_px(project(*u))
            pv = cache.get(v)
            if pv is None:
                pv = cache[v] = to_px(project(*v))
            segs.append("M%.1f %.1fL%.1f %.1f" % (pu[0], pu[1], pv[0], pv[1]))
        out.append('<path d="%s" fill="none" stroke="%s" stroke-width="0.8" stroke-opacity="0.6"/>'
                   % ("".join(segs), colour))
    out.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(out))
    return name


def rasterize(tris, project, res, lo, hi):
    """Filled triangles on a grid of `res` metres per pixel (bytearray, width, height)."""
    w = int((hi[0] - lo[0]) / res) + 1
    h = int((hi[1] - lo[1]) / res) + 1
    grid = bytearray(w * h)
    for a, b, c in tris:
        ua, va = project(*a)
        ub, vb = project(*b)
        uc, vc = project(*c)
        area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
        if abs(area) < 1e-14:
            continue
        i0 = max(0, int((min(ua, ub, uc) - lo[0]) / res))
        i1 = min(w - 1, int((max(ua, ub, uc) - lo[0]) / res))
        j0 = max(0, int((min(va, vb, vc) - lo[1]) / res))
        j1 = min(h - 1, int((max(va, vb, vc) - lo[1]) / res))
        sign = 1.0 if area > 0 else -1.0
        for i in range(i0, i1 + 1):
            u = lo[0] + (i + 0.5) * res
            for j in range(j0, j1 + 1):
                v = lo[1] + (j + 0.5) * res
                e0 = (uc - ub) * (v - vb) - (vc - vb) * (u - ub)
                e1 = (ua - uc) * (v - vc) - (va - vc) * (u - uc)
                e2 = (ub - ua) * (v - va) - (vb - va) * (u - ua)
                if sign * e0 >= 0 and sign * e1 >= 0 and sign * e2 >= 0:
                    grid[j * w + i] = 1
    return grid, w, h


def png_bytes(w, h, rgb):
    """8-bit RGB PNG from `h` rows of `w` pixels, bottom row first (as the rasterizers fill)."""
    raw = bytearray()
    for j in range(h - 1, -1, -1):
        raw.append(0)
        raw.extend(rgb[j * w * 3:(j + 1) * w * 3])
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def silhouette_png(models, view, res=0.005):
    """Filled side/top/front silhouettes of both cars: grey where both, amber or blue where one."""
    project = VIEWS[view][0]
    pts = [project(*v) for m in models for v in tri_verts(m.shape_tris)]
    lo = (min(p[0] for p in pts), min(p[1] for p in pts))
    hi = (max(p[0] for p in pts), max(p[1] for p in pts))
    grids = [rasterize(m.shape_tris, project, res, lo, hi) for m in models]
    w, h = grids[0][1], grids[0][2]
    rgb = bytearray(b"\xff" * (w * h * 3))
    a, b = grids[0][0], grids[1][0]
    both, model_only, ours_only = b"\xc9\xc9\xc9", b"\xe8\x8a\x1e", b"\x2f\x5f\xd6"
    for k in range(w * h):
        if a[k] and b[k]:
            rgb[3 * k:3 * k + 3] = both
        elif a[k]:
            rgb[3 * k:3 * k + 3] = model_only
        elif b[k]:
            rgb[3 * k:3 * k + 3] = ours_only
    return png_bytes(w, h, rgb)


def write_html(path, models, result, step):
    model, ours = models
    dm, do = result["dims"]
    html = ['<!doctype html><html><head><meta charset="utf-8"><title>%s against %s</title>'
            '<style>body{font:13px/1.4 -apple-system,Helvetica,sans-serif;margin:20px;color:#222}'
            'h2{font-size:16px;margin:24px 0 6px}h3{font-size:13px;margin:8px 0 2px;color:#444}'
            'table{border-collapse:collapse;margin:6px 0}td,th{padding:2px 8px;border-bottom:1px solid #ddd;'
            'text-align:right;white-space:nowrap}th{text-align:left}td:first-child,th:first-child{text-align:left}'
            'svg,img{max-width:100%%;height:auto;image-rendering:pixelated;border:1px solid #ddd}'
            '.c{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start}.c>div{flex:1 1 440px}'
            '.note{color:#666}.amber{color:#d97706}.blue{color:#2563eb}</style></head><body>' % (
                model.label, ours.label)]
    html.append("<h2>%s against %s</h2>" % (model.label, ours.label))
    html.append('<p class="note">Car frame: X forward, Y up, Z right, each origin at the mid-wheelbase '
                'on the ground. %s<span class="amber">Amber</span> = %s only, <span class="blue">blue</span> '
                '= %s only, grey = both. Wireframes and the deviation use the exterior (paint, glass, '
                'lamps, trim) without door mirrors; silhouettes add the tyres and rims.</p>' % (
                    "%s is scaled x %.5f onto our wheelbase. " % (model.label, result["scale"])
                    if result["scale"] != 1.0 else "", model.label, ours.label))
    html.append("<h2>Dimensions (m)</h2><table><tr><th></th><th>%s</th><th>%s</th><th>ours - model</th>"
                "<th>change</th></tr>" % (model.label, ours.label))
    for key, label in DIM_ROWS:
        vm, vo = dm.get(key, float("nan")), do.get(key, float("nan"))
        if math.isnan(vm) and math.isnan(vo):
            continue
        html.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s mm</td><td>%s</td></tr>" % (
            label, fmt(vm), fmt(vo), "%+.0f" % (1000 * (vo - vm)) if not math.isnan(vo - vm) else "-",
            "%+.1f%%" % (100.0 * (vo - vm) / vm) if vm and not math.isnan(vm) else "-"))
    html.append("</table>")
    html.append("<h2>Cross-sections every %.2f m (m): %s / ours - model</h2><table><tr><th>x</th>%s</tr>" % (
        step, model.label, "".join("<th>%s</th>" % t for t in (
            "roof", "max |z|", "|z| .30-.50", "|z| .50-.70", "|z| .70-.90", "|z| .90-1.10", "lowest y"))))
    for rm, ro in zip(result["sections"][0], result["sections"][1]):
        if rm is None or ro is None:
            continue
        html.append("<tr><td>%+.2f</td>%s</tr>" % (rm["x"], "".join(
            "<td>%s / %+.3f</td>" % (fmt(rm[k]), ro[k] - rm[k]) for k in SECTION_KEYS)))
    html.append("</table>")
    reg_mo, reg_om, cls_mo, cls_om = result["deviation"]
    html.append("<h2>Surface deviation (m): each exterior vertex of one to the other's exterior "
                "surface</h2><table><tr><th>region</th><th>model to ours, mean</th><th>median</th>"
                "<th>p90</th><th>max</th><th>ours to model, mean</th><th>median</th><th>p90</th><th>max</th></tr>")
    for name in [r[0] for r in REGIONS] + ["all"]:
        a_, b_ = reg_mo.get(name, {}), reg_om.get(name, {})
        html.append("<tr><td>%s</td>%s</tr>" % (name, "".join(
            "<td>%s</td>" % fmt(s.get(k)) for s in (a_, b_) for k in ("mean", "median", "p90", "max"))))
    html.append("</table>")
    html.append("<h2>Wireframes</h2><div class='c'>")
    for view in ("side", "top", "front", "three-quarter"):
        svg_path = "%s_%s.svg" % (os.path.splitext(path)[0], view)
        name = write_wireframe_svg(svg_path, models, view, (1100, 420), "%s: %s" % (model.label, view))
        html.append('<div><h3>%s</h3><img src="%s"></div>' % (name, os.path.basename(svg_path)))
    html.append("</div><h2>Silhouette difference</h2><div class='c'>")
    for view in ("side", "top", "front"):
        html.append("<div><h3>%s</h3><img src=\"data:image/png;base64,%s\"></div>" % (
            VIEWS[view][1], base64.b64encode(silhouette_png(models, view)).decode("ascii")))
    html.append("</div></body></html>")
    with open(path, "w") as f:
        f.write("\n".join(html))


def check(model):
    """Exit status for --check: the file must measure as a car, and what it says about itself
    in extras (wheelbase, triangle count) must be what the scan finds."""
    extras = model.glb.doc.get("extras") or {}
    problems = []
    if not model.wheelbase:
        problems.append("no wheels found")
    if (extras.get("wheelbase") and model.wheelbase
            and abs(extras["wheelbase"] - model.wheelbase) > 0.005):
        problems.append("wheelbase %.3f measured, extras say %.3f" % (model.wheelbase,
                                                                      extras["wheelbase"]))
    tris = sum(len(p.tris) for p in model.prims)
    if extras.get("triangles") is not None and int(extras["triangles"]) != tris:
        problems.append("%d triangles counted, extras say %d" % (tris, int(extras["triangles"])))
    for line in problems:
        print("check failed: %s" % line)
    if not problems:
        print("check ok: %d triangles, wheelbase %.3f m, %d wheels" % (
            tris, model.wheelbase or 0.0, len(model.wheels)))
    return 1 if problems else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Detailed GLB scanner and car comparison.")
    ap.add_argument("model", help="the GLB to scan (the recovered game model)")
    ap.add_argument("--compare", metavar="OURS.glb", help="our model, exported by tools/car_glb")
    ap.add_argument("--frame", choices=sorted(FRAMES), default="negz", help="frame of MODEL")
    ap.add_argument("--frame-ours", choices=sorted(FRAMES), help="frame of OURS (default: --frame)")
    ap.add_argument("--no-scale", action="store_true", help="keep the model at its native size")
    ap.add_argument("--step", type=float, default=0.05, help="cross-section spacing in metres")
    ap.add_argument("--brief", action="store_true",
                    help="skip the node, primitive, material and texture tables")
    ap.add_argument("--check", action="store_true",
                    help="exit 1 unless wheels are found and extras agree with the scan")
    ap.add_argument("--json", metavar="OUT.json", help="also write the measurements as JSON")
    ap.add_argument("--html", metavar="OUT.html",
                    help="with --compare: wireframe and silhouette overlays in one page")
    opts = ap.parse_args(argv)
    model = Model(opts.model, opts.frame)
    result = {"scan": scan(model, verbose=not opts.brief)}
    status = check(model) if opts.check else 0
    if opts.compare:
        ours = Model(opts.compare, opts.frame_ours or opts.frame, label="ours")
        result["compare"] = compare(model, ours, opts.step, scale=not opts.no_scale)
        if opts.html:
            write_html(opts.html, (model, ours), result["compare"], opts.step)
            print("wrote %s" % opts.html)
    if opts.json:
        with open(opts.json, "w") as f:
            json.dump(result, f, indent=1)
        print("wrote %s" % opts.json)
    return status


if __name__ == "__main__":
    sys.exit(main())
