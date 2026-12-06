#!/usr/bin/env python3
"""Bake a recovered car GLB into game/car_mesh_data.hpp: its exact wireframe as C++ arrays.

    python3 tools/glb_bake.py MODEL.glb game/car_mesh_data.hpp [--wheelbase 2.425]

Reads a carmodels-style export (tools/glb_scan.py does the reading), puts it in the game's car
frame (X forward, Y up, Z right, origin at the mid-wheelbase on the ground) and scales it onto
the physics wheelbase. Every primitive except the rims and tyres is kept: the shell, glass,
lamps, bumpers, interior, suspension. The game model stacks some faces exactly on top of each
other (an intercooler's backing under its fins, a bumper subframe under the bumper skin) and has
slivers that collapse to a line at millimetre resolution; of each stacked pair the face the eye
is meant to see is kept and the other dropped, since two surfaces in one plane flicker, and the
slivers are left out. Each surface is filed under one of the game's material ids (meshgen.hpp
`namespace mat`) with a vertex colour chosen for what the game's shader expects: paint stays
white so the factory paints tint it, glass carries the frit distance and the windshield and hatch
flags in its colour, lamps keep their red, amber and clear roles, and paint, chrome and trim are
darkened by how much of each face the outside sees from the sides, above and both ends (the
game's tyres stand in as occluders), so ducts, wheel wells and panel returns read as sheltered.
The interior slots are mirrored across the centre plane so a left-hand-drive donor becomes
right-hand drive. The pop-up headlight pods are cut out of the headlight part into one
hinge-local mesh (the game mirrors it for the other side), and the round tail lamps, headlamp
lens and exhaust mouths are measured for the game. Standard library only; nothing else is
written.
"""

import argparse
import hashlib
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_scan as g  # noqa: E402

# meshgen.hpp `namespace mat`, by name.
MAT = {"Matte": 0, "Emissive": 3, "Paint": 4, "Glass": 5, "Rubber": 6, "Metal": 7, "Taillight": 8,
       "Trim": 14, "GlossTrim": 15, "ReverseLamp": 16, "Chmsl": 17, "HeadLamp": 18, "Chrome": 23,
       "ReflectorAmber": 24, "LampGlass": 25}

WHITE = (255, 255, 255)
TRIM = (7, 7, 8)           # satin black plastic, liners, underbody
TRIM_GREY = (30, 30, 32)   # headliner, hatch trim
DASH = (8, 8, 9)
RECARO_RED = (97, 4, 4)    # the game's recaro_red (0.38, 0.016, 0.016)
PLATE = (225, 225, 220)
FRIT_METRES = 0.048        # glass colour.r runs 0 at the edge to 1 this far in
COINCIDENT = 0.0006        # two faces this close together, facing the same way, are one surface

# Part slots whose geometry is mirrored to right-hand drive.
INTERIOR_SLOTS = ("interior", "seats", "steer_whl", "door_l_int", "door_r_int")
# Models of the headlight part that rotate with the pop-up; model0 is the fixed lamp trim.
POD_MODELS = ("/model1", "/model2", "/model3")
# Which of two stacked faces the eye is meant to see; the other is dropped.
RANK = {"Taillight": 6, "HeadLamp": 6, "ReflectorAmber": 6, "ReverseLamp": 6, "Chmsl": 6,
        "Paint": 5, "Glass": 5, "Chrome": 4, "Metal": 4, "Emissive": 3, "GlossTrim": 2,
        "LampGlass": 1, "Trim": 1}
HIDDEN = {"EngineBay", "Underbody", "BumperSubframe"}  # shells that only back other surfaces


def surface_of(prim):
    """(material name, rgb, rank) for a primitive, from its source shader and slot."""
    slot, shader = prim.slot.lower(), prim.shader
    if shader == "CarGlass" and slot == "body":
        return "Glass", WHITE, RANK["Glass"]  # colour channels come from the pane it belongs to
    if shader == "CarPaintCustomizable":
        if slot.startswith("interior"):
            return "Trim", TRIM_GREY, RANK["Trim"]
        name = "Paint"
        return name, WHITE, RANK[name] - (1 if slot.startswith(INTERIOR_SLOTS) else 0)
    if shader == "CarLight":
        if slot.startswith("taillight"):
            return "Taillight", WHITE, RANK["Taillight"]  # the high strip is filed as the CHMSL below
        if slot == "bumper_f0":
            return "ReflectorAmber", WHITE, RANK["ReflectorAmber"]
        if slot == "headlight0":
            return "HeadLamp", WHITE, RANK["HeadLamp"]
        if slot == "bumper_r0":
            return "ReverseLamp", WHITE, RANK["ReverseLamp"]
        return "Taillight", WHITE, RANK["Taillight"]  # rear side reflectors
    if shader == "bumpedglass":
        # A lamp's clear or smoked outer lens: one surface with the lamp behind it.
        if slot == "headlight0":
            return "HeadLamp", WHITE, RANK["HeadLamp"]
        if slot == "bumper_f0":
            return "ReflectorAmber", WHITE, RANK["ReflectorAmber"]
        if slot.startswith("taillight"):
            return "Taillight", WHITE, RANK["Taillight"]
        return "LampGlass", (255, 0, 0), RANK["LampGlass"]  # any other clear cover
    if shader == "LicensePlate":
        return "GlossTrim", PLATE, RANK["GlossTrim"]
    if shader in ("Chrome", "BumpedAlphaChrome"):
        return "Chrome", WHITE, RANK["Chrome"]
    if shader == "BrushedMetal":
        return "Metal", (120, 122, 126), RANK["Metal"]
    if shader == "InteriorTexturedEmissive":
        return "Emissive", (120, 72, 22), RANK["Emissive"]
    if shader == "CarGlass":
        return "GlossTrim", (10, 10, 12), RANK["GlossTrim"]  # gauge lenses
    if shader == "BlackOpaqueGlass":
        return "GlossTrim", (8, 8, 9), RANK["GlossTrim"]
    if shader == "blackmatte":
        return "Trim", TRIM, RANK["Trim"]
    if shader in HIDDEN:
        return "Trim", TRIM, 0
    if slot.startswith("seats"):
        return "Trim", RECARO_RED, RANK["Trim"]
    if slot.startswith(INTERIOR_SLOTS):
        return "Trim", DASH, RANK["Trim"]
    return "Trim", TRIM, RANK["Trim"]


class Mesh:
    """Welded vertices in millimetres plus a triangle index list; a triangle that collapses to a
    line or a point once its corners are rounded to millimetres is left out."""

    def __init__(self):
        self.verts = []
        self.index = {}
        self.tris = []
        self.collapsed = 0

    def add(self, corners, normals, colours, mat):
        ids = []
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = corners
        if (by - ay) * (cz - az) == (bz - az) * (cy - ay) and \
                (bz - az) * (cx - ax) == (bx - ax) * (cz - az) and \
                (bx - ax) * (cy - ay) == (by - ay) * (cx - ax):
            self.collapsed += 1
            return
        for p, n, c in zip(corners, normals, colours):
            key = (p[0], p[1], p[2], round(n[0], 3), round(n[1], 3), round(n[2], 3), c, mat)
            i = self.index.get(key)
            if i is None:
                i = self.index[key] = len(self.verts)
                self.verts.append(n + p + c + (mat,))
            ids.append(i)
        self.tris.append(tuple(ids))

    def flat(self, corners, normals, colour, mat):
        self.add(corners, normals, [colour] * 3, mat)


def mm(p):
    return (int(round(p[0] * 1000.0)), int(round(p[1] * 1000.0)), int(round(p[2] * 1000.0)))


def islands(prim):
    """Connected components of a primitive's triangles, as a root label per vertex."""
    parent = list(range(len(prim.positions)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, c in prim.tris:
        for u, v in ((a, b), (b, c), (c, a)):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    return [find(i) for i in range(len(prim.positions))]


def glass_colours(prim, pts):
    """Per-vertex (edge distance 0..1, is hatch, is windshield) for a window pane primitive."""
    root = islands(prim)
    use = Counter()
    for a, b, c in prim.tris:
        for u, v in ((a, b), (b, c), (c, a)):
            use[(u, v) if u < v else (v, u)] += 1
    boundary = defaultdict(list)
    for (u, v), n in use.items():
        if n == 1:
            boundary[root[u]].extend((pts[u], pts[v]))
    centre = defaultdict(list)
    for i, p in enumerate(pts):
        centre[root[i]].append(p)
    flags = {}
    for r, ps in centre.items():
        x = sum(p[0] for p in ps) / len(ps)
        flags[r] = (1.0 if x < -0.9 else 0.0, 1.0 if x > 0.0 else 0.0)  # hatch, windshield
    out = []
    for i, p in enumerate(pts):
        r = root[i]
        edge = min((math.dist(p, q) for q in boundary.get(r, ())), default=0.0)
        out.append((min(1.0, edge / FRIT_METRES),) + flags[r])
    return out


def derive_hinge(paint_corners):
    """Hinge at the lid's rear edge: rearmost painted x, the height of the vertices on it."""
    x_min = min(p[0] for t in paint_corners for p in t)
    rear = [p for t in paint_corners for p in t if p[0] < x_min + 0.01]
    return x_min, sum(p[1] for p in rear) / len(rear)


def exhaust_tips(prims, to_car):
    """(x, y, z) centre of each exhaust mouth: the pipe's rearmost 30 mm of vertices, split where
    their z leaves a gap wider than 15 mm (twin pipes), then each group's rearmost ring of
    vertices: mean x and bounding-box centre."""
    tips = []
    for prim in prims:
        pts = [to_car(q) for q in prim.positions]
        x_min = min(p[0] for p in pts)
        rear = [p for p in pts if p[0] < x_min + 0.03]
        zs = sorted(set(p[2] for p in rear))
        gaps = [(b - a, a) for a, b in zip(zs, zs[1:])]
        split = max(gaps)[1] if gaps and max(gaps)[0] > 0.015 else None
        groups = [rear] if split is None else [
            [p for p in rear if p[2] <= split], [p for p in rear if p[2] > split]]
        for group in groups:
            ring = [p for p in group if p[0] < min(q[0] for q in group) + 0.006]
            tips.append((sum(p[0] for p in ring) / len(ring),
                         0.5 * (min(p[1] for p in ring) + max(p[1] for p in ring)),
                         0.5 * (min(p[2] for p in ring) + max(p[2] for p in ring))))
    return sorted(tips)


def geometric_normal(corners):
    u = [corners[1][k] - corners[0][k] for k in range(3)]
    v = [corners[2][k] - corners[0][k] for k in range(3)]
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    length = math.sqrt(sum(c * c for c in n)) or 1.0
    return tuple(c / length for c in n)


def unstack(items):
    """Drop the hidden face of every pair of triangles stacked in one plane (see COINCIDENT)."""
    vox = defaultdict(list)
    for i, it in enumerate(items):
        c = it["corners"]
        lo = [math.floor((min(p[k] for p in c) - 0.001) / 0.01) for k in range(3)]
        hi = [math.floor((max(p[k] for p in c) + 0.001) / 0.01) for k in range(3)]
        for ix in range(lo[0], hi[0] + 1):
            for iy in range(lo[1], hi[1] + 1):
                for iz in range(lo[2], hi[2] + 1):
                    vox[(ix, iy, iz)].append(i)
    dropped = Counter()
    for i, it in enumerate(items):
        c = it["centroid"]
        key = tuple(math.floor(v / 0.01) for v in c)
        for j in vox.get(key, ()):
            other = items[j]
            if other["prim"] is it["prim"]:
                continue
            if sum(a * b for a, b in zip(other["gnormal"], it["gnormal"])) < 0.9:
                continue
            if g.point_triangle_distance(c, *other["corners"]) >= COINCIDENT:
                continue
            loser, winner = (it, other) if (it["rank"], -i) < (other["rank"], -j) else (other, it)
            if not loser["drop"]:
                loser["drop"] = True
                dropped[(loser["slot"], loser["shader"], winner["slot"], winner["shader"])] += 1
    return dropped


# Where the outside of a car is seen from: both sides, above, both ends ((projected axes), depth
# axis, sign). Nothing is seen from below, so faces that only look at the road read as hidden.
VIEWS = (((0, 1), 2, 1.0), ((0, 1), 2, -1.0), ((0, 2), 1, 1.0), ((2, 1), 0, 1.0), ((2, 1), 0, -1.0))
# Surfaces shaded by how much of them the outside sees; lamps glow and glass is tinted instead,
# and a plate stays white.
EXPOSED = {"Paint", "Chrome", "Metal", "GlossTrim", "Trim"}
SHELTER_DEPTH = 0.10  # a face this far behind the outer skin along a view is fully sheltered


def tyre_occluders(wheelbase, track, radius, width_front, width_rear, sides=16):
    """The game's wheels as closed 16-sided cylinders (triangles with outward normals), so
    wheel wells read as sheltered."""
    tris = []
    for x, width in ((0.5 * wheelbase, width_front), (-0.5 * wheelbase, width_rear)):
        for z in (0.5 * track, -0.5 * track):
            ring = [(x + radius * math.cos(2.0 * math.pi * k / sides),
                     radius + radius * math.sin(2.0 * math.pi * k / sides)) for k in range(sides)]
            for k in range(sides):
                (ax, ay), (bx, by) = ring[k], ring[(k + 1) % sides]
                mx, my = 0.5 * (ax + bx) - x, 0.5 * (ay + by) - radius  # tread normal (outward)
                length = math.hypot(mx, my)
                tread = (mx / length, my / length, 0.0)
                a0, a1 = (ax, ay, z - 0.5 * width), (ax, ay, z + 0.5 * width)
                b0, b1 = (bx, by, z - 0.5 * width), (bx, by, z + 0.5 * width)
                tris.extend((((a0, b0, b1), tread), ((a0, b1, a1), tread),
                             (((x, radius, z - 0.5 * width), b0, a0), (0.0, 0.0, -1.0)),
                             (((x, radius, z + 0.5 * width), a1, b1), (0.0, 0.0, 1.0))))
    return tris


def exposure(tris, normals, res=0.006):
    """Share of each triangle's projected area that is the nearest surface seen from the views it
    faces: 1 for a bonnet or a door, 0 for the inside of a duct. A face that points at no view
    (it only looks at the road) is 0."""
    footprint = [0] * len(tris)
    visible = [0.0] * len(tris)
    for (pa, pb), axis, sign in VIEWS:
        facing = [i for i, n in enumerate(normals) if n[axis] * sign > 0.05]
        uv = [(v[pa], v[pb]) for i in facing for v in tris[i]]
        u0, v0 = min(u for u, _ in uv), min(v for _, v in uv)
        w = int((max(u for u, _ in uv) - u0) / res) + 1
        h = int((max(v for _, v in uv) - v0) / res) + 1
        depth = [-1e30] * (w * h)
        index = [-1] * (w * h)
        for ti in facing:
            a, b, c = tris[ti]
            ua, va, ub, vb, uc, vc = a[pa], a[pb], b[pa], b[pb], c[pa], c[pb]
            area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
            if abs(area) < 1e-14:
                continue
            inv = 1.0 / area
            da, db, dc = a[axis] * sign, b[axis] * sign, c[axis] * sign
            i0, i1 = max(0, int((min(ua, ub, uc) - u0) / res)), min(w - 1, int((max(ua, ub, uc) - u0) / res))
            j0, j1 = max(0, int((min(va, vb, vc) - v0) / res)), min(h - 1, int((max(va, vb, vc) - v0) / res))
            for i in range(i0, i1 + 1):
                u = u0 + (i + 0.5) * res
                for j in range(j0, j1 + 1):
                    v = v0 + (j + 0.5) * res
                    l0 = ((uc - ub) * (v - vb) - (vc - vb) * (u - ub)) * inv
                    l1 = ((ua - uc) * (v - vc) - (va - vc) * (u - uc)) * inv
                    l2 = ((ub - ua) * (v - va) - (vb - va) * (u - ua)) * inv
                    if l0 >= 0 and l1 >= 0 and l2 >= 0:
                        k = j * w + i
                        d = l0 * da + l1 * db + l2 * dc
                        if d > depth[k]:
                            depth[k] = d
                            index[k] = ti
        for ti in facing:
            a, b, c = tris[ti]
            ua, va, ub, vb, uc, vc = a[pa], a[pb], b[pa], b[pb], c[pa], c[pb]
            area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
            if abs(area) < 1e-14:
                continue
            inv = 1.0 / area
            i0, i1 = max(0, int((min(ua, ub, uc) - u0) / res)), min(w - 1, int((max(ua, ub, uc) - u0) / res))
            j0, j1 = max(0, int((min(va, vb, vc) - v0) / res)), min(h - 1, int((max(va, vb, vc) - v0) / res))
            for i in range(i0, i1 + 1):
                u = u0 + (i + 0.5) * res
                for j in range(j0, j1 + 1):
                    v = v0 + (j + 0.5) * res
                    l0 = ((uc - ub) * (v - vb) - (vc - vb) * (u - ub)) * inv
                    l1 = ((ua - uc) * (v - vc) - (va - vc) * (u - uc)) * inv
                    l2 = ((ub - ua) * (v - va) - (vb - va) * (u - ua)) * inv
                    if l0 >= 0 and l1 >= 0 and l2 >= 0:
                        footprint[ti] += 1
                        if index[j * w + i] == ti:
                            visible[ti] += 1.0
                        else:  # lit by how close to the outer surface it sits along this view
                            behind = depth[j * w + i] - sign * (l0 * a[axis] + l1 * b[axis] + l2 * c[axis])
                            visible[ti] += max(0.0, 1.0 - behind / SHELTER_DEPTH)
    return [min(1.0, v / a) if a else 0.0 for a, v in zip(footprint, visible)]


def shade_exposure(items, occluders):
    """Per-corner colour multipliers (0.25..1) for the exposed surfaces among `items`, each
    corner's share averaged over the triangles around it so a panel shades smoothly."""
    kept = [it for it in items if not it["drop"] and it["name"] in EXPOSED and it["shader"] != "LicensePlate"
            and not it["slot"].lower().startswith(INTERIOR_SLOTS)]

    def key(p, n):
        return (round(p[0], 4), round(p[1], 4), round(p[2], 4), round(n[0], 2), round(n[1], 2),
                round(n[2], 2))

    def mean_normal(normals):
        n = tuple(sum(v[k] for v in normals) for k in range(3))
        length = math.sqrt(sum(c * c for c in n)) or 1.0
        return tuple(c / length for c in n)

    tris = [it["corners"] for it in kept] + [t for t, _ in occluders]
    normals = [mean_normal(it["normals"]) for it in kept] + [n for _, n in occluders]
    around = defaultdict(lambda: [0.0, 0])
    for it, share in zip(kept, exposure(tris, normals)):
        it["share"] = share
        for p, n in zip(it["corners"], it["normals"]):
            acc = around[key(p, n)]
            acc[0] += share
            acc[1] += 1
    for it in kept:
        it["shade"] = []
        for p, n in zip(it["corners"], it["normals"]):
            total, count = around[key(p, n)]
            lit = min(1.0, max(0.0, (total / count - 0.05) / 0.60))
            it["shade"].append(0.25 + 0.75 * lit)
    return [it["share"] for it in kept]


def colours_of(it, colour):
    """`colour` per corner, darkened where the outside sees little of the surface."""
    if "shade" not in it:
        return [colour] * 3
    return [tuple(int(round(c * s)) for c in colour) for s in it["shade"]]


def bake(glb_path, wheelbase, mirror_interior=True, track=1.46, tyre_radius=0.32,
         tyre_width_front=0.235, tyre_width_rear=0.255):
    model = g.Model(glb_path)
    if not model.wheelbase:
        raise SystemExit("no wheels found in %s" % glb_path)
    model.set_scale(wheelbase / model.wheelbase)
    items = []
    exhaust = []
    tail_lamps = []
    glass_rgb = {}
    for prim in model.prims:
        if prim.cls in ("rim", "rubber"):
            continue
        slot = prim.slot.lower()
        pts = [model.to_car(q) for q in prim.positions]
        nrm = [model.to_car_direction(q) for q in prim.normals]
        mirror = mirror_interior and slot.startswith(INTERIOR_SLOTS)
        if mirror:
            pts = [(x, y, -z) for x, y, z in pts]
            nrm = [(x, y, -z) for x, y, z in nrm]
        name, colour, rank = surface_of(prim)
        is_pod = slot == "headlight0" and prim.node.endswith(POD_MODELS)
        if slot.startswith("exh_pipe") and prim.shader == "Chrome":
            exhaust.append(prim)
        if name == "Glass":
            glass_rgb[id(prim)] = [tuple(int(round(255.0 * v)) for v in c) for c in glass_colours(prim, pts)]
        chmsl_verts = set()
        if slot.startswith("taillight") and prim.shader == "CarLight":
            root = islands(prim)
            groups = defaultdict(list)
            for i, r in enumerate(root):
                groups[r].append(i)
            measured = set()
            for idx in groups.values():
                ys = [pts[i][1] for i in idx]
                high = sum(ys) / len(ys) > 0.805
                if high:  # the thin strip above the hatch glass base is the CHMSL
                    chmsl_verts.update(idx)
                    continue
                zs = [abs(pts[i][2]) for i in idx]
                lamp = (sum(ys) / len(ys), sum(zs) / len(zs), 0.5 * (max(ys) - min(ys)))
                key = tuple(round(v, 3) for v in lamp)
                if key not in measured:  # the left cluster mirrors the right
                    measured.add(key)
                    tail_lamps.append(lamp)
        for a, b, c in prim.tris:
            idx = (a, c, b) if mirror else (a, b, c)  # keep the outward winding after mirroring
            corners = [pts[i] for i in idx]
            if is_pod and not all(p[2] >= 0.0 for p in corners):
                continue  # the right-hand pod only; the game mirrors it
            items.append({"prim": prim, "slot": prim.slot, "shader": prim.shader, "name": name,
                          "colour": colour, "rank": rank, "corners": corners,
                          "normals": [nrm[i] for i in idx], "idx": idx, "is_pod": is_pod,
                          "centroid": tuple(sum(p[k] for p in corners) / 3.0 for k in range(3)),
                          "gnormal": geometric_normal(corners), "drop": False,
                          "chmsl": slot.startswith("taillight") and name in ("Taillight", "Chmsl") and
                          (all(i in chmsl_verts for i in idx) if prim.shader == "CarLight"
                           else all(pts[i][1] > 0.805 for i in idx))})
    dropped = unstack(items)
    shares = shade_exposure(items, tyre_occluders(wheelbase, track, tyre_radius, tyre_width_front,
                                                 tyre_width_rear))

    body, glass, pod = Mesh(), Mesh(), Mesh()
    pod_tris = []        # kept pod triangles in car space
    stats = Counter()
    for it in items:
        if it["drop"]:
            continue
        corners, normals, name = it["corners"], it["normals"], it["name"]
        if it["is_pod"]:
            pod_tris.append(it)
            continue
        if name == "Glass":
            rgb = glass_rgb[id(it["prim"])]
            glass.add([mm(p) for p in corners], normals, [rgb[i] for i in it["idx"]], MAT["Glass"])
        elif name == "LampGlass":
            # Covers go with the glass: the game blends that mesh, so the lens shows through.
            glass.flat([mm(p) for p in corners], normals, it["colour"], MAT["LampGlass"])
        elif it["chmsl"]:
            body.flat([mm(p) for p in corners], normals, WHITE, MAT["Chmsl"])  # the high strip
            name = "Chmsl"
        else:
            body.add([mm(p) for p in corners], normals, colours_of(it, it["colour"]), MAT[name])
        stats[name] += 1
    stats["collapsed"] = body.collapsed + glass.collapsed + pod.collapsed
    stats["sheltered"] = sum(1 for s in shares if s < 0.3)
    by_name = defaultdict(list)
    for it in items:
        if "share" in it:
            by_name[it["slot"].lower() + " " + it["name"]].append(it["share"])
    exposure_by_name = {name: (sum(v) / len(v), sum(1 for s in v if s < 0.3), len(v))
                        for name, v in by_name.items()}
    hinge = None
    lens = (0.0, 0.0, 0.0, 0.0)
    if pod_tris:
        pod_paint = [it["corners"] for it in pod_tris if it["name"] == "Paint"]
        hx, hy = derive_hinge(pod_paint)
        zs = [p[2] for it in pod_tris for p in it["corners"]]
        hinge = (hx, hy, 0.5 * (min(zs) + max(zs)))
        lens_pts = [p for it in pod_tris if it["name"] == "HeadLamp" for p in it["corners"]]
        if lens_pts:
            ly = [p[1] - hy for p in lens_pts]
            lz = [p[2] - hinge[2] for p in lens_pts]
            lens = (0.5 * (min(ly) + max(ly)), 0.5 * (min(lz) + max(lz)),
                    0.5 * (max(ly) - min(ly)), 0.5 * (max(lz) - min(lz)))
        for it in pod_tris:
            pod.add([mm((p[0] - hx, p[1] - hy, p[2] - hinge[2])) for p in it["corners"]],
                    it["normals"], colours_of(it, it["colour"]), MAT[it["name"]])
        stats["pod"] = len(pod_tris)
    tips = exhaust_tips(exhaust, model.to_car) if exhaust else []
    return model, body, glass, pod, hinge, tail_lamps, stats, lens, tips, dropped, exposure_by_name


def fmt_normal(v):
    s = "%.4g" % v
    return (s if ("." in s or "e" in s) else s + ".0") + "f"


def write_header(path, model, body, glass, pod, hinge, tail_lamps, lens, tips, wheelbase, sha):
    def vertex_lines(mesh):
        for n in mesh.verts:
            yield "    {%s, %d, %d, %d, %d, %d, %d, %d}," % (
                ", ".join(fmt_normal(v) for v in n[:3]), n[3], n[4], n[5], n[6], n[7], n[8], n[9])

    def index_lines(mesh):
        for k in range(0, len(mesh.tris), 10):
            yield "    " + " ".join("%d," % i for t in mesh.tris[k:k + 10] for i in t)

    def bounds(meshes):
        lo = [min(v[3 + k] for m in meshes for v in m.verts) for k in range(3)]
        hi = [max(v[3 + k] for m in meshes for v in m.verts) for k in range(3)]
        return lo, hi

    lo, hi = bounds([body, glass])
    out = ["// car_mesh_data.hpp — the wireframe of the Midnight Club: Los Angeles Mazda RX-7 '95,",
           "// baked by tools/glb_bake.py from the owner's carmodels export vp_mzd_rx7_95.glb",
           "// (sha256 %s) onto the physics wheelbase. Generated: do not edit by hand." % sha,
           "// Positions are millimetres in the car frame (X forward, Y up, Z right; origin at the",
           "// mid-wheelbase on the ground), normals unit floats, colours linear 0..255, mat a",
           "// meshgen.hpp material id. The interior is mirrored to right-hand drive.",
           "#pragma once", "", "#include <cstdint>", "", "namespace gfx::baked {", "",
           "struct Vertex {",
           "    float nx, ny, nz;",
           "    std::int16_t x, y, z;",
           "    std::uint8_t r, g, b, mat;",
           "};", ""]
    for name, mesh in (("kBody", body), ("kGlass", glass), ("kPod", pod)):
        out.append("inline constexpr Vertex %s[] = {" % name)
        out.extend(vertex_lines(mesh))
        out.append("};")
        out.append("inline constexpr std::uint32_t %sIndices[] = {" % name)
        out.extend(index_lines(mesh))
        out.append("};")
        out.append("")
    out.append("/// Right-hand pop-up pod hinge in the car frame (m); the left pod is its Z mirror.")
    out.append("inline constexpr float kPodHinge[3] = {%.4ff, %.4ff, %.4ff};" % hinge)
    out.append("")
    out.append("/// Headlamp lens in the pod's hinge-local frame: centre y, z and half-extents (m).")
    out.append("inline constexpr float kHeadlampLens[4] = {%.4ff, %.4ff, %.4ff, %.4ff};" % lens)
    out.append("")
    out.append("/// Round tail lamps of the right-hand cluster: centre height, |z| and radius (m).")
    out.append("inline constexpr float kTailLamps[][3] = {" + ", ".join(
        "{%.4ff, %.4ff, %.4ff}" % l for l in tail_lamps) + "};")
    out.append("inline constexpr int kTailLampCount = %d;" % len(tail_lamps))
    out.append("")
    out.append("/// Exhaust mouths: each pipe's rearmost ring centre and cross-section centre (x, y, z in m).")
    out.append("inline constexpr float kExhaustTips[][3] = {" + ", ".join(
        "{%.4ff, %.4ff, %.4ff}" % t for t in tips) + "};")
    out.append("inline constexpr int kExhaustTipCount = %d;" % len(tips))
    out.append("")
    out.append("/// Body and glass bounds (m).")
    out.append("inline constexpr float kBoundsMin[3] = {%.4ff, %.4ff, %.4ff};" % tuple(v / 1000.0 for v in lo))
    out.append("inline constexpr float kBoundsMax[3] = {%.4ff, %.4ff, %.4ff};" % tuple(v / 1000.0 for v in hi))
    out.append("inline constexpr float kWheelbase = %.4ff;" % wheelbase)
    for name, value in sorted(MAT.items(), key=lambda kv: kv[1]):
        out.append("inline constexpr std::uint8_t kMat%s = %d;" % (name, value))
    out.append("")
    out.append("}  // namespace gfx::baked")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bake a car GLB into a C++ mesh header.")
    ap.add_argument("glb")
    ap.add_argument("out")
    ap.add_argument("--wheelbase", type=float, default=2.425, help="physics wheelbase in metres")
    ap.add_argument("--track", type=float, default=1.46, help="physics track in metres")
    ap.add_argument("--tyre-radius", type=float, default=0.32, help="game wheel radius in metres")
    ap.add_argument("--tyre-width-front", type=float, default=0.235)
    ap.add_argument("--tyre-width-rear", type=float, default=0.255)
    opts = ap.parse_args(argv)
    with open(opts.glb, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]
    model, body, glass, pod, hinge, tail_lamps, stats, lens, tips, dropped, by_name = bake(
        opts.glb, opts.wheelbase, track=opts.track, tyre_radius=opts.tyre_radius,
        tyre_width_front=opts.tyre_width_front, tyre_width_rear=opts.tyre_width_rear)
    if hinge is None:
        raise SystemExit("no pop-up pod found in %s" % opts.glb)
    write_header(opts.out, model, body, glass, pod, hinge, tail_lamps, lens, tips, opts.wheelbase, sha)
    print("body %d vertices %d triangles; glass %d/%d; pod %d/%d" % (
        len(body.verts), len(body.tris), len(glass.verts), len(glass.tris), len(pod.verts),
        len(pod.tris)))
    print("hinge (%.3f, %.3f, %.3f); lens %s; tail lamps %s; exhaust %s" % (
        hinge[0], hinge[1], hinge[2], ["%.3f" % v for v in lens],
        ["(y %.3f, |z| %.3f, r %.3f)" % l for l in tail_lamps], ["(%.3f, %.3f, %.3f)" % t for t in tips]))
    print("triangles by surface: " + ", ".join("%s %d" % kv for kv in sorted(stats.items())))
    print("seen from outside (mean share, triangles under 0.3, triangles): " + "; ".join(
        "%s %.2f/%d/%d" % (name, *v) for name, v in sorted(by_name.items())))
    print("unstacked (dropped under): " + "; ".join(
        "%s/%s under %s/%s %d" % (k[0], k[1], k[2], k[3], n) for k, n in dropped.most_common()))
    print("wrote %s (%d bytes)" % (opts.out, os.path.getsize(opts.out)))


if __name__ == "__main__":
    sys.exit(main())
