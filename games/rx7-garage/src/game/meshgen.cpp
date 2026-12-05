#include "mesh.hpp"
#include "font.hpp"
#include "sim/math.hpp"
#include <array>
#include <cmath>
#include <cstddef>

namespace gfx {

namespace {
void pushTri(MeshData& m, uint32_t a, uint32_t b, uint32_t c) {
  m.idx.push_back(a); m.idx.push_back(b); m.idx.push_back(c);
}
uint32_t pushVert(MeshData& m, V3 p, V3 n, V3 col, float e, float a) {
  m.verts.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}, {col.x, col.y, col.z}, e, a});
  return static_cast<uint32_t>(m.verts.size() - 1);
}
} // namespace

void addQuad(MeshData& m, V3 a, V3 b, V3 c, V3 d, V3 outward, V3 col,
             float emissive, float alpha) {
  V3 n = norm(cross(b - a, d - a));
  if (n.x * outward.x + n.y * outward.y + n.z * outward.z < 0.0f) {
    V3 t = b; b = d; d = t;
    n = n * -1.0f;
  }
  uint32_t i0 = pushVert(m, a, n, col, emissive, alpha);
  uint32_t i1 = pushVert(m, b, n, col, emissive, alpha);
  uint32_t i2 = pushVert(m, c, n, col, emissive, alpha);
  uint32_t i3 = pushVert(m, d, n, col, emissive, alpha);
  pushTri(m, i0, i1, i2);
  pushTri(m, i0, i2, i3);
}

void addBox(MeshData& m, V3 c, V3 h, V3 col, float emissive) {
  const V3 p[8] = {
      {c.x - h.x, c.y - h.y, c.z - h.z}, {c.x + h.x, c.y - h.y, c.z - h.z},
      {c.x + h.x, c.y - h.y, c.z + h.z}, {c.x - h.x, c.y - h.y, c.z + h.z},
      {c.x - h.x, c.y + h.y, c.z - h.z}, {c.x + h.x, c.y + h.y, c.z - h.z},
      {c.x + h.x, c.y + h.y, c.z + h.z}, {c.x - h.x, c.y + h.y, c.z + h.z}};
  addQuad(m, p[4], p[7], p[6], p[5], {0, 1, 0}, col, emissive);
  addQuad(m, p[0], p[1], p[2], p[3], {0, -1, 0}, col, emissive);
  addQuad(m, p[1], p[5], p[6], p[2], {1, 0, 0}, col, emissive);
  addQuad(m, p[0], p[3], p[7], p[4], {-1, 0, 0}, col, emissive);
  addQuad(m, p[3], p[2], p[6], p[7], {0, 0, 1}, col, emissive);
  addQuad(m, p[0], p[4], p[5], p[1], {0, 0, -1}, col, emissive);
}

void addCylinderX(MeshData& m, V3 c, float r, float hw, int seg, V3 col) {
  for (int i = 0; i < seg; ++i) {
    float a0 = 2.0f * sim::kPi * static_cast<float>(i) / static_cast<float>(seg);
    float a1 = 2.0f * sim::kPi * static_cast<float>(i + 1) / static_cast<float>(seg);
    V3 p0{c.x - hw, c.y + r * std::cos(a0), c.z + r * std::sin(a0)};
    V3 p1{c.x + hw, c.y + r * std::cos(a0), c.z + r * std::sin(a0)};
    V3 p2{c.x + hw, c.y + r * std::cos(a1), c.z + r * std::sin(a1)};
    V3 p3{c.x - hw, c.y + r * std::cos(a1), c.z + r * std::sin(a1)};
    V3 n{0, std::cos((a0 + a1) * 0.5f), std::sin((a0 + a1) * 0.5f)};
    addQuad(m, p0, p1, p2, p3, n, col);
  }
}

void addDisc(MeshData& m, V3 c, V3 normal, float r, int seg, V3 col,
             float emissive, bool spokeShade) {
  V3 n = norm(normal);
  V3 u = std::abs(n.y) < 0.9f ? norm(cross(n, {0, 1, 0})) : norm(cross(n, {1, 0, 0}));
  V3 v = cross(n, u);
  uint32_t ci = pushVert(m, c, n, col, emissive, 1.0f);
  for (int i = 0; i < seg; ++i) {
    float a0 = 2.0f * sim::kPi * static_cast<float>(i) / static_cast<float>(seg);
    float a1 = 2.0f * sim::kPi * static_cast<float>(i + 1) / static_cast<float>(seg);
    V3 colI = spokeShade && (i % 2 == 0) ? col * 0.55f : col;
    V3 q0 = c + u * (r * std::cos(a0)) + v * (r * std::sin(a0));
    V3 q1 = c + u * (r * std::cos(a1)) + v * (r * std::sin(a1));
    uint32_t i0 = pushVert(m, q0, n, colI, emissive, 1.0f);
    uint32_t i1 = pushVert(m, q1, n, colI, emissive, 1.0f);
    pushTri(m, ci, i0, i1);
  }
}

void addText3D(MeshData& m, const char* text, V3 origin, V3 u, V3 v, float px,
               V3 col, float emissive) {
  V3 n = norm(cross(u, v * -1.0f));
  float x = 0.0f;
  for (const char* p = text; *p; ++p) {
    const Glyph* g = findGlyph(*p);
    for (int r = 0; r < 7; ++r) {
      uint32_t bits = g->rows[static_cast<std::size_t>(r)];
      for (int c = 0; c < 5; ++c) {
        if ((bits & (1u << (4 - c))) == 0u) continue;
        float fx = x + static_cast<float>(c) * px;
        float fy = static_cast<float>(r) * px;
        V3 o = origin + u * fx + v * fy;
        addQuad(m, o, o + u * px, o + u * px + v * px, o + v * px, n, col, emissive);
      }
    }
    x += 6.0f * px;
  }
}

void smoothNormals(MeshData& m, std::size_t firstVert, std::size_t endVert) {
  for (std::size_t t = 0; t + 2 < m.idx.size(); t += 3) {
    uint32_t ia = m.idx[t], ib = m.idx[t + 1], ic = m.idx[t + 2];
    if (ia < firstVert || ia >= endVert) continue;
    V3 a{m.verts[ia].p[0], m.verts[ia].p[1], m.verts[ia].p[2]};
    V3 b{m.verts[ib].p[0], m.verts[ib].p[1], m.verts[ib].p[2]};
    V3 c{m.verts[ic].p[0], m.verts[ic].p[1], m.verts[ic].p[2]};
    V3 fn = cross(b - a, c - a);
    for (uint32_t i : {ia, ib, ic}) {
      m.verts[i].n[0] += fn.x; m.verts[i].n[1] += fn.y; m.verts[i].n[2] += fn.z;
    }
  }
  for (std::size_t i = firstVert; i < endVert; ++i) {
    V3 n = norm({m.verts[i].n[0], m.verts[i].n[1], m.verts[i].n[2]});
    m.verts[i].n[0] = n.x; m.verts[i].n[1] = n.y; m.verts[i].n[2] = n.z;
  }
}

namespace {
struct Station { float z, w, y0, y1; };

void loft(MeshData& m, const Station* st, std::size_t n, V3 col, float emis) {
  const std::size_t base = m.verts.size();
  // 10-point cross-section ring, ordered around the perimeter.
  auto ring = [](const Station& s) {
    float ym = (s.y0 + s.y1) * 0.55f;
    return std::array<V3, 10>{{
        {-s.w * 0.8f, s.y0, s.z}, {-s.w, s.y0 + 0.06f, s.z}, {-s.w, ym, s.z},
        {-s.w * 0.93f, s.y1 - 0.03f, s.z}, {-s.w * 0.62f, s.y1, s.z},
        {s.w * 0.62f, s.y1, s.z}, {s.w * 0.93f, s.y1 - 0.03f, s.z},
        {s.w, ym, s.z}, {s.w, s.y0 + 0.06f, s.z}, {s.w * 0.8f, s.y0, s.z}}};
  };
  std::array<V3, 10> prev = ring(st[0]);
  for (std::size_t k = 1; k < n; ++k) {
    std::array<V3, 10> cur = ring(st[k]);
    float zc = (st[k - 1].z + st[k].z) * 0.5f;
    float yc = (st[k].y0 + st[k].y1) * 0.5f;
    for (std::size_t i = 0; i < 10; ++i) {
      std::size_t j = (i + 1) % 10;
      V3 mid = (prev[i] + cur[j]) * 0.5f;
      V3 outward = norm({mid.x, mid.y - yc, 0.15f});
      addQuad(m, prev[i], prev[j], cur[j], cur[i], outward, col, emis);
    }
    prev = cur;
    (void)zc;
  }
  // End caps.
  for (std::size_t end = 0; end < 2; ++end) {
    const Station& s = end == 0 ? st[0] : st[n - 1];
    std::array<V3, 10> r = ring(s);
    V3 c{0, (s.y0 + s.y1) * 0.5f, s.z};
    V3 nrm{0, 0, end == 0 ? -1.0f : 1.0f};
    uint32_t ci = pushVert(m, c, nrm, col, emis, 1.0f);
    for (std::size_t i = 0; i < 10; ++i) {
      std::size_t j = (i + 1) % 10;
      uint32_t i0 = pushVert(m, r[i], nrm, col, emis, 1.0f);
      uint32_t i1 = pushVert(m, r[j], nrm, col, emis, 1.0f);
      pushTri(m, ci, i0, i1);
    }
  }
  smoothNormals(m, base, base + n * 10 * 4); // smooth the side quads only
}
} // namespace

MeshData buildCarBody() {
  MeshData m;
  const V3 paint{0.92f, 0.72f, 0.04f}; // Competition Yellow Mica
  const V3 dark{0.05f, 0.05f, 0.06f};
  const V3 glass{0.04f, 0.06f, 0.09f};
  const Station body[] = {
      {-2.12f, 0.80f, 0.30f, 0.72f}, {-1.85f, 0.87f, 0.22f, 0.78f},
      {-1.30f, 0.88f, 0.18f, 0.76f}, {-0.60f, 0.88f, 0.16f, 0.74f},
      {0.20f, 0.88f, 0.16f, 0.74f},  {0.90f, 0.86f, 0.17f, 0.70f},
      {1.55f, 0.82f, 0.20f, 0.62f},  {2.00f, 0.74f, 0.24f, 0.52f},
      {2.14f, 0.60f, 0.30f, 0.46f}};
  loft(m, body, 9, paint, 0.0f);
  const Station canopy[] = {
      {-1.55f, 0.60f, 0.72f, 0.80f}, {-0.95f, 0.66f, 0.72f, 1.12f},
      {-0.25f, 0.68f, 0.72f, 1.19f}, {0.35f, 0.64f, 0.72f, 1.10f},
      {0.80f, 0.55f, 0.70f, 0.78f}};
  loft(m, canopy, 5, glass, 0.03f);
  addBox(m, {0, 0.97f, -1.98f}, {0.75f, 0.03f, 0.14f}, paint);      // wing
  addBox(m, {0.5f, 0.86f, -1.95f}, {0.04f, 0.10f, 0.06f}, dark);
  addBox(m, {-0.5f, 0.86f, -1.95f}, {0.04f, 0.10f, 0.06f}, dark);
  addBox(m, {0.93f, 0.80f, 0.42f}, {0.06f, 0.05f, 0.09f}, paint);   // mirrors
  addBox(m, {-0.93f, 0.80f, 0.42f}, {0.06f, 0.05f, 0.09f}, paint);
  addBox(m, {0, 0.38f, 2.10f}, {0.45f, 0.10f, 0.06f}, dark);        // intake
  addBox(m, {0, 0.28f, -2.10f}, {0.70f, 0.08f, 0.05f}, dark);       // diffuser
  addBox(m, {0.86f, 0.20f, 0}, {0.03f, 0.06f, 1.20f}, dark);        // skirts
  addBox(m, {-0.86f, 0.20f, 0}, {0.03f, 0.06f, 1.20f}, dark);
  return m;
}

MeshData buildCarGlow() {
  MeshData m;
  const V3 head{1.0f, 0.96f, 0.82f};
  const V3 tail{1.0f, 0.05f, 0.05f};
  for (float s : {-1.0f, 1.0f}) {
    addQuad(m, {s * 0.32f, 0.50f, 2.13f}, {s * 0.70f, 0.54f, 2.02f},
            {s * 0.70f, 0.60f, 2.00f}, {s * 0.32f, 0.56f, 2.11f},
            {s * 0.3f, 0.2f, 1.0f}, head, 2.0f);
  }
  for (float x : {-0.66f, -0.42f, 0.42f, 0.66f}) // FD quad round taillights
    addDisc(m, {x, 0.62f, -2.13f}, {0, 0, -1}, 0.09f, 12, tail, 1.5f);
  return m;
}

MeshData buildWheel() {
  MeshData m;
  addCylinderX(m, {0, 0, 0}, 0.315f, 0.11f, 14, {0.05f, 0.05f, 0.055f});
  addDisc(m, {0.115f, 0, 0}, {1, 0, 0}, 0.20f, 10, {0.62f, 0.62f, 0.65f}, 0, true);
  addDisc(m, {-0.115f, 0, 0}, {-1, 0, 0}, 0.20f, 10, {0.62f, 0.62f, 0.65f}, 0, true);
  addDisc(m, {0.12f, 0, 0}, {1, 0, 0}, 0.06f, 8, {0.15f, 0.15f, 0.16f});
  addDisc(m, {-0.12f, 0, 0}, {-1, 0, 0}, 0.06f, 8, {0.15f, 0.15f, 0.16f});
  return m;
}

MeshData buildUnitQuad() {
  MeshData m;
  addQuad(m, {-1, 0.008f, -1}, {-1, 0.008f, 1}, {1, 0.008f, 1}, {1, 0.008f, -1},
          {0, 1, 0}, {0, 0, 0}, 0.0f, 1.0f);
  return m;
}

MeshData buildGarage(const sim::Garage& g) {
  MeshData m;
  const float hx = g.hx, hz = g.hz;
  const V3 white{0.78f, 0.78f, 0.75f};
  const V3 yellow{0.85f, 0.68f, 0.05f};
  const V3 concrete{0.32f, 0.33f, 0.35f};

  // Floor: 2 m tiles with deterministic shade variation (no textures).
  for (int ix = 0; ix < 21; ++ix) {
    for (int iz = 0; iz < 13; ++iz) {
      float x0 = -hx + 2.0f * static_cast<float>(ix);
      float z0 = -hz + 2.0f * static_cast<float>(iz);
      float h = std::sin(static_cast<float>(ix) * 12.9898f +
                         static_cast<float>(iz) * 78.233f) * 43758.5453f;
      float shade = 0.16f + (h - std::floor(h)) * 0.025f;
      V3 col{shade, shade * 1.03f, shade * 1.1f};
      addQuad(m, {x0, 0, z0}, {x0, 0, z0 + 2}, {x0 + 2, 0, z0 + 2}, {x0 + 2, 0, z0},
              {0, 1, 0}, col);
    }
  }

  auto mark = [&](float x, float z, float w, float d, V3 col, float e = 0.02f) {
    addQuad(m, {x - w, 0.012f, z - d}, {x - w, 0.012f, z + d},
            {x + w, 0.012f, z + d}, {x + w, 0.012f, z - d}, {0, 1, 0}, col, e);
  };

  // Parking bays along both long walls.
  for (float s : {-1.0f, 1.0f}) {
    mark(0, s * 7.6f, 19.0f, 0.05f, white);
    for (float x = -19.0f; x <= 19.0f; x += 2.6f)
      mark(x, s * 10.2f, 0.05f, 2.6f, white);
  }
  // Center guide lines + drift circle.
  mark(0, 2.5f, 19.5f, 0.05f, yellow);
  mark(0, -2.5f, 19.5f, 0.05f, yellow);
  for (int i = 0; i < 48; ++i) {
    float a0 = 2.0f * sim::kPi * static_cast<float>(i) / 48.0f;
    float a1 = 2.0f * sim::kPi * static_cast<float>(i + 1) / 48.0f;
    float r = 5.5f;
    V3 p0{r * std::cos(a0), 0.012f, r * std::sin(a0)};
    V3 p1{r * std::cos(a1), 0.012f, r * std::sin(a1)};
    V3 o0{(r + 0.12f) * std::cos(a0), 0.012f, (r + 0.12f) * std::sin(a0)};
    V3 o1{(r + 0.12f) * std::cos(a1), 0.012f, (r + 0.12f) * std::sin(a1)};
    addQuad(m, p0, p1, o1, o0, {0, 1, 0}, {0.45f, 0.45f, 0.44f});
  }
  // Direction arrows.
  for (float x = -16.0f; x <= 16.0f; x += 8.0f) {
    for (float s : {-1.0f, 1.0f}) {
      float z = s * 1.2f;
      mark(x, z, 0.9f, 0.09f, yellow);
      addQuad(m, {x + s * 0.9f, 0.012f, z - 0.35f}, {x + s * 0.9f, 0.012f, z + 0.35f},
              {x + s * 1.5f, 0.012f, z}, {x + s * 1.5f, 0.012f, z}, {0, 1, 0}, yellow, 0.02f);
    }
  }
  // Spawn box + painted labels.
  mark(-16, 1.2f, 2.5f, 0.06f, yellow);
  mark(-16, -1.2f, 2.5f, 0.06f, yellow);
  mark(-18.5f, 0, 0.06f, 1.2f, yellow);
  addText3D(m, "B2F", {-11.0f, 0.012f, -3.0f}, {1, 0, 0}, {0, 0, -1}, 0.22f, white);
  addText3D(m, "DRIFT ZONE", {-2.6f, 0.012f, 4.4f}, {1, 0, 0}, {0, 0, -1}, 0.14f,
            {0.5f, 0.5f, 0.48f});

  // Walls (inner faces exactly at +/- hx, +/- hz to match collision).
  addBox(m, {0, 1.6f, -hz - 0.15f}, {hx + 0.3f, 1.6f, 0.15f}, concrete);
  addBox(m, {0, 1.6f, hz + 0.15f}, {hx + 0.3f, 1.6f, 0.15f}, concrete);
  addBox(m, {-hx - 0.15f, 1.6f, 0}, {0.15f, 1.6f, hz}, concrete);
  addBox(m, {hx + 0.15f, 1.6f, 0}, {0.15f, 1.6f, hz}, concrete);
  for (float s : {-1.0f, 1.0f}) // accent stripes, offset inward: no z-fighting
    addBox(m, {0, 1.0f, s * (hz - 0.01f)}, {hx, 0.08f, 0.01f}, yellow, 0.15f);
  addText3D(m, "TOKYO PARKING", {-8.5f, 2.7f, -hz + 0.02f}, {1, 0, 0}, {0, -1, 0},
            0.09f, {0.5f, 0.9f, 1.0f}, 1.2f);
  addText3D(m, "B2F", {10.5f, 2.6f, -hz + 0.02f}, {1, 0, 0}, {0, -1, 0}, 0.2f,
            {0.5f, 0.9f, 1.0f}, 1.2f);
  addText3D(m, "RX-7 ONLY", {-hx + 0.02f, 2.4f, 3.5f}, {0, 0, -1}, {0, -1, 0},
            0.12f, yellow, 0.6f);

  // Ceiling slab, beams, fluorescent fixtures.
  addBox(m, {0, 3.28f, 0}, {hx + 0.3f, 0.08f, hz + 0.3f}, {0.20f, 0.20f, 0.22f});
  for (float x = -14.0f; x <= 14.0f; x += 7.0f)
    addBox(m, {x, 3.05f, 0}, {0.12f, 0.15f, hz}, {0.24f, 0.24f, 0.26f});
  for (float lx : kLightX)
    for (float lz : kLightY)
      addBox(m, {lx, 3.17f, lz}, {1.2f, 0.03f, 0.15f}, {1.0f, 0.98f, 0.9f}, 3.0f);

  // Pillars: hazard-banded base + concrete shaft (stacked, no coplanar overlap).
  for (const sim::Pillar& p : g.pillars) {
    for (int b = 0; b < 6; ++b) {
      V3 col = (b % 2 == 0) ? V3{0.9f, 0.75f, 0.05f} : V3{0.08f, 0.08f, 0.08f};
      addBox(m, {p.c.x, 0.09f + 0.18f * static_cast<float>(b), p.c.y},
             {p.half + 0.01f, 0.09f, p.half + 0.01f}, col);
    }
    addBox(m, {p.c.x, 2.14f, p.c.y}, {p.half, 1.06f, p.half}, concrete);
  }
  return m;
}

} // namespace gfx
