#include "geometry.hpp"
#include "physics/math.hpp"

#include <cmath>

namespace rx7::app {

namespace {

using rx7::phys::Vec3;

void pushTri(std::vector<Vertex3D>& out,
             const Vec3& a,
             const Vec3& b,
             const Vec3& c,
             const Vec3& n,
             const float col[4]) {
  out.push_back(Vertex3D{{a.x, a.y, a.z}, {n.x, n.y, n.z}, {col[0], col[1], col[2], col[3]}});
  out.push_back(Vertex3D{{b.x, b.y, b.z}, {n.x, n.y, n.z}, {col[0], col[1], col[2], col[3]}});
  out.push_back(Vertex3D{{c.x, c.y, c.z}, {n.x, n.y, n.z}, {col[0], col[1], col[2], col[3]}});
}

// CCW outward quad (a -> b -> c -> d)
void pushQuad(std::vector<Vertex3D>& out,
              const Vec3& a,
              const Vec3& b,
              const Vec3& c,
              const Vec3& d,
              const float col[4]) {
  const Vec3 n = rx7::phys::normalize3(rx7::phys::cross3(b - a, c - a));
  pushTri(out, a, b, c, n, col);
  pushTri(out, a, c, d, n, col);
}

void pushBox(std::vector<Vertex3D>& out,
             float cx,
             float cy,
             float cz,
             float hx,
             float hy,
             float hz,
             const float col[4]) {
  const float x0 = cx - hx;
  const float x1 = cx + hx;
  const float y0 = cy - hy;
  const float y1 = cy + hy;
  const float z0 = cz - hz;
  const float z1 = cz + hz;

  // +Y top
  pushQuad(out, {x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}, col);
  // -Y bottom
  pushQuad(out, {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, col);
  // +Z rear
  pushQuad(out, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, col);
  // -Z front
  pushQuad(out, {x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, col);
  // +X right
  pushQuad(out, {x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, col);
  // -X left
  pushQuad(out, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}, col);
}

// Tapered 8-vertex frustum box for sleek FD3S RX-7 bodywork & fastback cabin
void pushTaperedBox(std::vector<Vertex3D>& out,
                    float y0,
                    float y1,
                    float bx0,
                    float bx1,
                    float bz0,
                    float bz1,
                    float tx0,
                    float tx1,
                    float tz0,
                    float tz1,
                    const float col[4]) {
  const Vec3 b00{bx0, y0, bz0};
  const Vec3 b10{bx1, y0, bz0};
  const Vec3 b11{bx1, y0, bz1};
  const Vec3 b01{bx0, y0, bz1};

  const Vec3 t00{tx0, y1, tz0};
  const Vec3 t10{tx1, y1, tz0};
  const Vec3 t11{tx1, y1, tz1};
  const Vec3 t01{tx0, y1, tz1};

  pushQuad(out, t01, t11, t10, t00, col);  // top
  pushQuad(out, b00, b10, b11, b01, col);  // bottom
  pushQuad(out, b01, b11, t11, t01, col);  // +Z rear
  pushQuad(out, b10, b00, t00, t10, col);  // -Z front
  pushQuad(out, b11, b10, t10, t11, col);  // +X right
  pushQuad(out, b00, b01, t01, t00, col);  // -X left
}

void pushFloorDecalRect(std::vector<Vertex3D>& out,
                        float cx,
                        float cz,
                        float hx,
                        float hz,
                        float y,
                        const float col[4]) {
  pushQuad(out,
           {cx - hx, y, cz + hz},
           {cx + hx, y, cz + hz},
           {cx + hx, y, cz - hz},
           {cx - hx, y, cz - hz},
           col);
}

void buildGarage(ProceduralMeshes& meshes, const rx7::phys::GarageMap& map) {
  const float hw = static_cast<float>(map.halfWidth);
  const float hl = static_cast<float>(map.halfLength);
  const float ch = static_cast<float>(map.ceilingHeight);

  constexpr float kFloorCol[4] = {0.14f, 0.15f, 0.17f, 3.0f};
  constexpr float kCeilCol[4] = {0.09f, 0.095f, 0.11f, 0.0f};
  constexpr float kWallCol[4] = {0.20f, 0.21f, 0.23f, 0.0f};
  constexpr float kWallStripe[4] = {0.82f, 0.24f, 0.08f, 0.0f};
  constexpr float kPillarCol[4] = {0.26f, 0.27f, 0.29f, 0.0f};
  constexpr float kHazardYel[4] = {0.92f, 0.72f, 0.06f, 0.0f};
  constexpr float kHazardBlk[4] = {0.07f, 0.07f, 0.08f, 0.0f};
  constexpr float kLightCol[4] = {0.94f, 0.98f, 1.00f, 2.0f};
  constexpr float kBeamCol[4] = {0.13f, 0.14f, 0.16f, 0.0f};

  // Floor at y = 0.0 (CCW upward)
  pushQuad(meshes.garageSolid, {-hw, 0.0f, hl}, {hw, 0.0f, hl}, {hw, 0.0f, -hl}, {-hw, 0.0f, -hl}, kFloorCol);
  // Ceiling at y = ch (CCW downward)
  pushQuad(meshes.garageSolid, {-hw, ch, -hl}, {hw, ch, -hl}, {hw, ch, hl}, {-hw, ch, hl}, kCeilCol);

  // Perimeter walls (extruded outward so interior faces sit at exact +/-hw and +/-hl)
  pushBox(meshes.garageSolid, 0.0f, ch * 0.5f, -hl - 0.5f, hw + 1.0f, ch * 0.5f, 0.5f, kWallCol);
  pushBox(meshes.garageSolid, 0.0f, ch * 0.5f, hl + 0.5f, hw + 1.0f, ch * 0.5f, 0.5f, kWallCol);
  pushBox(meshes.garageSolid, -hw - 0.5f, ch * 0.5f, 0.0f, 0.5f, ch * 0.5f, hl, kWallCol);
  pushBox(meshes.garageSolid, hw + 0.5f, ch * 0.5f, 0.0f, 0.5f, ch * 0.5f, hl, kWallCol);

  // Wall safety bumper stripe (offset 0.025 m inward from wall faces -> zero z-fighting)
  const float stripeY = 0.95f;
  const float stripeH = 0.16f;
  pushBox(meshes.garageSolid, 0.0f, stripeY, -hl + 0.025f, hw - 0.05f, stripeH, 0.025f, kWallStripe);
  pushBox(meshes.garageSolid, 0.0f, stripeY, hl - 0.025f, hw - 0.05f, stripeH, 0.025f, kWallStripe);
  pushBox(meshes.garageSolid, -hw + 0.025f, stripeY, 0.0f, 0.025f, stripeH, hl - 0.05f, kWallStripe);
  pushBox(meshes.garageSolid, hw - 0.025f, stripeY, 0.0f, 0.025f, stripeH, hl - 0.05f, kWallStripe);

  // Overhead concrete ceiling beams + glowing fluorescent light tubes
  for (float bz = -42.0f; bz <= 42.0f; bz += 14.0f) {
    pushBox(meshes.garageSolid, 0.0f, ch - 0.25f, bz, hw, 0.25f, 0.35f, kBeamCol);
    for (float lx = -36.0f; lx <= 36.0f; lx += 12.0f) {
      pushBox(meshes.garageSolid, lx, ch - 0.10f, bz + 3.5f, 1.6f, 0.06f, 0.14f, kLightCol);
    }
  }

  // Structural concrete pillars with non-coplanar yellow/black Tokyo bumper bands
  for (const auto& p : map.pillars) {
    const float cx = static_cast<float>(p.center.x);
    const float cz = static_cast<float>(p.center.z);
    const float phw = static_cast<float>(p.halfWidth);
    const float phl = static_cast<float>(p.halfLength);

    pushBox(meshes.garageSolid, cx, ch * 0.5f, cz, phw, ch * 0.5f, phl, kPillarCol);
    // Extruded safety collar (+0.015 m beyond pillar faces to prevent z-fighting)
    pushBox(meshes.garageSolid, cx, 0.35f, cz, phw + 0.015f, 0.18f, phl + 0.015f, kHazardYel);
    pushBox(meshes.garageSolid, cx, 0.72f, cz, phw + 0.015f, 0.18f, phl + 0.015f, kHazardBlk);
    pushBox(meshes.garageSolid, cx, 1.09f, cz, phw + 0.015f, 0.18f, phl + 0.015f, kHazardYel);
  }

  // Floor markings at y = 0.015 m (clear of y = 0.0 floor, below y = 0.025 m skid marks)
  constexpr float kMarkY = 0.015f;
  constexpr float kLineWhite[4] = {0.82f, 0.84f, 0.86f, 4.0f};
  constexpr float kLineYellow[4] = {0.95f, 0.74f, 0.10f, 4.0f};
  constexpr float kLineRed[4] = {0.86f, 0.20f, 0.14f, 4.0f};

  // Perimeter yellow guide line
  pushFloorDecalRect(meshes.garageMarkings, 0.0f, -hl + 2.2f, hw - 2.2f, 0.12f, kMarkY, kLineYellow);
  pushFloorDecalRect(meshes.garageMarkings, 0.0f, hl - 2.2f, hw - 2.2f, 0.12f, kMarkY, kLineYellow);
  pushFloorDecalRect(meshes.garageMarkings, -hw + 2.2f, 0.0f, 0.12f, hl - 2.2f, kMarkY, kLineYellow);
  pushFloorDecalRect(meshes.garageMarkings, hw - 2.2f, 0.0f, 0.12f, hl - 2.2f, kMarkY, kLineYellow);

  // Parking bay stalls along East and West outer walls
  for (float pz = -46.0f; pz <= 46.0f; pz += 4.0f) {
    pushFloorDecalRect(meshes.garageMarkings, -hw + 5.0f, pz, 2.6f, 0.08f, kMarkY, kLineWhite);
    pushFloorDecalRect(meshes.garageMarkings, hw - 5.0f, pz, 2.6f, 0.08f, kMarkY, kLineWhite);
  }

  // Center drift corridor dashed lines
  for (float dz = -44.0f; dz <= 44.0f; dz += 6.0f) {
    if (std::abs(dz) > 13.0f) {
      pushFloorDecalRect(meshes.garageMarkings, 0.0f, dz, 0.12f, 1.6f, kMarkY, kLineWhite);
    }
  }

  // Central octagonal drift ring in the open gymkhana plaza
  constexpr int kSegs = 32;
  constexpr float kRInner = 9.6f;
  constexpr float kROuter = 10.1f;
  for (int i = 0; i < kSegs; ++i) {
    const float a0 = static_cast<float>(i) * static_cast<float>(rx7::phys::kTwoPi) / static_cast<float>(kSegs);
    const float a1 = static_cast<float>(i + 1) * static_cast<float>(rx7::phys::kTwoPi) / static_cast<float>(kSegs);
    const float c0 = std::cos(a0);
    const float s0 = std::sin(a0);
    const float c1 = std::cos(a1);
    const float s1 = std::sin(a1);
    const float* segCol = (i % 2 == 0) ? kLineYellow : kLineRed;
    pushQuad(meshes.garageMarkings,
             {c0 * kRInner, kMarkY, s0 * kRInner},
             {c0 * kROuter, kMarkY, s0 * kROuter},
             {c1 * kROuter, kMarkY, s1 * kROuter},
             {c1 * kRInner, kMarkY, s1 * kRInner},
             segCol);
  }
}

void buildRX7(ProceduralMeshes& meshes) {
  // FD3S Mazda RX-7 in Competition Yellow Mica (#F5C71A)
  // Local frame: +X right, +Y up, -Z forward, +Z rear; wheel contact rests at y = 0.
  constexpr float kYellow[4] = {0.94f, 0.72f, 0.06f, 1.0f};
  constexpr float kDarkTrim[4] = {0.06f, 0.065f, 0.075f, 0.0f};
  constexpr float kGlass[4] = {0.05f, 0.07f, 0.10f, 1.0f};
  constexpr float kHeadlight[4] = {1.0f, 0.96f, 0.84f, 2.0f};
  constexpr float kTailRed[4] = {0.95f, 0.07f, 0.05f, 2.0f};
  constexpr float kChrome[4] = {0.68f, 0.72f, 0.76f, 1.0f};

  // Lower sculpted chassis tub (y: 0.20 -> 0.56)
  pushTaperedBox(meshes.rx7Body,
                 0.20f, 0.56f,
                 -0.84f, 0.84f, -2.06f, 2.04f,
                 -0.87f, 0.87f, -2.12f, 2.08f,
                 kYellow);

  // Upper beltline & flared FD3S fenders (y: 0.56 -> 0.82)
  pushTaperedBox(meshes.rx7Body,
                 0.56f, 0.82f,
                 -0.87f, 0.87f, -2.10f, 2.06f,
                 -0.80f, 0.80f, -1.96f, 1.94f,
                 kYellow);

  // Sleek low-slung fastback greenhouse (y: 0.82 -> 1.22)
  pushTaperedBox(meshes.rx7Body,
                 0.82f, 1.22f,
                 -0.72f, 0.72f, -0.52f, 1.32f,
                 -0.56f, 0.56f, -0.02f, 0.88f,
                 kGlass);

  // Roof skin panel cleanly above glass top (+0.015 m)
  pushTaperedBox(meshes.rx7Body,
                 1.22f, 1.25f,
                 -0.55f, 0.55f, -0.01f, 0.86f,
                 -0.52f, 0.52f, 0.02f, 0.82f,
                 kYellow);

  // Front lip splitter, side skirts & rear diffuser (matte black carbon trim)
  pushBox(meshes.rx7Body, 0.0f, 0.16f, -2.06f, 0.86f, 0.04f, 0.14f, kDarkTrim);
  pushBox(meshes.rx7Body, -0.86f, 0.18f, 0.0f, 0.04f, 0.05f, 1.22f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.86f, 0.18f, 0.0f, 0.04f, 0.05f, 1.22f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.0f, 0.19f, 2.02f, 0.78f, 0.07f, 0.10f, kDarkTrim);

  // Iconic FD3S front grille mouth & pop-up headlight housings (raised slightly)
  pushBox(meshes.rx7Body, 0.0f, 0.36f, -2.11f, 0.44f, 0.10f, 0.04f, kDarkTrim);
  pushBox(meshes.rx7Body, -0.56f, 0.84f, -1.68f, 0.17f, 0.08f, 0.16f, kYellow);
  pushBox(meshes.rx7Body, 0.56f, 0.84f, -1.68f, 0.17f, 0.08f, 0.16f, kYellow);
  pushBox(meshes.rx7Body, -0.56f, 0.83f, -1.85f, 0.15f, 0.06f, 0.02f, kHeadlight);
  pushBox(meshes.rx7Body, 0.56f, 0.83f, -1.85f, 0.15f, 0.06f, 0.02f, kHeadlight);

  // Side mirrors
  pushBox(meshes.rx7Body, -0.88f, 0.90f, -0.34f, 0.09f, 0.05f, 0.08f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.88f, 0.90f, -0.34f, 0.09f, 0.05f, 0.08f, kDarkTrim);

  // FD3S GT rear wing (uprights + curved-feel blade + endplates)
  pushBox(meshes.rx7Body, -0.54f, 0.98f, 1.76f, 0.03f, 0.18f, 0.10f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.54f, 0.98f, 1.76f, 0.03f, 0.18f, 0.10f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.0f, 1.15f, 1.78f, 0.82f, 0.028f, 0.15f, kDarkTrim);
  pushBox(meshes.rx7Body, -0.83f, 1.15f, 1.78f, 0.02f, 0.10f, 0.17f, kYellow);
  pushBox(meshes.rx7Body, 0.83f, 1.15f, 1.78f, 0.02f, 0.10f, 0.17f, kYellow);

  // Dual stainless rotary exhaust tips
  pushBox(meshes.rx7Body, 0.44f, 0.21f, 2.13f, 0.05f, 0.05f, 0.09f, kChrome);
  pushBox(meshes.rx7Body, 0.58f, 0.21f, 2.13f, 0.05f, 0.05f, 0.09f, kChrome);

  // Recessed black taillight surround panel (+0.015 m proud of rear deck)
  pushBox(meshes.rx7Body, 0.0f, 0.67f, 2.07f, 0.72f, 0.095f, 0.02f, kDarkTrim);

  // Iconic FD3S glowing quad taillight clusters (separate mesh so brake brightness modulates dynamically)
  pushBox(meshes.rx7BrakeLights, -0.52f, 0.67f, 2.095f, 0.12f, 0.06f, 0.015f, kTailRed);
  pushBox(meshes.rx7BrakeLights, -0.26f, 0.67f, 2.095f, 0.10f, 0.06f, 0.015f, kTailRed);
  pushBox(meshes.rx7BrakeLights, 0.26f, 0.67f, 2.095f, 0.10f, 0.06f, 0.015f, kTailRed);
  pushBox(meshes.rx7BrakeLights, 0.52f, 0.67f, 2.095f, 0.12f, 0.06f, 0.015f, kTailRed);
}

void buildWheel(ProceduralMeshes& meshes) {
  // Cylinder wheel aligned along X axis (radius 0.315 m, width 0.24 m)
  constexpr int kSegs = 18;
  constexpr float kRadius = 0.315f;
  constexpr float kRimRadius = 0.21f;
  constexpr float kHalfW = 0.12f;
  constexpr float kTireCol[4] = {0.06f, 0.06f, 0.065f, 0.0f};
  constexpr float kRimCol[4] = {0.62f, 0.50f, 0.30f, 1.0f};  // Bronze JDM TE37-style wheel

  for (int i = 0; i < kSegs; ++i) {
    const float a0 = static_cast<float>(i) * static_cast<float>(rx7::phys::kTwoPi) / static_cast<float>(kSegs);
    const float a1 = static_cast<float>(i + 1) * static_cast<float>(rx7::phys::kTwoPi) / static_cast<float>(kSegs);
    const float c0 = std::cos(a0);
    const float s0 = std::sin(a0);
    const float c1 = std::cos(a1);
    const float s1 = std::sin(a1);

    // Outer tread band
    pushQuad(meshes.wheel,
             {-kHalfW, c0 * kRadius, s0 * kRadius},
             {kHalfW, c0 * kRadius, s0 * kRadius},
             {kHalfW, c1 * kRadius, s1 * kRadius},
             {-kHalfW, c1 * kRadius, s1 * kRadius},
             kTireCol);

    // Sidewalls (+X and -X)
    pushTri(meshes.wheel,
            {kHalfW, 0.0f, 0.0f},
            {kHalfW, c1 * kRadius, s1 * kRadius},
            {kHalfW, c0 * kRadius, s0 * kRadius},
            {1.0f, 0.0f, 0.0f},
            kTireCol);
    pushTri(meshes.wheel,
            {-kHalfW, 0.0f, 0.0f},
            {-kHalfW, c0 * kRadius, s0 * kRadius},
            {-kHalfW, c1 * kRadius, s1 * kRadius},
            {-1.0f, 0.0f, 0.0f},
            kTireCol);

    // Bronze rim face slightly proud (+0.008 m) to show wheel spin cleanly without z-fighting
    if (i % 3 != 0) {
      pushTri(meshes.wheel,
              {kHalfW + 0.008f, 0.0f, 0.0f},
              {kHalfW + 0.008f, c1 * kRimRadius, s1 * kRimRadius},
              {kHalfW + 0.008f, c0 * kRimRadius, s0 * kRimRadius},
              {1.0f, 0.0f, 0.0f},
              kRimCol);
      pushTri(meshes.wheel,
              {-kHalfW - 0.008f, 0.0f, 0.0f},
              {-kHalfW - 0.008f, c0 * kRimRadius, s0 * kRimRadius},
              {-kHalfW - 0.008f, c1 * kRimRadius, s1 * kRimRadius},
              {-1.0f, 0.0f, 0.0f},
              kRimCol);
    }
  }
}

}  // namespace

ProceduralMeshes buildAllProceduralMeshes(const rx7::phys::GarageMap& map) {
  ProceduralMeshes meshes{};
  buildGarage(meshes, map);
  buildRX7(meshes);
  buildWheel(meshes);
  return meshes;
}

}  // namespace rx7::app
