#include "garage.hpp"

#include <array>
#include <cmath>
#include <limits>

namespace rx7 {

TokyoGarage::TokyoGarage() {
    // Structural pillars arranged in a spacious 4x2 grid for sweeping drifts,
    // figure-eights, and tight pillar-clip transitions.
    const float pillarXs[4] = {-24.0f, -8.0f, 8.0f, 24.0f};
    const float pillarZs[2] = {-10.0f, 10.0f};

    for (float px : pillarXs) {
        for (float pz : pillarZs) {
            obstacles_.push_back({{px, pz}, {0.85f, 0.85f}, GarageLayers::kCeilingY, true});
        }
    }

    // Two central low concrete median islands to define hairpins and chicanes
    obstacles_.push_back({{-16.0f, 0.0f}, {3.2f, 0.85f}, 0.55f, false});
    obstacles_.push_back({{16.0f, 0.0f}, {3.2f, 0.85f}, 0.55f, false});

    // Overhead fluorescent ceiling strip lights across the deck
    const float lightXs[6] = {-36.0f, -22.0f, -8.0f, 8.0f, 22.0f, 36.0f};
    const float lightZs[3] = {-20.0f, 0.0f, 20.0f};
    for (int ix = 0; ix < 6; ++ix) {
        for (int iz = 0; iz < 3; ++iz) {
            lights_.push_back({{lightXs[ix], lightZs[iz]}, 5.2f, ((ix + iz) % 2 == 0)});
        }
    }

    // Outer perimeter lane guide lines (yellow Japanese drift-deck edge stripes)
    markings_.push_back({{0.0f, -29.8f}, {87.0f, 0.22f}, 0.0f, true});
    markings_.push_back({{0.0f, 29.8f}, {87.0f, 0.22f}, 0.0f, true});
    markings_.push_back({{-43.8f, 0.0f}, {0.22f, 59.8f}, 0.0f, true});
    markings_.push_back({{43.8f, 0.0f}, {0.22f, 59.8f}, 0.0f, true});

    // Inner lane center dashed lines along north & south sweepers
    for (float x = -34.0f; x <= 34.0f; x += 6.5f) {
        markings_.push_back({{x, 20.0f}, {3.0f, 0.16f}, 0.0f, false});
        markings_.push_back({{x, -20.0f}, {3.0f, 0.16f}, 0.0f, false});
    }

    // Parking bay dividers along top and bottom concrete margins
    for (float x = -38.0f; x <= 38.0f; x += 4.0f) {
        markings_.push_back({{x, -27.2f}, {0.14f, 4.8f}, 0.0f, false});
        markings_.push_back({{x, 27.2f}, {0.14f, 4.8f}, 0.0f, false});
    }

    // Central drift arena box outline between pillars
    markings_.push_back({{0.0f, 6.2f}, {12.0f, 0.18f}, 0.0f, true});
    markings_.push_back({{0.0f, -6.2f}, {12.0f, 0.18f}, 0.0f, true});
}

CollisionResult TokyoGarage::ResolveCarFootprint(
    Vec2& pos,
    float yaw,
    float carHalfLength,
    float carHalfWidth) const {
    CollisionResult result;
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    // 8-point perimeter sample (4 corners + 4 mid-edges) for accurate OBB vs AABB contact
    const std::array<Vec2, 8> localPts = {{
        { carHalfLength,  carHalfWidth},
        { carHalfLength, -carHalfWidth},
        {-carHalfLength,  carHalfWidth},
        {-carHalfLength, -carHalfWidth},
        { carHalfLength,  0.0f},
        {-carHalfLength,  0.0f},
        { 0.0f,           carHalfWidth},
        { 0.0f,          -carHalfWidth},
    }};

    const float wallMargin = 0.05f;
    const float maxWallX = halfWidth_ - wallMargin;
    const float maxWallZ = halfLength_ - wallMargin;

    for (int iter = 0; iter < 4; ++iter) {
        bool anyPenetration = false;

        // 1. Check outer garage perimeter walls
        for (const Vec2& lp : localPts) {
            Vec2 wp = pos + fwd * lp.x + right * lp.y;

            auto applyWallPush = [&](float pen, const Vec2& n) {
                if (pen > 0.0f) {
                    pos += n * pen;
                    result.correction += n * pen;
                    if (!result.hit || pen > result.penetration) {
                        result.hit = true;
                        result.normal = n;
                        result.contactPoint = wp;
                        result.penetration = pen;
                        result.hitPillar = false;
                    }
                    anyPenetration = true;
                }
            };

            if (wp.x > maxWallX)  applyWallPush(wp.x - maxWallX,  {-1.0f,  0.0f});
            if (wp.x < -maxWallX) applyWallPush(-maxWallX - wp.x, { 1.0f,  0.0f});
            if (wp.y > maxWallZ)  applyWallPush(wp.y - maxWallZ,  { 0.0f, -1.0f});
            if (wp.y < -maxWallZ) applyWallPush(-maxWallZ - wp.y, { 0.0f,  1.0f});
        }

        // 2. Check concrete pillars and islands (including curb collar radius)
        for (const BoxObstacle& obs : obstacles_) {
            const float pad = obs.isPillar ? 0.16f : 0.06f;
            const float hx = obs.halfSize.x + pad;
            const float hz = obs.halfSize.y + pad;

            const float maxCarR = std::sqrt(carHalfLength * carHalfLength + carHalfWidth * carHalfWidth);
            const float maxObsR = std::sqrt(hx * hx + hz * hz);
            const Vec2 diff = pos - obs.center;
            if (LengthSq(diff) > (maxCarR + maxObsR + 0.5f) * (maxCarR + maxObsR + 0.5f)) {
                continue;
            }

            for (const Vec2& lp : localPts) {
                Vec2 wp = pos + fwd * lp.x + right * lp.y;
                float dx = wp.x - obs.center.x;
                float dz = wp.y - obs.center.y;

                if (std::fabs(dx) < hx && std::fabs(dz) < hz) {
                    float penX = hx - std::fabs(dx);
                    float penZ = hz - std::fabs(dz);
                    Vec2 n{0.0f, 0.0f};
                    float pen = 0.0f;
                    if (penX < penZ) {
                        n = {(dx >= 0.0f) ? 1.0f : -1.0f, 0.0f};
                        pen = penX;
                    } else {
                        n = {0.0f, (dz >= 0.0f) ? 1.0f : -1.0f};
                        pen = penZ;
                    }
                    pos += n * pen;
                    result.correction += n * pen;
                    if (!result.hit || pen > result.penetration) {
                        result.hit = true;
                        result.normal = n;
                        result.contactPoint = wp;
                        result.penetration = pen;
                        result.hitPillar = obs.isPillar;
                    }
                    anyPenetration = true;
                }
            }

            const std::array<Vec2, 4> obsCorners = {{
                {obs.center.x + hx, obs.center.y + hz},
                {obs.center.x + hx, obs.center.y - hz},
                {obs.center.x - hx, obs.center.y + hz},
                {obs.center.x - hx, obs.center.y - hz},
            }};
            for (const Vec2& oc : obsCorners) {
                Vec2 rel = oc - pos;
                float localX = Dot(rel, fwd);
                float localY = Dot(rel, right);
                if (std::fabs(localX) < carHalfLength && std::fabs(localY) < carHalfWidth) {
                    float penX = carHalfLength - std::fabs(localX);
                    float penY = carHalfWidth - std::fabs(localY);
                    Vec2 n{0.0f, 0.0f};
                    float pen = 0.0f;
                    if (penX < penY) {
                        n = fwd * ((localX >= 0.0f) ? -1.0f : 1.0f);
                        pen = penX;
                    } else {
                        n = right * ((localY >= 0.0f) ? -1.0f : 1.0f);
                        pen = penY;
                    }
                    pos += n * pen;
                    result.correction += n * pen;
                    if (!result.hit || pen > result.penetration) {
                        result.hit = true;
                        result.normal = n;
                        result.contactPoint = oc;
                        result.penetration = pen;
                        result.hitPillar = obs.isPillar;
                    }
                    anyPenetration = true;
                }
            }
        }

        if (!anyPenetration) break;
    }

    return result;
}

float TokyoGarage::NearestPillarClearance(const Vec2& pos, float carRadius) const {
    float best = std::numeric_limits<float>::max();
    for (const BoxObstacle& obs : obstacles_) {
        if (!obs.isPillar) continue;
        float dx = std::max(0.0f, std::fabs(pos.x - obs.center.x) - (obs.halfSize.x + 0.16f));
        float dz = std::max(0.0f, std::fabs(pos.y - obs.center.y) - (obs.halfSize.y + 0.16f));
        float dist = std::sqrt(dx * dx + dz * dz) - carRadius;
        if (dist < best) best = dist;
    }
    return best;
}

} // namespace rx7

