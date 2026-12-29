// Exports the RX-7 exactly as rx7drift builds it, as one GLB, so a recovered game mesh
// can be set against it (tools/glb_scan.py --compare). Frame: Y-up, facing -Z, +X right (the
// convention the carmodels exports use), origin at the mid-wheelbase on the ground. One node per
// part (body, glass, headlight pods, wheels, calipers) and one primitive per material; the game's
// vertex colours ride along as COLOR_0. Usage: car_glb <output.glb>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "meshgen.hpp"

namespace {

using gfx::Vertex;
using gfx::V3;

/// Names of the material ids in meshgen.hpp `namespace mat`, in id order.
constexpr const char* kMaterialNames[] = {
    "Matte",        "Concrete", "Hazard",        "Emissive",    "Paint",       "Glass",
    "Rubber",       "Metal",    "Taillight",     "FloorPaint",  "Skid",        "Shadow",
    "Smoke",        "Flicker",  "Trim",          "GlossTrim",   "ReverseLamp", "Chmsl",
    "HeadLamp",     "TrenchGrate", "Caliper",    "Flame",       "BrakeRotor",  "Chrome",
    "ReflectorAmber", "LampGlass"};
constexpr int kMaterialCount = static_cast<int>(sizeof(kMaterialNames) / sizeof(kMaterialNames[0]));

/// GLB materials whose game shading is translucent.
bool material_blends(int id) {
    return id == static_cast<int>(gfx::mat::Glass + 0.5f) ||
           id == static_cast<int>(gfx::mat::LampGlass + 0.5f);
}

int material_id(const Vertex& v) { return static_cast<int>(v.mat + 0.5f); }

struct Part {
    std::string name;
    std::vector<Vertex> verts;    ///< car-local (+X forward, +Y up, +Z right), metres
    V3 offset{0.0f, 0.0f, 0.0f};  ///< node translation, car-local
    bool wheel{false};
    float tire_radius{0.0f};
    float tire_width{0.0f};
};

/// Car-local (X forward, Y up, Z right) -> GLB (Y up, facing -Z, X right). A pure rotation, so
/// triangle winding is unchanged.
V3 to_glb(V3 p) { return {p.z, p.y, -p.x}; }

std::vector<Part> build_parts(const drift::VehicleParams& vp) {
    const float r = gfx::kVisualWheelRadius;
    const V3 body_lift{0.0f, gfx::kCarRideHeightOffset, 0.0f};
    std::vector<Part> parts;
    parts.push_back({"body", gfx::build_car_body(vp), body_lift});
    parts.push_back({"glass", gfx::build_car_glass(vp), body_lift});
    const float hx = gfx::kHeadlightHingeX;
    const float hy = gfx::kHeadlightHingeY + gfx::kCarRideHeightOffset;
    const float hz = gfx::kHeadlightHingeZ;
    parts.push_back({"headlight_pod_left", gfx::build_headlight_pod(false), {hx, hy, -hz}});
    parts.push_back({"headlight_pod_right", gfx::build_headlight_pod(true), {hx, hy, hz}});
    constexpr const char* wheel_names[4] = {"wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"};
    constexpr const char* caliper_names[4] = {"caliper_fl", "caliper_fr", "caliper_rl", "caliper_rr"};
    for (std::size_t w = 0; w < 4; ++w) {
        const V3 hub = gfx::visual_wheel_hub(vp, w);
        const bool outer_positive_z = (w % 2 == 1);
        const bool front = (w < 2);
        const float width = front ? gfx::kFrontTireWidth : gfx::kRearTireWidth;
        parts.push_back({wheel_names[w], gfx::build_wheel(r, width, outer_positive_z), hub, true, r,
                         width});
        parts.push_back({caliper_names[w], gfx::build_brake_caliper(outer_positive_z, front), hub});
    }
    return parts;
}

/// One glTF primitive: a welded, indexed triangle list of one material, in GLB coordinates.
struct Primitive {
    int material{0};
    std::vector<std::array<float, 3>> positions;
    std::vector<std::array<float, 3>> normals;
    std::vector<std::array<float, 3>> colors;
    std::vector<std::uint32_t> indices;
};

using VertexKey = std::array<std::uint32_t, 9>;  // position, normal, colour bit patterns

VertexKey key_of(const Vertex& v) {
    const V3 pos = to_glb({v.px, v.py, v.pz});
    const V3 nrm = to_glb({v.nx, v.ny, v.nz});
    return {std::bit_cast<std::uint32_t>(pos.x),   std::bit_cast<std::uint32_t>(pos.y),
            std::bit_cast<std::uint32_t>(pos.z),   std::bit_cast<std::uint32_t>(nrm.x),
            std::bit_cast<std::uint32_t>(nrm.y),   std::bit_cast<std::uint32_t>(nrm.z),
            std::bit_cast<std::uint32_t>(v.r),     std::bit_cast<std::uint32_t>(v.g),
            std::bit_cast<std::uint32_t>(v.b)};
}

/// Splits a part's flat triangle soup by material and welds identical (position, normal, colour)
/// tuples, so shared edges are shared vertices. Triangle order is kept.
std::vector<Primitive> primitivize(const Part& part) {
    std::map<int, Primitive> by_material;
    std::map<int, std::map<VertexKey, std::uint32_t>> welds;
    for (std::size_t i = 0; i + 2 < part.verts.size(); i += 3) {
        const int m = material_id(part.verts[i]);
        Primitive& p = by_material[m];
        for (std::size_t k = 0; k < 3; ++k) {
            const Vertex& v = part.verts[i + k];
            const VertexKey key = key_of(v);
            auto& weld = welds[m];
            auto it = weld.find(key);
            if (it == weld.end()) {
                const V3 pos = to_glb({v.px, v.py, v.pz});
                const V3 nrm = to_glb({v.nx, v.ny, v.nz});
                p.positions.push_back({pos.x, pos.y, pos.z});
                p.normals.push_back({nrm.x, nrm.y, nrm.z});
                p.colors.push_back({v.r, v.g, v.b});
                it = weld.emplace(key, static_cast<std::uint32_t>(p.positions.size() - 1)).first;
            }
            p.indices.push_back(it->second);
        }
    }
    std::vector<Primitive> out;
    for (auto& [m, p] : by_material) {
        p.material = m;
        out.push_back(std::move(p));
    }
    return out;
}

std::string num(float f) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.9g", static_cast<double>(f));
    return buf;
}

/// The BIN chunk plus the bufferView and accessor tables that index into it.
struct Buffers {
    std::vector<unsigned char> bytes;
    std::string views = "[";    ///< JSON array body (closing bracket added by finish())
    std::string accessors = "[";
    std::size_t view_count{0};
    std::size_t accessor_count{0};

    /// Appends `n` bytes (zero-padded to 4) and returns the new bufferView index.
    std::size_t view(const void* data, std::size_t n) {
        while (bytes.size() % 4 != 0) bytes.push_back(0);
        const std::size_t at = bytes.size();
        const auto* p = static_cast<const unsigned char*>(data);
        bytes.insert(bytes.end(), p, p + n);
        views += (view_count == 0 ? "" : ",") + std::string("{\"buffer\":0,\"byteOffset\":") +
                 std::to_string(at) + ",\"byteLength\":" + std::to_string(n) + "}";
        return view_count++;
    }

    /// Float VEC3 accessor over `data`; POSITION accessors also carry min/max.
    std::size_t accessor_vec3(const std::vector<std::array<float, 3>>& data, bool with_min_max) {
        const std::size_t v = view(data.data(), data.size() * 12);
        std::string a = "{\"bufferView\":" + std::to_string(v) +
                        ",\"componentType\":5126,\"count\":" + std::to_string(data.size()) +
                        ",\"type\":\"VEC3\"";
        if (with_min_max) {
            std::array<float, 3> lo = data.front(), hi = data.front();
            for (const auto& q : data) {
                for (std::size_t c = 0; c < 3; ++c) {
                    lo[c] = std::min(lo[c], q[c]);
                    hi[c] = std::max(hi[c], q[c]);
                }
            }
            a += ",\"min\":[" + num(lo[0]) + "," + num(lo[1]) + "," + num(lo[2]) + "],\"max\":[" +
                 num(hi[0]) + "," + num(hi[1]) + "," + num(hi[2]) + "]";
        }
        return add(a + "}");
    }

    /// Unsigned index accessor: u16 while the primitive fits in 65536 vertices, else u32.
    std::size_t accessor_indices(const std::vector<std::uint32_t>& idx) {
        std::vector<unsigned char> raw;
        const bool wide = idx.size() > 0 && *std::max_element(idx.begin(), idx.end()) > 65535u;
        for (const std::uint32_t v : idx) {
            raw.push_back(static_cast<unsigned char>(v & 0xff));
            raw.push_back(static_cast<unsigned char>((v >> 8) & 0xff));
            if (wide) {
                raw.push_back(static_cast<unsigned char>((v >> 16) & 0xff));
                raw.push_back(static_cast<unsigned char>((v >> 24) & 0xff));
            }
        }
        const std::size_t v = view(raw.data(), raw.size());
        return add("{\"bufferView\":" + std::to_string(v) + ",\"componentType\":" +
                   (wide ? "5125" : "5123") + ",\"count\":" + std::to_string(idx.size()) +
                   ",\"type\":\"SCALAR\"}");
    }

    std::size_t add(const std::string& accessor_json) {
        accessors += (accessor_count == 0 ? "" : ",") + accessor_json;
        return accessor_count++;
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <output.glb>\n", argv[0]);
        return 2;
    }
    const drift::VehicleParams vp{};
    const std::vector<Part> parts = build_parts(vp);
    Buffers buffers;

    std::string nodes = "[", meshes = "[", part_records = "[";
    std::uint64_t total_tris = 0, total_verts = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const Part& part = parts[i];
        const V3 t = to_glb(part.offset);
        const std::string comma = (i == 0 ? "" : ",");
        nodes += comma + "{\"name\":\"" + part.name + "\",\"mesh\":" + std::to_string(i) +
                 ",\"translation\":[" + num(t.x) + "," + num(t.y) + "," + num(t.z) + "]}";

        meshes += comma + "{\"name\":\"" + part.name + "\",\"primitives\":[";
        std::uint64_t tris = 0, verts = 0;
        const std::vector<Primitive> prims = primitivize(part);
        for (std::size_t j = 0; j < prims.size(); ++j) {
            const Primitive& p = prims[j];
            tris += p.indices.size() / 3;
            verts += p.positions.size();
            const std::size_t position = buffers.accessor_vec3(p.positions, true);
            const std::size_t normal = buffers.accessor_vec3(p.normals, false);
            const std::size_t color = buffers.accessor_vec3(p.colors, false);
            const std::size_t indices = buffers.accessor_indices(p.indices);
            meshes += (j == 0 ? "" : ",") + std::string("{\"attributes\":{\"POSITION\":") +
                      std::to_string(position) + ",\"NORMAL\":" + std::to_string(normal) +
                      ",\"COLOR_0\":" + std::to_string(color) + "},\"indices\":" +
                      std::to_string(indices) + ",\"material\":" + std::to_string(p.material) + "}";
        }
        meshes += "]}";
        total_tris += tris;
        total_verts += verts;
        part_records += comma + "{\"slot\":\"" + part.name + "\",\"translation\":[" + num(t.x) + "," +
                        num(t.y) + "," + num(t.z) + "],\"vertices\":" + std::to_string(verts) +
                        ",\"triangles\":" + std::to_string(tris) +
                        (part.wheel ? ",\"tire_radius\":" + num(part.tire_radius) +
                                         ",\"width\":" + num(part.tire_width)
                                   : "") +
                        "}";
    }

    std::string materials = "[";
    for (int m = 0; m < kMaterialCount; ++m) {
        const bool blend = material_blends(m);
        materials += (m == 0 ? "" : ",") + std::string("{\"name\":\"") + kMaterialNames[m] +
                     "\",\"doubleSided\":true,\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1," +
                     (blend ? "0.35" : "1") + "]},\"alphaMode\":\"" + (blend ? "BLEND" : "OPAQUE") +
                     "\",\"extras\":{\"mat\":" + std::to_string(m) + "}}";
    }

    std::string json = "{\"asset\":{\"version\":\"2.0\",\"generator\":\"rx7drift-car-glb\"},";
    json += "\"extras\":{\"source\":\"rx7drift car, as built by game/car_mesh.cpp\",";
    json += "\"frame\":\"Y-up, facing -Z, +X right; origin at the mid-wheelbase on the ground\",";
    json += "\"wheelbase\":" + num(static_cast<float>(vp.wheelbase)) + ",";
    json += "\"track_front\":" + num(2.0f * gfx::kFrontWheelTrackHalf) + ",";
    json += "\"track_rear\":" + num(2.0f * gfx::kRearWheelTrackHalf) + ",";
    json += "\"vertices\":" + std::to_string(total_verts) + ",";
    json += "\"triangles\":" + std::to_string(total_tris) + ",\"wheels\":[";
    for (std::size_t w = 0; w < 4; ++w) {
        const Part& p = parts[4 + 2 * w];
        const V3 t = to_glb(p.offset);
        json += (w == 0 ? "" : ",");
        json += "{\"bone\":\"" + p.name + "\",\"translation\":[" + num(t.x) + "," + num(t.y) + "," +
                num(t.z) + "],\"sizing\":{\"tire_radius\":" + num(p.tire_radius) +
                ",\"width\":" + num(p.tire_width) + "}}";
    }
    json += "],\"parts\":" + part_records + "]},";
    json += "\"scene\":0,\"scenes\":[{\"nodes\":[";
    for (std::size_t i = 0; i < parts.size(); ++i) json += (i == 0 ? "" : ",") + std::to_string(i);
    json += "]}],\"nodes\":" + nodes + "],\"meshes\":" + meshes + "],\"materials\":" + materials +
            "],\"accessors\":" + buffers.accessors + "],\"bufferViews\":" + buffers.views + "],";
    json += "\"buffers\":[{\"byteLength\":" + std::to_string(buffers.bytes.size()) + "}]}";

    while (json.size() % 4 != 0) json.push_back(' ');
    while (buffers.bytes.size() % 4 != 0) buffers.bytes.push_back(0);
    const std::uint32_t total = 12 + 8 + static_cast<std::uint32_t>(json.size()) + 8 +
                                static_cast<std::uint32_t>(buffers.bytes.size());
    std::FILE* f = std::fopen(argv[1], "wb");
    if (!f) {
        std::fprintf(stderr, "cannot open '%s' for writing\n", argv[1]);
        return 1;
    }
    const std::uint32_t header[] = {0x46546c67, 2, total};
    std::fwrite(header, 4, 3, f);
    const std::uint32_t json_header[] = {static_cast<std::uint32_t>(json.size()), 0x4e4f534a};
    std::fwrite(json_header, 4, 2, f);
    std::fwrite(json.data(), 1, json.size(), f);
    const std::uint32_t bin_header[] = {static_cast<std::uint32_t>(buffers.bytes.size()),
                                        0x004e4942};
    std::fwrite(bin_header, 4, 2, f);
    std::fwrite(buffers.bytes.data(), 1, buffers.bytes.size(), f);
    std::fclose(f);
    std::printf("wrote %s: %zu parts, %llu triangles, %llu vertices, %u bytes\n", argv[1],
                parts.size(), static_cast<unsigned long long>(total_tris),
                static_cast<unsigned long long>(total_verts), total);
    return 0;
}
