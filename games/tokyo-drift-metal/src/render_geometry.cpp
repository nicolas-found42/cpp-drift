#include "render_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numbers>
#include <string>

namespace drift::visual {
namespace {
constexpr float pi = std::numbers::pi_v<float>;
constexpr Color concrete{0.22F, 0.25F, 0.28F};
constexpr Color paint{0.70F, 0.065F, 0.035F};
constexpr Color dark{0.014F, 0.021F, 0.028F};
constexpr Color glass{0.025F, 0.071F, 0.09F};
constexpr Color teal{0.22F, 0.96F, 0.84F};
constexpr Color amber{1.0F, 0.63F, 0.22F};
constexpr Color white{0.85F, 0.91F, 0.94F};

Vertex vertex(V3 point, V3 normal, Color color, float roughness, float emission) {
    return {{point.x, point.y, point.z}, {normal.x, normal.y, normal.z},
            {color.r, color.g, color.b, color.a}, {roughness, emission}};
}

void triangle(Mesh& mesh, V3 a, V3 b, V3 c, Color color,
              float roughness = 0.8F, float emission = 0.0F) {
    const V3 normal = normalized(cross(b - a, c - a));
    mesh.push_back(vertex(a, normal, color, roughness, emission));
    mesh.push_back(vertex(b, normal, color, roughness, emission));
    mesh.push_back(vertex(c, normal, color, roughness, emission));
}

std::array<std::uint8_t, 7> glyph(char c) {
    switch (c) {
    case 'A': return {14,17,17,31,17,17,17};
    case 'B': return {30,17,17,30,17,17,30};
    case 'C': return {14,17,16,16,16,17,14};
    case 'D': return {30,17,17,17,17,17,30};
    case 'E': return {31,16,16,30,16,16,31};
    case 'F': return {31,16,16,30,16,16,16};
    case 'G': return {14,17,16,23,17,17,15};
    case 'H': return {17,17,17,31,17,17,17};
    case 'I': return {14,4,4,4,4,4,14};
    case 'J': return {7,2,2,2,2,18,12};
    case 'K': return {17,18,20,24,20,18,17};
    case 'L': return {16,16,16,16,16,16,31};
    case 'M': return {17,27,21,21,17,17,17};
    case 'N': return {17,25,21,19,17,17,17};
    case 'O': return {14,17,17,17,17,17,14};
    case 'P': return {30,17,17,30,16,16,16};
    case 'Q': return {14,17,17,17,21,18,13};
    case 'R': return {30,17,17,30,20,18,17};
    case 'S': return {15,16,16,14,1,1,30};
    case 'T': return {31,4,4,4,4,4,4};
    case 'U': return {17,17,17,17,17,17,14};
    case 'V': return {17,17,17,17,17,10,4};
    case 'W': return {17,17,17,21,21,21,10};
    case 'X': return {17,17,10,4,10,17,17};
    case 'Y': return {17,17,10,4,4,4,4};
    case 'Z': return {31,1,2,4,8,16,31};
    case '0': return {14,17,19,21,25,17,14};
    case '1': return {4,12,4,4,4,4,14};
    case '2': return {14,17,1,2,4,8,31};
    case '3': return {30,1,1,14,1,1,30};
    case '4': return {2,6,10,18,31,2,2};
    case '5': return {31,16,16,30,1,1,30};
    case '6': return {14,16,16,30,17,17,14};
    case '7': return {31,1,2,4,8,8,8};
    case '8': return {14,17,17,14,17,17,14};
    case '9': return {14,17,17,15,1,1,14};
    case '-': return {0,0,0,31,0,0,0};
    case '+': return {0,4,4,31,4,4,0};
    case '/': return {1,1,2,4,8,16,16};
    case ':': return {0,4,4,0,4,4,0};
    case '.': return {0,0,0,0,0,6,6};
    case '%': return {25,25,2,4,8,19,19};
    case '[': return {14,8,8,8,8,8,14};
    case ']': return {14,2,2,2,2,2,14};
    default: return {};
    }
}

void text3D(Mesh& mesh, std::string_view text, V3 origin, V3 right, V3 down,
            float pixel, Color color, float emission = 0.0F) {
    float offset = 0.0F;
    for (const char c : text) {
        const auto rows = glyph(c);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            for (unsigned int col = 0; col < 5U; ++col) {
                if ((static_cast<unsigned int>(rows[row]) & (1U << (4U - col))) == 0U) continue;
                const V3 a = origin + right * (offset + static_cast<float>(col) * pixel)
                                   + down * (static_cast<float>(row) * pixel);
                quad(mesh, a, a + right * pixel, a + right * pixel + down * pixel,
                     a + down * pixel, color, 0.8F, emission);
            }
        }
        offset += 6.0F * pixel;
    }
}

void disc(Mesh& mesh, V3 center, float radiusX, float radiusZ, Color color) {
    constexpr int sides = 36;
    for (int i = 0; i < sides; ++i) {
        const float a = static_cast<float>(i) * (2.0F * pi / static_cast<float>(sides));
        const float b = static_cast<float>(i + 1) * (2.0F * pi / static_cast<float>(sides));
        triangle(mesh, center, center + V3{std::cos(b) * radiusX, 0, std::sin(b) * radiusZ},
                 center + V3{std::cos(a) * radiusX, 0, std::sin(a) * radiusZ}, color);
    }
}

void cylinderZ(Mesh& mesh, V3 center, float radius, float length, Color color,
               float roughness, int segments = 28) {
    for (int i = 0; i < segments; ++i) {
        const float a = static_cast<float>(i) * (2.0F * pi / static_cast<float>(segments));
        const float b = static_cast<float>(i + 1) * (2.0F * pi / static_cast<float>(segments));
        const V3 a0 = center + V3{radius * std::cos(a), radius * std::sin(a), -length * 0.5F};
        const V3 a1 = center + V3{radius * std::cos(a), radius * std::sin(a), length * 0.5F};
        const V3 b0 = center + V3{radius * std::cos(b), radius * std::sin(b), -length * 0.5F};
        const V3 b1 = center + V3{radius * std::cos(b), radius * std::sin(b), length * 0.5F};
        quad(mesh, a0, a1, b1, b0, color, roughness);
        triangle(mesh, center + V3{0,0,-length * 0.5F}, a0, b0, color, roughness);
        triangle(mesh, center + V3{0,0,length * 0.5F}, b1, a1, color, roughness);
    }
}

V3 yaw(V3 point, float angle) {
    const float c = std::cos(angle), s = std::sin(angle);
    return {point.x * c - point.z * s, point.y, point.x * s + point.z * c};
}

void transform(Mesh& mesh, std::size_t start, V3 translation, float heading,
               float pitch = 0.0F, float roll = 0.0F) {
    const auto orient = [heading, pitch, roll](V3 p) {
        const float cp = std::cos(pitch), sp = std::sin(pitch);
        const float cr = std::cos(roll), sr = std::sin(roll);
        p = {cp * p.x - sp * p.y, sp * p.x + cp * p.y, p.z};
        p = {p.x, cr * p.y - sr * p.z, sr * p.y + cr * p.z};
        return yaw(p, heading);
    };
    for (std::size_t i = start; i < mesh.size(); ++i) {
        auto& v = mesh[i];
        const V3 point = orient({v.position[0], v.position[1], v.position[2]}) + translation;
        const V3 normal = orient({v.normal[0], v.normal[1], v.normal[2]});
        v.position[0] = point.x; v.position[1] = point.y; v.position[2] = point.z;
        v.normal[0] = normal.x; v.normal[1] = normal.y; v.normal[2] = normal.z;
    }
}

void hudRect(Mesh& mesh, const HudLayout& layout, Rect r, Color color) {
    const float w = static_cast<float>(layout.width), h = static_cast<float>(layout.height);
    const auto p = [w,h](float x, float y) { return V3{2.0F * x / w - 1.0F, 1.0F - 2.0F * y / h, 0.0F}; };
    quad(mesh, p(r.x,r.y), p(r.x+r.width,r.y), p(r.x+r.width,r.y+r.height),
         p(r.x,r.y+r.height), color, 1.0F, 1.0F);
}

void hudText(Mesh& mesh, const HudLayout& layout, std::string_view text, float x,
             float y, float pixel, Color color) {
    float offset = 0.0F;
    for (const char c : text) {
        const auto rows = glyph(c);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            for (unsigned int col = 0; col < 5U; ++col) {
                if ((static_cast<unsigned int>(rows[row]) & (1U << (4U - col))) != 0U)
                    hudRect(mesh, layout, {x + offset + static_cast<float>(col) * pixel,
                        y + static_cast<float>(row) * pixel, pixel, pixel}, color);
            }
        }
        offset += 6.0F * pixel;
    }
}

std::string integerString(double value) {
    char buffer[40]{};
    const double safe = std::isfinite(value) ? std::clamp(value, -9999999.0, 9999999.0) : 0.0;
    const int result = std::snprintf(buffer, sizeof(buffer), "%d", static_cast<int>(std::lround(safe)));
    return result > 0 ? std::string(buffer) : std::string("0");
}
} // namespace

V3 operator+(V3 a, V3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
V3 operator-(V3 a, V3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
V3 operator*(V3 a, float scale) { return {a.x*scale,a.y*scale,a.z*scale}; }
float dot(V3 a, V3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
V3 cross(V3 a, V3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
V3 normalized(V3 value) {
    const float magnitude = std::sqrt(dot(value,value));
    return magnitude > 1.0e-8F ? value * (1.0F/magnitude) : V3{0,1,0};
}
Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix result{};
    for (std::size_t col = 0; col < 4U; ++col)
        for (std::size_t row = 0; row < 4U; ++row)
            for (std::size_t k = 0; k < 4U; ++k)
                result[col*4U+row] += a[k*4U+row]*b[col*4U+k];
    return result;
}
Matrix perspective(float verticalFov, float aspect, float nearPlane, float farPlane) {
    const float f = 1.0F/std::tan(verticalFov*0.5F);
    return {f/aspect,0,0,0, 0,f,0,0, 0,0,farPlane/(nearPlane-farPlane),-1,
            0,0,nearPlane*farPlane/(nearPlane-farPlane),0};
}
Matrix lookAt(V3 eye, V3 target) {
    const V3 forward = normalized(target-eye);
    const V3 right = normalized(cross(forward,{0,1,0}));
    const V3 up = cross(right,forward);
    return {right.x,up.x,-forward.x,0, right.y,up.y,-forward.y,0,
            right.z,up.z,-forward.z,0, -dot(right,eye),-dot(up,eye),dot(forward,eye),1};
}
CameraPose desiredCameraPose(const VehicleState& state,const Garage& garage,int cameraMode) {
    const V3 car{static_cast<float>(state.position.x),0,static_cast<float>(state.position.z)};
    const V3 direction{static_cast<float>(std::cos(state.heading)),0,static_cast<float>(std::sin(state.heading))};
    const float velocity=static_cast<float>(std::hypot(state.velocity.x,state.velocity.z));
    V3 eye=car-direction*(cameraMode==0?7.6F+std::min(velocity*0.08F,2.0F):12.5F);
    eye.y=cameraMode==0?3.35F:5.45F;
    eye.x=std::clamp(eye.x,-static_cast<float>(garage.halfX)+1.1F,static_cast<float>(garage.halfX)-1.1F);
    eye.z=std::clamp(eye.z,-static_cast<float>(garage.halfZ)+1.1F,static_cast<float>(garage.halfZ)-1.1F);
    return {eye,car+direction*1.15F+V3{0,0.70F,0}};
}
Matrix sceneProjection(int pixelWidth,int pixelHeight,int logicalHeight) {
    const float aspect=static_cast<float>(std::max(pixelWidth,1))/static_cast<float>(std::max(pixelHeight,1));
    // Preserve a minimum horizontal field of view in portrait windows.
    const float verticalFov=std::max(1.0F,2.0F*std::atan(std::tan(0.55F)/aspect));
    Matrix projection=perspective(verticalFov,aspect,0.10F,220.0F);
    // A short window has little world area between the top controls and lower
    // instruments. Move the vanishing point upward, rather than shrinking text.
    // clipY += offset*clipW; the RH projection has clipW = -viewZ.
    const float offset=0.24F*std::clamp((500.0F-static_cast<float>(logicalHeight))/140.0F,0.0F,1.0F);
    projection[9]-=offset;
    return projection;
}

void quad(Mesh& mesh, V3 a, V3 b, V3 c, V3 d, Color color, float roughness, float emission) {
    triangle(mesh,a,b,c,color,roughness,emission);
    triangle(mesh,a,c,d,color,roughness,emission);
}
void box(Mesh& mesh, V3 center, V3 size, Color color, float roughness, float emission) {
    const V3 lo = center-size*0.5F, hi = center+size*0.5F;
    quad(mesh,{lo.x,hi.y,lo.z},{lo.x,hi.y,hi.z},{hi.x,hi.y,hi.z},{hi.x,hi.y,lo.z},color,roughness,emission);
    quad(mesh,{lo.x,lo.y,lo.z},{hi.x,lo.y,lo.z},{hi.x,lo.y,hi.z},{lo.x,lo.y,hi.z},color,roughness,emission);
    quad(mesh,{hi.x,lo.y,lo.z},{hi.x,hi.y,lo.z},{hi.x,hi.y,hi.z},{hi.x,lo.y,hi.z},color,roughness,emission);
    quad(mesh,{lo.x,lo.y,hi.z},{lo.x,hi.y,hi.z},{lo.x,hi.y,lo.z},{lo.x,lo.y,lo.z},color,roughness,emission);
    quad(mesh,{lo.x,lo.y,hi.z},{hi.x,lo.y,hi.z},{hi.x,hi.y,hi.z},{lo.x,hi.y,hi.z},color,roughness,emission);
    quad(mesh,{lo.x,hi.y,lo.z},{hi.x,hi.y,lo.z},{hi.x,lo.y,lo.z},{lo.x,lo.y,lo.z},color,roughness,emission);
}

Mesh makeGarageMesh(const Garage& garage) {
    Mesh mesh;
    mesh.reserve(120000U);
    const float hx = static_cast<float>(garage.halfX), hz = static_cast<float>(garage.halfZ);
    box(mesh,{0,-0.18F,0},{hx*2.0F+1.0F,0.36F,hz*2.0F+1.0F},{0.12F,0.15F,0.17F},0.36F);
    box(mesh,{0,6.55F,0},{hx*2.0F+1.0F,0.45F,hz*2.0F+1.0F},{0.15F,0.17F,0.20F},0.95F);
    // Structural barriers exactly share their inner boundary with the solver.
    for (const float sign : {-1.0F,1.0F}) {
        box(mesh,{sign*(hx+0.25F),1.0F,0},{0.5F,2.0F,hz*2.0F+1.0F},concrete);
        box(mesh,{0,1.0F,sign*(hz+0.25F)},{hx*2.0F,2.0F,0.5F},concrete);
        box(mesh,{sign*(hx+0.04F),2.03F,0},{0.16F,0.10F,hz*2.0F},{0.62F,0.68F,0.68F},0.24F);
        box(mesh,{0,2.03F,sign*(hz+0.04F)},{hx*2.0F,0.10F,0.16F},{0.62F,0.68F,0.68F},0.24F);
        // Back-to-back parking bays, a wide unbroken central drifting lane.
        for (int bay = -9; bay <= 9; ++bay) {
            const float x = static_cast<float>(bay)*4.1F;
            box(mesh,{x,0.008F,sign*23.0F},{0.07F,0.008F,10.0F},{0.69F,0.71F,0.61F},0.8F);
            text3D(mesh,integerString(static_cast<double>(bay+10)),{x+0.4F,0.016F,sign*27.5F},
                   {1,0,0},{0,0,sign},0.15F,{0.53F,0.57F,0.54F});
        }
        box(mesh,{0,0.009F,sign*18.0F},{hx*2.0F-2.0F,0.01F,0.08F},{0.75F,0.66F,0.30F});
    }
    for (const auto& pillar : garage.pillars) {
        const float x = static_cast<float>(pillar.center.x), z = static_cast<float>(pillar.center.z);
        const float sx = static_cast<float>(pillar.halfExtents.x)*2.0F;
        const float sz = static_cast<float>(pillar.halfExtents.z)*2.0F;
        disc(mesh,{x,0.003F,z},sx*1.3F,sz*1.3F,{0.018F,0.027F,0.030F,0.45F});
        box(mesh,{x,3.15F,z},{sx,6.30F,sz},concrete);
        box(mesh,{x,0.65F,z},{sx+0.016F,1.30F,sz+0.016F},{0.75F,0.51F,0.13F});
        for (int stripe = 0; stripe < 5; ++stripe) {
            const float y = 0.12F+static_cast<float>(stripe)*0.25F;
            box(mesh,{x,y,z},{sx+0.025F,0.105F,sz+0.025F},{0.07F,0.08F,0.075F});
        }
        for (const float sign : {-1.0F,1.0F}) {
            box(mesh,{x,3.4F,z+sign*(sz*0.5F+0.018F)},{sx*0.98F,0.92F,0.025F},{0.02F,0.25F,0.24F});
            text3D(mesh,"P3",{x-0.42F,3.65F,z+sign*(sz*0.5F+0.036F)},
                   {1,0,0},{0,-1,0},0.075F,white,0.45F);
        }
    }
    for (int i = -3; i <= 3; ++i) {
        const float x = static_cast<float>(i)*12.0F;
        box(mesh,{x,5.96F,0},{0.65F,0.65F,hz*2.0F},concrete);
        for (const float z : {-23.0F,-8.0F,8.0F,23.0F}) {
            box(mesh,{x+2.2F,6.16F,z},{3.7F,0.13F,0.52F},{0.07F,0.09F,0.10F});
            box(mesh,{x+2.2F,6.075F,z},{3.5F,0.05F,0.32F},
                (i%2==0)?Color{0.65F,0.88F,1.0F}:Color{1.0F,0.81F,0.56F},0.45F,2.7F);
        }
    }
    // Utility pipes and a teal guide rail keep the ceiling legible in motion.
    for (const float z : {-4.1F,-4.5F,4.1F})
        box(mesh,{0,5.89F,z},{hx*2.0F,0.10F,0.10F},{0.34F,0.17F,0.13F},0.6F);
    for (int x = -38; x <= 38; x += 8) {
        box(mesh,{static_cast<float>(x),0.012F,0},{3.2F,0.01F,0.085F},{0.62F,0.67F,0.64F});
        const float f = static_cast<float>(x);
        triangle(mesh,{f+1.7F,0.02F,-3.3F},{f+0.6F,0.02F,-3.85F},
                 {f+0.6F,0.02F,-2.75F},{0.69F,0.72F,0.63F});
    }
    // Suspended signs, positioned clear of the driving volume and camera.
    box(mesh,{hx-0.45F,4.55F,0},{0.12F,2.50F,15.5F},{0.015F,0.080F,0.085F});
    text3D(mesh,"TOKYO / P3",{hx-0.53F,5.35F,-5.3F},{0,0,1},{0,-1,0},0.18F,teal,1.0F);
    text3D(mesh,"NIGHT SESSION",{hx-0.54F,3.89F,-2.7F},{0,0,1},{0,-1,0},0.07F,white,0.45F);
    box(mesh,{-hx+0.45F,4.3F,0},{0.12F,1.7F,16.0F},{0.035F,0.06F,0.08F});
    text3D(mesh,"ROTARY CLUB",{-hx+0.53F,4.84F,6.4F},{0,0,-1},{0,-1,0},0.19F,amber,1.0F);
    // A deterministic procedural skyline visible between the safety barriers and ceiling.
    for (int i = -8; i <= 8; ++i) {
        const float x = static_cast<float>(i)*10.0F;
        const float height = 11.0F+static_cast<float>((i*i+7)%9)*2.8F;
        for (const float sign : {-1.0F,1.0F}) {
            const float z = sign*(hz+19.0F+static_cast<float>((i*i)%4)*3.0F);
            box(mesh,{x,height*0.5F-1.0F,z},{7.2F,height,8.0F},{0.025F,0.035F,0.055F},0.8F);
            for (int row = 1; row < static_cast<int>(height/2.6F); ++row)
                for (int col = 0; col < 4; ++col) {
                    if ((row*7+col*3+i*i)%4==0) continue;
                    box(mesh,{x-2.5F+static_cast<float>(col)*1.6F,
                        static_cast<float>(row)*2.4F,z-sign*4.02F},{0.67F,1.10F,0.04F},
                        ((row+col)%3==0)?amber:Color{0.25F,0.52F,0.65F},0.8F,1.2F);
                }
        }
    }
    return mesh;
}

Mesh makeCarMesh(const VehicleState& state, const Controls& controls) {
    Mesh mesh;
    mesh.reserve(15000U);
    const V3 position{static_cast<float>(state.position.x),0,static_cast<float>(state.position.z)};
    const float heading = static_cast<float>(state.heading);
    const std::size_t shadowStart = mesh.size();
    disc(mesh,{0,0.022F,0},2.55F,1.13F,{0.002F,0.006F,0.007F,0.56F});
    transform(mesh,shadowStart,position,heading);
    const std::size_t bodyStart = mesh.size();
    struct Station { float x, width, height; };
    constexpr std::array stations{
        Station{-2.11F,0.70F,0.58F},Station{-1.88F,0.83F,0.69F},Station{-1.35F,0.89F,0.76F},
        Station{-0.80F,0.88F,0.77F},Station{0.0F,0.85F,0.73F},Station{0.75F,0.87F,0.67F},
        Station{1.28F,0.86F,0.60F},Station{1.79F,0.80F,0.50F},Station{2.13F,0.69F,0.43F}};
    const auto ring = [](Station s) {
        float arch = 0.35F;
        for (const float axle : {-1.275F,1.15F}) {
            const float dx=s.x-axle;
            constexpr float radius=0.385F;
            if(std::abs(dx)<radius)
                arch=std::max(arch,0.335F+std::sqrt(radius*radius-dx*dx)+0.018F);
        }
        const float shoulder=std::max(s.height-0.10F,arch+0.035F);
        return std::array<V3,10>{{{s.x,s.height+0.035F,0},{s.x,s.height,s.width*0.67F},
            {s.x,shoulder,s.width},{s.x,arch,s.width},{s.x,0.25F,s.width*0.70F},
            {s.x,0.24F,0},{s.x,0.25F,-s.width*0.81F},{s.x,0.35F,-s.width},
            {s.x,shoulder,-s.width},{s.x,s.height,-s.width*0.67F}}};
    };
    const auto symmetricRing=[&ring](Station s) {
        auto points=ring(s);
        points[6]={s.x,points[4].y,-points[4].z};
        points[7]={s.x,points[3].y,-points[3].z};
        return points;
    };
    for (std::size_t i = 0; i+1U < stations.size(); ++i) {
        const int subdivisions=std::max(1,static_cast<int>(std::ceil((stations[i+1U].x-stations[i].x)/0.065F)));
        const auto stationAt=[&stations,i,subdivisions](int part) {
            const float t=static_cast<float>(part)/static_cast<float>(subdivisions);
            const auto a=stations[i],b=stations[i+1U];
            return Station{std::lerp(a.x,b.x,t),std::lerp(a.width,b.width,t),std::lerp(a.height,b.height,t)};
        };
        for(int part=0;part<subdivisions;++part) {
            const auto a=symmetricRing(stationAt(part)), b=symmetricRing(stationAt(part+1));
            for (std::size_t k = 0; k < a.size(); ++k) {
                const std::size_t next=(k+1U)%a.size();
                quad(mesh,a[k],a[next],b[next],b[k],paint,0.18F);
            }
        }
    }
    for (const Station end : {stations.front(),stations.back()}) {
        const auto points=symmetricRing(end);
        for (std::size_t k=0;k<points.size();++k) {
            const auto a=points[k],b=points[(k+1U)%points.size()];
            triangle(mesh,{end.x,0.43F,0},end.x<0.0F?b:a,end.x<0.0F?a:b,paint,0.18F);
        }
    }
    // FD's bubble cabin, curved rear glass and rounded roof are independent lofts.
    quad(mesh,{-1.53F,0.77F,-0.64F},{-1.02F,1.16F,-0.52F},{-1.02F,1.16F,0.52F},
         {-1.53F,0.77F,0.64F},glass,0.08F);
    quad(mesh,{0.53F,0.75F,0.63F},{0.02F,1.16F,0.50F},{0.02F,1.16F,-0.50F},
         {0.53F,0.75F,-0.63F},glass,0.075F);
    box(mesh,{-0.50F,1.17F,0},{1.10F,0.07F,1.02F},paint,0.16F);
    for (const float side : {-1.0F,1.0F}) {
        quad(mesh,{-1.45F,0.78F,side*0.675F},{-1.00F,1.125F,side*0.54F},
             {0.01F,1.125F,side*0.525F},{0.47F,0.77F,side*0.67F},glass,0.1F);
        box(mesh,{-0.10F,0.72F,side*0.842F},{1.25F,0.032F,0.015F},{0.16F,0.015F,0.01F},0.25F);
        box(mesh,{-0.41F,0.70F,side*0.865F},{0.18F,0.028F,0.018F},{0.30F,0.33F,0.32F},0.2F);
        box(mesh,{0.26F,0.83F,side*0.86F},{0.23F,0.115F,0.19F},paint,0.17F);
        box(mesh,{0.20F,0.83F,side*0.87F},{0.015F,0.08F,0.16F},glass,0.1F);
        box(mesh,{-0.16F,0.29F,side*0.88F},{2.20F,0.10F,0.10F},{0.09F,0.014F,0.012F},0.4F);
        box(mesh,{-1.64F,0.93F,side*0.59F},{0.12F,0.32F,0.10F},dark,0.4F);
        // Raised pop-up lamps make the FD recognizable even at chase distance.
        box(mesh,{1.32F,0.66F,side*0.51F},{0.44F,0.24F,0.35F},paint,0.2F);
        box(mesh,{1.548F,0.67F,side*0.51F},{0.018F,0.16F,0.27F},{0.80F,0.91F,1.0F},0.1F,3.0F);
        box(mesh,{1.93F,0.36F,side*0.57F},{0.12F,0.065F,0.25F},amber,0.3F,0.65F);
        const Color tail = controls.brake>0.1 || controls.handbrake>0.1 ? Color{1,0.015F,0.005F} : Color{0.42F,0.008F,0.005F};
        box(mesh,{-2.138F,0.53F,side*0.46F},{0.035F,0.19F,0.55F},dark,0.18F);
        for(const float lensZ : {0.34F,0.59F}) {
            const V3 center{-2.16F,0.53F,side*lensZ};
            for(int segment=0;segment<20;++segment) {
                const float a=static_cast<float>(segment)*2.0F*pi/20.0F;
                const float b=static_cast<float>(segment+1)*2.0F*pi/20.0F;
                triangle(mesh,center,center+V3{0,0.073F*std::cos(b),0.073F*std::sin(b)},
                         center+V3{0,0.073F*std::cos(a),0.073F*std::sin(a)},tail,0.2F,2.0F);
            }
        }
    }
    box(mesh,{-1.65F,1.085F,0},{0.36F,0.08F,1.78F},paint,0.19F);
    box(mesh,{2.135F,0.30F,0},{0.025F,0.12F,1.02F},dark,0.8F);
    box(mesh,{-2.145F,0.47F,0},{0.025F,0.17F,0.35F},{0.70F,0.76F,0.69F});
    text3D(mesh,"13B",{-2.162F,0.525F,-0.135F},{0,0,1},{0,-1,0},0.016F,dark);
    triangle(mesh,{1.95F,0.485F,0},{1.82F,0.511F,-0.06F},{1.82F,0.511F,0.06F},{0.80F,0.81F,0.78F},0.15F);
    transform(mesh,bodyStart,position,heading,static_cast<float>(state.pitch),static_cast<float>(state.roll));
    // Wheel meshes are unsprung: body roll does not lift all four tires from the floor.
    for (std::size_t i=0;i<4U;++i) {
        const bool front=i<2U;
        const float side=(i%2U==0U)?-1.0F:1.0F;
        const V3 wheelCenter{front?1.15F:-1.275F,0.335F,side*0.73F};
        const float steer=front?static_cast<float>(state.steering):0.0F;
        const std::size_t start=mesh.size();
        cylinderZ(mesh,{0,0,0},0.335F,0.25F,{0.018F,0.021F,0.023F},0.92F);
        cylinderZ(mesh,{0,0,side*0.134F},0.225F,0.012F,{0.13F,0.15F,0.16F},0.25F);
        cylinderZ(mesh,{0,0,side*0.146F},0.055F,0.02F,{0.58F,0.64F,0.67F},0.15F,16);
        const float spin=static_cast<float>(state.wheels[i].rotationAngle);
        for (int spoke=0;spoke<5;++spoke) {
            const float a=static_cast<float>(spoke)*2.0F*pi/5.0F+spin;
            const V3 tangent{-std::sin(a)*0.026F,std::cos(a)*0.026F,0};
            const V3 inner{std::cos(a)*0.045F,std::sin(a)*0.045F,side*0.153F};
            const V3 outer{std::cos(a)*0.212F,std::sin(a)*0.212F,side*0.153F};
            quad(mesh,inner-tangent,outer-tangent,outer+tangent,inner+tangent,{0.72F,0.74F,0.73F},0.16F);
        }
        transform(mesh,start,wheelCenter,steer);
        transform(mesh,start,position,heading);
    }
    return mesh;
}

bool Rect::contains(float pointX,float pointY) const {
    return pointX>=x && pointY>=y && pointX<x+width && pointY<y+height;
}
HudLayout makeHudLayout(int logicalWidth,int logicalHeight) {
    HudLayout layout;
    layout.width=std::max(logicalWidth,1); layout.height=std::max(logicalHeight,1);
    const bool shortWindow=logicalHeight<700;
    layout.compact=logicalWidth<700 || shortWindow;
    const float w=static_cast<float>(layout.width),h=static_cast<float>(layout.height);
    layout.scale=std::clamp(std::min(w/380.0F,h/620.0F),0.72F,1.0F);
    const float margin=layout.compact?12.0F:24.0F;
    const float usable=std::max(1.0F,w-2.0F*margin);
    layout.header={margin,margin,usable,layout.compact?47.0F:53.0F};
    const float buttonHeight=30.0F;
    const float buttonWidth=std::min(100.0F,(usable-18.0F)/4.0F);
    const float buttonTop=margin+layout.header.height+8.0F;
    constexpr std::array actions{UiAction::Reset,UiAction::Mute,UiAction::Pause,UiAction::Camera};
    for (std::size_t i=0;i<4U;++i)
        layout.buttons[i]={{margin+static_cast<float>(i)*(buttonWidth+6.0F),buttonTop,
                            buttonWidth,buttonHeight},actions[i]};
    const float helpHeight=shortWindow?40.0F:(layout.compact?52.0F:37.0F);
    layout.help={margin,h-margin-helpHeight,usable,helpHeight};
    const float speedHeight=shortWindow?81.0F:(layout.compact?103.0F:120.0F);
    layout.speed={margin,layout.help.y-speedHeight-8.0F,
                  layout.compact?std::min(usable,356.0F):392.0F,speedHeight};
    return layout;
}
UiAction hitTest(const HudLayout& layout,int logicalX,int logicalY) {
    for (const auto& button:layout.buttons)
        if(button.rect.contains(static_cast<float>(logicalX),static_cast<float>(logicalY))) return button.action;
    return UiAction::None;
}
Mesh makeHudMesh(const HudLayout& layout,const VehicleState& state,
                 const Controls& controls,const FrameInfo& frame) {
    Mesh mesh;
    mesh.reserve(24000U);
    const Color panel{0.012F,0.030F,0.040F,0.87F};
    const Color mutedText{0.47F,0.61F,0.64F};
    const float margin=layout.header.x;
    hudRect(mesh,layout,layout.header,panel);
    hudRect(mesh,layout,{margin,layout.header.y,3,layout.header.height},teal);
    const float titlePixel=layout.compact?1.8F:2.4F;
    hudText(mesh,layout,"TOKYO // ROTARY",margin+12,layout.header.y+10,titlePixel,white);
    hudText(mesh,layout,"SHIBAURA P3  /  MAZDA RX-7 FD",margin+12,layout.header.y+31,1.0F,mutedText);
    for (const auto& button:layout.buttons) {
        const bool active=(button.action==UiAction::Mute && frame.muted) ||
                          (button.action==UiAction::Pause && frame.paused);
        hudRect(mesh,layout,button.rect,active?Color{0.17F,0.34F,0.33F,0.96F}:panel);
        std::string_view label;
        switch(button.action) {
        case UiAction::Reset: label="R RESET"; break;
        case UiAction::Mute: label=frame.muted?"M UNMUTE":"M MUTE"; break;
        case UiAction::Pause: label=frame.paused?"P RESUME":"P PAUSE"; break;
        case UiAction::Camera: label="C VIEW"; break;
        default: label=""; break;
        }
        const float pixel=std::min(1.25F,(button.rect.width-8.0F)/(6.0F*static_cast<float>(label.size())));
        const float length=static_cast<float>(label.size())*6.0F*pixel;
        hudText(mesh,layout,label,button.rect.x+(button.rect.width-length)*0.5F,
                button.rect.y+(button.rect.height-7.0F*pixel)*0.5F,pixel,active?teal:white);
    }
    const Rect sp=layout.speed;
    hudRect(mesh,layout,sp,panel);
    hudRect(mesh,layout,{sp.x,sp.y,3,sp.height},state.drifting?amber:teal);
    const double kmh=std::hypot(state.velocity.x,state.velocity.z)*3.6;
    hudText(mesh,layout,integerString(kmh),sp.x+14,sp.y+12,layout.compact?4.7F:5.7F,white);
    hudText(mesh,layout,"KM/H",sp.x+114,sp.y+33,1.2F,mutedText);
    hudText(mesh,layout,state.gear<0?"R":"G"+integerString(static_cast<double>(state.gear)),
            sp.x+114,sp.y+13,1.45F,teal);
    const float infoX=sp.x+sp.width-130.0F;
    hudText(mesh,layout,state.drifting?"DRIFT":"GRIP",infoX,sp.y+13,1.35F,state.drifting?amber:teal);
    hudText(mesh,layout,integerString(state.driftScore)+" PTS",infoX,sp.y+32,1.15F,white);
    const float barY=sp.y+(layout.compact?59.0F:72.0F);
    const float barWidth=sp.width-28.0F;
    hudRect(mesh,layout,{sp.x+14,barY,barWidth,5},{0.09F,0.16F,0.18F});
    const float rpm=static_cast<float>(std::clamp(state.rpm/9000.0,0.0,1.0));
    hudRect(mesh,layout,{sp.x+14,barY,barWidth*rpm,5},rpm>0.88F?amber:teal);
    hudText(mesh,layout,integerString(state.rpm)+" RPM",sp.x+14,barY+11,1.0F,mutedText);
    const double slipAngle=std::atan2(state.velocity.z,state.velocity.x)-state.heading;
    const double angleDeg=std::abs(std::remainder(slipAngle,2.0*std::numbers::pi))*180.0/std::numbers::pi;
    hudText(mesh,layout,"SLIP "+integerString(kmh>3.0?angleDeg:0.0),infoX,barY+11,1.0F,mutedText);
    // Four load cells show suspension transfer without requiring a graph or legend overlay.
    if (!layout.compact) {
        const float loadX=sp.x+sp.width+14.0F;
        const Rect loadPanel{loadX,sp.y,91.0F,sp.height};
        hudRect(mesh,layout,loadPanel,panel);
        hudText(mesh,layout,"LOAD",loadX+12,sp.y+12,1.2F,mutedText);
        const double total=state.wheels[0].normalLoad+state.wheels[1].normalLoad+
                           state.wheels[2].normalLoad+state.wheels[3].normalLoad;
        for(std::size_t i=0;i<4U;++i) {
            const float x=loadX+15.0F+static_cast<float>(i%2U)*33.0F;
            const float y=sp.y+37.0F+static_cast<float>(i/2U)*36.0F;
            hudRect(mesh,layout,{x,y,20,26},{0.08F,0.14F,0.16F});
            const float fraction=static_cast<float>(std::clamp(total>0.0?state.wheels[i].normalLoad/total*2.6:0.0,0.0,1.0));
            hudRect(mesh,layout,{x,y+26.0F*(1.0F-fraction),20,26.0F*fraction},teal);
        }
    }
    if (frame.showHelp) {
        hudRect(mesh,layout,layout.help,panel);
        const float y=layout.help.y+10.0F;
        if(layout.compact) {
            hudText(mesh,layout,"W/S DRIVE/BRAKE   A/D STEER",margin+10,y,1.05F,white);
            hudText(mesh,layout,"SPACE HANDBRAKE   F1 HELP",margin+10,y+18,1.0F,mutedText);
        } else {
            hudText(mesh,layout,"W/S OR ARROWS DRIVE  /  A/D STEER  /  SPACE HANDBRAKE  /  F1 HELP",margin+12,y,1.25F,white);
        }
    }
    if(controls.handbrake>0.1)
        hudText(mesh,layout,"HANDBRAKE",sp.x+sp.width-100,sp.y-16,1.2F,amber);
    if(!frame.audioAvailable)
        hudText(mesh,layout,"AUDIO UNAVAILABLE",margin+4,layout.buttons[0].rect.y+40,1.0F,amber);
    if(frame.paused) {
        const float w=std::min(static_cast<float>(layout.width)-24.0F,270.0F);
        const float x=(static_cast<float>(layout.width)-w)*0.5F;
        const float y=std::max(layout.buttons[0].rect.y+45.0F,sp.y-84.0F);
        hudRect(mesh,layout,{x,y,w,65},panel);
        hudText(mesh,layout,"PAUSED",x+(w-126.0F)*0.5F,y+12,3.0F,teal);
        hudText(mesh,layout,"P TO RESUME",x+(w-79.2F)*0.5F,y+42,1.2F,white);
    }
    return mesh;
}
} // namespace drift::visual
