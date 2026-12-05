#include "geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>

namespace drift::gfx {
namespace {
constexpr float pi = std::numbers::pi_v<float>;
constexpr Color teal{0.10F, 0.77F, 0.69F, 1.0F};
constexpr Color ivory{0.83F, 0.85F, 0.78F, 1.0F};
constexpr Color amber{1.0F, 0.43F, 0.12F, 1.0F};
constexpr Color dark{0.016F, 0.027F, 0.039F, 1.0F};

std::array<std::uint8_t, 7> glyph(char value) {
    switch (value) {
    case 'A': return {14,17,17,31,17,17,17};
    case 'B': return {30,17,17,30,17,17,30};
    case 'C': return {14,17,16,16,16,17,14};
    case 'D': return {30,17,17,17,17,17,30};
    case 'E': return {31,16,16,30,16,16,31};
    case 'F': return {31,16,16,30,16,16,16};
    case 'G': return {14,17,16,23,17,17,15};
    case 'H': return {17,17,17,31,17,17,17};
    case 'I': return {31,4,4,4,4,4,31};
    case 'J': return {7,2,2,2,18,18,12};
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
    case '/': return {1,1,2,4,8,16,16};
    case '-': return {0,0,0,31,0,0,0};
    case '+': return {0,4,4,31,4,4,0};
    case '.': return {0,0,0,0,0,12,12};
    case ':': return {0,12,12,0,12,12,0};
    case '>': return {16,8,4,2,4,8,16};
    case '<': return {1,2,4,8,4,2,1};
    case '[': return {14,8,8,8,8,8,14};
    case ']': return {14,2,2,2,2,2,14};
    case '!': return {4,4,4,4,4,0,4};
    case '=': return {0,0,31,0,31,0,0};
    default: return {};
    }
}

void vertex(Mesh& mesh, V3 position, V3 normal, Color color, float roughness,
            float emission, float kind) {
    mesh.push_back({{position.x,position.y,position.z,1.0F},
                    {normal.x,normal.y,normal.z,0.0F},color,
                    {roughness,emission,kind,0.0F}});
}

void cylinderX(Mesh& mesh, float radius, float halfLength, Color color,
               float roughness, std::size_t segments = 32) {
    for (std::size_t i=0; i<segments; ++i) {
        const float a=2.0F*pi*static_cast<float>(i)/static_cast<float>(segments);
        const float b=2.0F*pi*static_cast<float>(i+1)/static_cast<float>(segments);
        const V3 p0{-halfLength,std::cos(a)*radius,std::sin(a)*radius};
        const V3 p1{halfLength,std::cos(a)*radius,std::sin(a)*radius};
        const V3 p2{halfLength,std::cos(b)*radius,std::sin(b)*radius};
        const V3 p3{-halfLength,std::cos(b)*radius,std::sin(b)*radius};
        const V3 na{0.0F,std::cos(a),std::sin(a)};
        const V3 nb{0.0F,std::cos(b),std::sin(b)};
        vertex(mesh,p0,na,color,roughness,0.0F,0.0F);
        vertex(mesh,p1,na,color,roughness,0.0F,0.0F);
        vertex(mesh,p2,nb,color,roughness,0.0F,0.0F);
        vertex(mesh,p0,na,color,roughness,0.0F,0.0F);
        vertex(mesh,p2,nb,color,roughness,0.0F,0.0F);
        vertex(mesh,p3,nb,color,roughness,0.0F,0.0F);
        triangle(mesh,{-halfLength,0.0F,0.0F},p3,p0,color,roughness);
        triangle(mesh,{halfLength,0.0F,0.0F},p1,p2,color,roughness);
    }
}

void discZ(Mesh& mesh, V3 center, float radius, Color color, float emission) {
    for (std::size_t i=0; i<28; ++i) {
        const float a=2.0F*pi*static_cast<float>(i)/28.0F;
        const float b=2.0F*pi*static_cast<float>(i+1)/28.0F;
        triangle(mesh,center,center+V3{std::cos(b)*radius,std::sin(b)*radius,0.0F},
                 center+V3{std::cos(a)*radius,std::sin(a)*radius,0.0F},color,0.2F,emission);
    }
}

void floorLine(Mesh& mesh,float x,float z,float width,float depth,Color color) {
    const float y=0.012F;
    quad(mesh,{x-width*0.5F,y,z-depth*0.5F},{x-width*0.5F,y,z+depth*0.5F},
         {x+width*0.5F,y,z+depth*0.5F},{x+width*0.5F,y,z-depth*0.5F},color,0.8F);
}

void hudRect(Mesh& mesh,float x,float y,float width,float height,Color color) {
    quad(mesh,{x,y,0.0F},{x+width,y,0.0F},{x+width,y+height,0.0F},
         {x,y+height,0.0F},color,1.0F,1.0F,2.0F);
}
void hudText(Mesh& mesh,std::string_view text,float x,float y,float size,Color color) {
    worldText(mesh,text,{x,y,0.0F},{size,0.0F,0.0F},{0.0F,size,0.0F},color,1.0F);
}
std::string integer(double value) {
    std::array<char,32> output{};
    const double bounded=std::clamp(value,0.0,999999999.0);
    const int count=std::snprintf(output.data(),output.size(),"%.0f",bounded);
    if (count<=0) { return "0"; }
    return {output.data()};
}
} // namespace

V3 operator+(V3 a,V3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
V3 operator-(V3 a,V3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
V3 operator*(V3 value,float scale) { return {value.x*scale,value.y*scale,value.z*scale}; }
float dot3(V3 a,V3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
V3 cross(V3 a,V3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
V3 normalize(V3 value) {
    const float magnitude=std::sqrt(dot3(value,value));
    return magnitude>1.0e-8F ? value*(1.0F/magnitude) : V3{0.0F,1.0F,0.0F};
}
Mat4 identity() { return {{{1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1}}}; }
Mat4 operator*(const Mat4& a,const Mat4& b) {
    Mat4 result;
    for (std::size_t c=0;c<4;++c) {
        for (std::size_t r=0;r<4;++r) {
            for (std::size_t k=0;k<4;++k) {
                result.values[c*4+r]+=a.values[k*4+r]*b.values[c*4+k];
            }
        }
    }
    return result;
}
Mat4 translation(V3 position) {
    Mat4 result=identity(); result.values[12]=position.x; result.values[13]=position.y;
    result.values[14]=position.z; return result;
}
Mat4 rotationX(float angle) {
    const float c=std::cos(angle); const float s=std::sin(angle);
    return {{{1,0,0,0,0,c,s,0,0,-s,c,0,0,0,0,1}}};
}
Mat4 rotationY(float angle) {
    const float c=std::cos(angle); const float s=std::sin(angle);
    return {{{c,0,-s,0,0,1,0,0,s,0,c,0,0,0,0,1}}};
}
Mat4 rotationZ(float angle) {
    const float c=std::cos(angle); const float s=std::sin(angle);
    return {{{c,s,0,0,-s,c,0,0,0,0,1,0,0,0,0,1}}};
}
Mat4 perspective(float fieldOfView,float aspect,float nearPlane,float farPlane) {
    const float f=1.0F/std::tan(fieldOfView*0.5F);
    const float depth=farPlane/(farPlane-nearPlane);
    return {{{f/aspect,0,0,0,0,f,0,0,0,0,depth,1,0,0,-nearPlane*depth,0}}};
}
Mat4 lookAt(V3 eye,V3 target,V3 up) {
    const V3 z=normalize(target-eye); const V3 x=normalize(cross(up,z)); const V3 y=cross(z,x);
    return {{{x.x,y.x,z.x,0,x.y,y.y,z.y,0,x.z,y.z,z.z,0,-dot3(x,eye),-dot3(y,eye),-dot3(z,eye),1}}};
}
Mat4 orthographic(float width,float height) {
    return {{{2.0F/width,0,0,0,0,-2.0F/height,0,0,0,0,1,0,-1,1,0,1}}};
}
V3 transformPoint(const Mat4& matrix,V3 value) {
    const auto& m=matrix.values;
    return {m[0]*value.x+m[4]*value.y+m[8]*value.z+m[12],
            m[1]*value.x+m[5]*value.y+m[9]*value.z+m[13],
            m[2]*value.x+m[6]*value.y+m[10]*value.z+m[14]};
}
V3 transformDirection(const Mat4& matrix,V3 value) {
    const auto& m=matrix.values;
    return {m[0]*value.x+m[4]*value.y+m[8]*value.z,
            m[1]*value.x+m[5]*value.y+m[9]*value.z,
            m[2]*value.x+m[6]*value.y+m[10]*value.z};
}
void triangle(Mesh& mesh,V3 a,V3 b,V3 c,Color color,float roughness,float emission,float kind) {
    const V3 normal=normalize(cross(b-a,c-a));
    vertex(mesh,a,normal,color,roughness,emission,kind);
    vertex(mesh,b,normal,color,roughness,emission,kind);
    vertex(mesh,c,normal,color,roughness,emission,kind);
}
void quad(Mesh& mesh,V3 a,V3 b,V3 c,V3 d,Color color,float roughness,float emission,float kind) {
    triangle(mesh,a,b,c,color,roughness,emission,kind);
    triangle(mesh,a,c,d,color,roughness,emission,kind);
}
void box(Mesh& mesh,V3 center,V3 extent,Color color,float roughness,float emission) {
    const V3 lo=center-extent*0.5F; const V3 hi=center+extent*0.5F;
    quad(mesh,{lo.x,lo.y,hi.z},{hi.x,lo.y,hi.z},{hi.x,hi.y,hi.z},{lo.x,hi.y,hi.z},color,roughness,emission);
    quad(mesh,{hi.x,lo.y,lo.z},{lo.x,lo.y,lo.z},{lo.x,hi.y,lo.z},{hi.x,hi.y,lo.z},color,roughness,emission);
    quad(mesh,{lo.x,lo.y,lo.z},{lo.x,lo.y,hi.z},{lo.x,hi.y,hi.z},{lo.x,hi.y,lo.z},color,roughness,emission);
    quad(mesh,{hi.x,lo.y,hi.z},{hi.x,lo.y,lo.z},{hi.x,hi.y,lo.z},{hi.x,hi.y,hi.z},color,roughness,emission);
    quad(mesh,{lo.x,hi.y,hi.z},{hi.x,hi.y,hi.z},{hi.x,hi.y,lo.z},{lo.x,hi.y,lo.z},color,roughness,emission);
    quad(mesh,{lo.x,lo.y,lo.z},{hi.x,lo.y,lo.z},{hi.x,lo.y,hi.z},{lo.x,lo.y,hi.z},color,roughness,emission);
}
void transformedAppend(Mesh& destination,const Mesh& source,const Mat4& transform) {
    destination.reserve(destination.size()+source.size());
    for (const auto& v:source) {
        Vertex copy=v;
        const V3 p=transformPoint(transform,{v.position.x,v.position.y,v.position.z});
        const V3 n=transformDirection(transform,{v.normal.x,v.normal.y,v.normal.z});
        copy.position={p.x,p.y,p.z,1.0F}; copy.normal={n.x,n.y,n.z,0.0F}; destination.push_back(copy);
    }
}
void worldText(Mesh& mesh,std::string_view text,V3 origin,V3 pixelRight,V3 pixelDown,Color color,float emission) {
    for (std::size_t character=0;character<text.size();++character) {
        const auto rows=glyph(text[character]);
        const V3 base=origin+pixelRight*(static_cast<float>(character)*6.0F);
        for (std::size_t row=0;row<7;++row) {
            for (std::size_t col=0;col<5;++col) {
                const unsigned bit=4U-static_cast<unsigned>(col);
                if ((static_cast<unsigned>(rows[row])&(1U<<bit))==0U) { continue; }
                const V3 p=base+pixelRight*static_cast<float>(col)+pixelDown*static_cast<float>(row);
                quad(mesh,p,p+pixelRight*0.92F,p+pixelRight*0.92F+pixelDown*0.92F,
                     p+pixelDown*0.92F,color,0.85F,emission);
            }
        }
    }
}

Mesh makeGarageMesh(const Garage& garage) {
    Mesh mesh;
    mesh.reserve(130000);
    const float w=static_cast<float>(garage.halfWidth);
    const float d=static_cast<float>(garage.halfDepth);
    quad(mesh,{-w,0.0F,-d},{-w,0.0F,d},{w,0.0F,d},{w,0.0F,-d},
         {0.11F,0.135F,0.15F,1.0F},0.42F,0.0F,1.0F);
    box(mesh,{0,-0.25F,0},{2*w,0.48F,2*d},{0.15F,0.17F,0.18F,1},0.9F);
    box(mesh,{0,5.90F,0},{2*w+1.0F,0.50F,2*d+1.0F},{0.16F,0.18F,0.20F,1},0.9F);
    for (const float side:std::array{-1.0F,1.0F}) {
        box(mesh,{side*(w+0.22F),0.53F,0},{0.44F,1.06F,2*d+0.88F},{0.26F,0.29F,0.29F,1},0.85F);
        box(mesh,{side*(w+0.20F),1.11F,0},{0.47F,0.10F,2*d+0.88F},{0.45F,0.48F,0.46F,1},0.7F);
        box(mesh,{0,0.53F,side*(d+0.22F)},{2*w,1.06F,0.44F},{0.26F,0.29F,0.29F,1},0.85F);
        box(mesh,{0,1.11F,side*(d+0.20F)},{2*w,0.10F,0.47F},{0.45F,0.48F,0.46F,1},0.7F);
        for (int z=-48;z<=48;z+=12) {
            box(mesh,{side*w,3.4F,static_cast<float>(z)},{0.24F,4.5F,0.24F},{0.22F,0.25F,0.28F,1},0.65F);
        }
    }
    for (int z=-48;z<=48;z+=16) {
        const float fz=static_cast<float>(z);
        box(mesh,{0,5.36F,fz},{2*w,0.48F,0.45F},{0.21F,0.23F,0.24F,1},0.9F);
        for (int x=-28;x<=28;x+=14) {
            const float fx=static_cast<float>(x);
            box(mesh,{fx,5.13F,fz+1.8F},{2.75F,0.10F,0.32F},{0.045F,0.06F,0.07F,1},0.65F);
            box(mesh,{fx,5.066F,fz+1.8F},{2.5F,0.018F,0.20F},{0.72F,0.88F,0.91F,1},0.25F,3.5F);
        }
        for (const float x:std::array{-38.0F,38.0F}) {
            box(mesh,{x,4.95F,fz},{0.13F,0.13F,16.0F},{0.48F,0.18F,0.08F,1},0.6F);
        }
    }
    std::size_t pillarNumber=1;
    for (const auto& pillar:garage.pillars) {
        const float x=static_cast<float>(pillar.center.x);
        const float z=static_cast<float>(pillar.center.z);
        const float px=static_cast<float>(pillar.halfExtent.x);
        const float pz=static_cast<float>(pillar.halfExtent.z);
        box(mesh,{x,2.8F,z},{px*2,5.6F,pz*2},{0.38F,0.40F,0.38F,1},0.93F);
        box(mesh,{x,0.72F,z},{px*2+0.008F,1.08F,pz*2+0.008F},{0.018F,0.23F,0.24F,1},0.8F);
        box(mesh,{x,1.38F,z},{px*2+0.012F,0.12F,pz*2+0.012F},teal,0.8F);
        for (const float side:std::array{-1.0F,1.0F}) {
            for (int stripe=0;stripe<5;++stripe) {
                const float sx=x-px+static_cast<float>(stripe)*px*0.40F;
                quad(mesh,{sx,0.23F,z+side*(pz+0.009F)},
                     {sx+px*0.18F,0.23F,z+side*(pz+0.009F)},
                     {sx+px*0.32F,0.60F,z+side*(pz+0.009F)},
                     {sx+px*0.14F,0.60F,z+side*(pz+0.009F)},amber,0.85F);
            }
            worldText(mesh,"02",{x+side*0.43F,2.28F,z+side*(pz+0.012F)},
                      {-side*0.078F,0,0},{0,-0.078F,0},ivory,0.08F);
            const std::string label="P"+std::to_string(pillarNumber);
            const float halfLabel=(static_cast<float>(label.size())*6.0F-1.0F)*0.014F;
            worldText(mesh,label,{x+side*halfLabel,1.72F,z+side*(pz+0.014F)},
                      {-side*0.028F,0,0},{0,-0.028F,0},ivory);
        }
        ++pillarNumber;
    }
    for (const float side:std::array{-1.0F,1.0F}) {
        for (int i=0;i<19;++i) {
            const float z=-51.0F+static_cast<float>(i)*5.5F;
            floorLine(mesh,side*(w-3.1F),z,5.8F,0.085F,{0.67F,0.70F,0.63F,1});
            if (i<18) {
                const std::string label=std::to_string(21+i);
                worldText(mesh,label,{side*(w-4.3F)-0.4F,0.016F,z+2.37F},
                          {0.11F,0,0},{0,0,-0.11F},{0.54F,0.59F,0.54F,1});
            }
        }
        floorLine(mesh,side*(w-6.05F),0,0.12F,2*d-4,{0.74F,0.53F,0.12F,1});
        box(mesh,{side*20,0.06F,-48},{8,0.12F,0.2F},{0.48F,0.47F,0.31F,1},0.9F);
    }
    for (int zi=-2;zi<=2;++zi) {
        const float z=static_cast<float>(zi)*18.0F;
        floorLine(mesh,0,z-0.8F,0.24F,2.2F,{0.67F,0.70F,0.64F,1});
        triangle(mesh,{-0.9F,0.014F,z+0.2F},{0,0.014F,z+1.3F},{0.9F,0.014F,z+0.2F},
                 {0.67F,0.70F,0.64F,1},0.8F);
    }
    worldText(mesh,"02",{-3.2F,0.014F,-28.2F},{0.55F,0,0},{0,0,-0.55F},
              {0.34F,0.50F,0.45F,1});
    for (const float side:std::array{-1.0F,1.0F}) {
        const float z=side*(d-0.15F);
        box(mesh,{0,3.9F,z},{12,1.35F,0.12F},dark,0.8F);
        worldText(mesh,"TOKYO / P2",{-side*4.9F,4.35F,z-side*0.075F},
                  {side*0.16F,0,0},{0,-0.16F,0},teal,1.5F);
        box(mesh,{0,3.17F,z-side*0.07F},{12,0.06F,0.025F},teal,0.2F,2.0F);
        worldText(mesh,"NIGHT SHIFT",{-side*3.3F,2.73F,z-side*0.075F},
                  {side*0.10F,0,0},{0,-0.10F,0},ivory,0.3F);
    }
    // Window-lit skyline outside the deck. These are geometry, not image billboards.
    for (int i=0;i<28;++i) {
        const float a=2.0F*pi*static_cast<float>(i)/28.0F;
        const float radius=91.0F+static_cast<float>((i*17)%19);
        const float x=std::sin(a)*radius;
        const float z=std::cos(a)*radius;
        const float height=12.0F+static_cast<float>((i*11)%23);
        box(mesh,{x,height*0.5F-9.0F,z},{8.0F,height,7.0F},{0.026F,0.045F,0.067F,1},0.95F);
        for (int row=0;row<6;++row) {
            for (int col=0;col<4;++col) {
                if ((i+row*3+col*7)%4==0) { continue; }
                const Color tint=((i+col)%3==0)?Color{0.63F,0.26F,0.09F,1}:Color{0.12F,0.35F,0.42F,1};
                box(mesh,{x-3.0F+static_cast<float>(col)*2.0F,-6.0F+static_cast<float>(row)*3.1F,z-3.51F},
                    {0.65F,1.1F,0.018F},tint,0.7F,0.6F);
                box(mesh,{x-3.0F+static_cast<float>(col)*2.0F,-6.0F+static_cast<float>(row)*3.1F,z+3.51F},
                    {0.65F,1.1F,0.018F},tint,0.7F,0.6F);
            }
        }
    }
    return mesh;
}

Mesh makeCarMesh() {
    Mesh mesh;
    mesh.reserve(20000);
    constexpr Color paint{0.66F,0.025F,0.018F,1};
    constexpr Color paintLight{0.84F,0.055F,0.025F,1};
    constexpr Color glass{0.025F,0.065F,0.085F,1};
    constexpr Color rubber{0.013F,0.017F,0.020F,1};
    struct Section {float z;float width;float top;};
    constexpr std::array<Section,9> sections{{{-2.14F,0.65F,0.52F},{-1.95F,0.83F,0.69F},
        {-1.35F,0.89F,0.75F},{-0.55F,0.86F,0.73F},{0.45F,0.83F,0.73F},
        {1.20F,0.89F,0.74F},{1.65F,0.83F,0.66F},{1.96F,0.73F,0.54F},{2.14F,0.61F,0.47F}}};
    const auto sample=[&](float z) {
        std::size_t i=0;
        while (i+2<sections.size() && z>sections[i+1].z) {++i;}
        const float t=(z-sections[i].z)/(sections[i+1].z-sections[i].z);
        return Section{z,std::lerp(sections[i].width,sections[i+1].width,t),
                        std::lerp(sections[i].top,sections[i+1].top,t)};
    };
    const auto archBottom=[](float z) {
        const float distance=std::min(std::abs(z-1.2125F),std::abs(z+1.2125F));
        return distance<0.37F ? 0.34F+std::sqrt(std::max(0.0F,0.37F*0.37F-distance*distance)) : 0.25F;
    };
    for (int slice=0;slice<112;++slice) {
        const float z0=std::lerp(-2.14F,2.14F,static_cast<float>(slice)/112.0F);
        const float z1=std::lerp(-2.14F,2.14F,static_cast<float>(slice+1)/112.0F);
        const Section a=sample(z0);const Section b=sample(z1);
        for (const float side:std::array{-1.0F,1.0F}) {
            quad(mesh,{side*a.width,archBottom(z0),z0},{side*b.width,archBottom(z1),z1},
                 {side*b.width,b.top-0.07F,z1},{side*a.width,a.top-0.07F,z0},paint,0.22F);
            quad(mesh,{side*a.width,a.top-0.07F,z0},{side*b.width,b.top-0.07F,z1},
                 {side*b.width*0.81F,b.top,z1},{side*a.width*0.81F,a.top,z0},paintLight,0.19F);
        }
        quad(mesh,{-a.width*0.81F,a.top,z0},{a.width*0.81F,a.top,z0},
             {b.width*0.81F,b.top,z1},{-b.width*0.81F,b.top,z1},paint,0.18F);
    }
    box(mesh,{0,0.37F,2.10F},{1.25F,0.24F,0.10F},paint,0.25F);
    box(mesh,{0,0.35F,-2.11F},{1.36F,0.25F,0.10F},paint,0.25F);
    box(mesh,{0,0.255F,1.94F},{1.5F,0.065F,0.32F},rubber,0.55F);
    box(mesh,{0,0.38F,2.159F},{0.79F,0.13F,0.012F},rubber,0.9F);
    for (const float side:std::array{-1.0F,1.0F}) {
        box(mesh,{side*0.66F,0.43F,2.07F},{0.23F,0.075F,0.025F},amber,0.2F,0.65F);
        box(mesh,{side*0.58F,0.76F,1.42F},{0.34F,0.22F,0.36F},paint,0.23F);
        box(mesh,{side*0.58F,0.785F,1.607F},{0.27F,0.14F,0.014F},{0.75F,0.85F,0.75F,1},0.16F,3.0F);
        box(mesh,{side*0.88F,0.30F,0},{0.065F,0.09F,1.56F},paint,0.35F);
        // Sculpted side window and body-colored A/B pillars.
        quad(mesh,{side*0.78F,0.755F,-1.36F},{side*0.75F,0.765F,0.66F},
             {side*0.59F,1.125F,0.09F},{side*0.60F,1.125F,-0.74F},glass,0.10F);
        quad(mesh,{side*0.78F,0.755F,-1.36F},{side*0.60F,1.125F,-0.74F},
             {side*0.61F,1.17F,-0.76F},{side*0.81F,0.76F,-1.46F},paint,0.2F);
        quad(mesh,{side*0.75F,0.765F,0.66F},{side*0.78F,0.75F,0.72F},
             {side*0.61F,1.17F,0.13F},{side*0.59F,1.125F,0.09F},paint,0.2F);
        quad(mesh,{side*0.777F,0.76F,-0.64F},{side*0.774F,0.76F,-0.58F},
             {side*0.607F,1.135F,-0.51F},{side*0.609F,1.135F,-0.57F},rubber,0.55F);
        box(mesh,{side*0.956F,0.83F,0.39F},{0.23F,0.12F,0.20F},paint,0.22F);
        box(mesh,{side*1.001F,0.832F,0.284F},{0.12F,0.085F,0.009F},{0.48F,0.56F,0.58F,1},0.10F);
        box(mesh,{side*0.868F,0.66F,-0.39F},{0.018F,0.025F,0.13F},rubber,0.5F);
        // Round FD rear lights with a dark full-width surround.
        box(mesh,{side*0.48F,0.565F,-2.112F},{0.64F,0.22F,0.035F},rubber,0.23F);
        for (const float offset:std::array{-0.14F,0.14F}) {
            discZ(mesh,{side*0.48F+offset,0.565F,-2.134F},0.090F,{0.12F,0.015F,0.015F,1},0.2F);
            discZ(mesh,{side*0.48F+offset,0.565F,-2.137F},0.070F,{0.85F,0.012F,0.007F,1},1.7F);
            discZ(mesh,{side*0.48F+offset,0.565F,-2.139F},0.034F,{1.0F,0.075F,0.018F,1},2.1F);
        }
        box(mesh,{side*0.59F,0.87F,-1.73F},{0.08F,0.30F,0.16F},rubber,0.4F);
    }
    quad(mesh,{-0.61F,1.17F,-0.76F},{-0.61F,1.17F,0.13F},
         {0.61F,1.17F,0.13F},{0.61F,1.17F,-0.76F},paintLight,0.18F);
    quad(mesh,{-0.75F,0.765F,0.67F},{0.75F,0.765F,0.67F},
         {0.59F,1.125F,0.10F},{-0.59F,1.125F,0.10F},glass,0.10F);
    quad(mesh,{0.78F,0.77F,-1.35F},{-0.78F,0.77F,-1.35F},
         {-0.59F,1.125F,-0.74F},{0.59F,1.125F,-0.74F},glass,0.11F);
    box(mesh,{0,1.04F,-1.78F},{2.03F,0.075F,0.34F},rubber,0.3F);
    for (const float side:std::array{-1.0F,1.0F}) {
        box(mesh,{side*1.01F,1.045F,-1.78F},{0.035F,0.14F,0.39F},paint,0.3F);
    }
    box(mesh,{0,0.383F,-2.17F},{0.43F,0.16F,0.015F},{0.79F,0.78F,0.65F,1},0.8F);
    worldText(mesh,"13B",{-0.17F,0.435F,-2.181F},{0.022F,0,0},{0,-0.022F,0},dark);
    worldText(mesh,"RX-7",{0.33F,0.715F,-1.963F},{0.014F,0,0},{0,-0.014F,0},ivory,0.1F);
    box(mesh,{0.56F,0.25F,-2.14F},{0.18F,0.15F,0.20F},{0.22F,0.24F,0.25F,1},0.25F);
    discZ(mesh,{0.56F,0.25F,-2.248F},0.055F,dark,0);
    return mesh;
}

Mesh makeWheelMesh() {
    Mesh mesh;
    cylinderX(mesh,0.31F,0.119F,{0.012F,0.015F,0.018F,1},0.94F,40);
    Mesh rim;
    cylinderX(rim,0.224F,0.122F,{0.12F,0.15F,0.18F,1},0.25F,40);
    mesh.insert(mesh.end(),rim.begin(),rim.end());
    for (const float side:std::array{-1.0F,1.0F}) {
        for (int i=0;i<5;++i) {
            const float a=static_cast<float>(i)*2.0F*pi/5.0F;
            const V3 center{side*0.125F,0,0};
            const V3 radial{0,std::cos(a),std::sin(a)};
            const V3 tangent{0,-std::sin(a),std::cos(a)};
            quad(mesh,center+radial*0.065F+tangent*0.025F,center+radial*0.208F+tangent*0.035F,
                 center+radial*0.208F-tangent*0.035F,center+radial*0.065F-tangent*0.025F,
                 {0.62F,0.65F,0.66F,1},0.18F);
        }
    }
    Mesh hub; cylinderX(hub,0.058F,0.128F,{0.56F,0.60F,0.63F,1},0.2F,16);
    mesh.insert(mesh.end(),hub.begin(),hub.end());
    return mesh;
}

Mesh makeCarShadow() {
    Mesh mesh;
    for (int i=0;i<40;++i) {
        const float a=static_cast<float>(i)*2.0F*pi/40.0F;
        const float b=static_cast<float>(i+1)*2.0F*pi/40.0F;
        vertex(mesh,{0,0.018F,0},{0,1,0},{0.005F,0.012F,0.018F,0.60F},1,0,2);
        vertex(mesh,{std::cos(a)*1.28F,0.018F,std::sin(a)*2.55F},{0,1,0},{0.005F,0.012F,0.018F,0},1,0,2);
        vertex(mesh,{std::cos(b)*1.28F,0.018F,std::sin(b)*2.55F},{0,1,0},{0.005F,0.012F,0.018F,0},1,0,2);
    }
    return mesh;
}

Mesh makeHud(const RenderFrame& frame,float width,float height,int cameraMode) {
    Mesh mesh;
    mesh.reserve(28000);
    const bool compact=width<720.0F;
    const float margin=compact?16.0F:28.0F;
    const Color soft{0.53F,0.65F,0.68F,1};
    const Color white{0.91F,0.95F,0.91F,1};
    const Color panel{0.006F,0.014F,0.020F,0.88F};
    hudRect(mesh,margin,margin,3,36,teal);
    hudText(mesh,compact?"TOKYO / 02":"TOKYO / NIGHT SHIFT",margin+14,margin,compact?2.1F:2.5F,white);
    hudText(mesh,"MAZDA RX-7   FD3S",margin+14,margin+24,1.15F,soft);
    const std::string sound=(!frame.audioAvailable)?"AUDIO OFF":frame.muted?"M / MUTED":"M / SOUND";
    const float soundWidth=static_cast<float>(sound.size())*6.0F*1.15F;
    const float soundX=compact?margin:width-margin-soundWidth;
    const float soundY=compact?margin+54:margin+3;
    hudText(mesh,sound,soundX,soundY,1.15F,frame.muted?amber:teal);
    if (!compact) {
        const std::string camera="C / CAM 0"+std::to_string(cameraMode+1);
        hudText(mesh,camera,width-margin-static_cast<float>(camera.size())*6.0F*1.15F,margin+24,1.15F,soft);
    }
    const float footer=height-margin;
    const float hudTop=footer-(compact?133.0F:120.0F);
    hudRect(mesh,margin-8,hudTop-12,width-2*margin+16,compact?151.0F:137.0F,panel);
    hudRect(mesh,margin-8,hudTop-12,width-2*margin+16,1,{0.10F,0.33F,0.35F,0.9F});
    const double speed=length(frame.vehicle.velocity)*3.6;
    const float speedSize=compact?5.2F:7.0F;
    const std::string speedText=integer(speed);
    hudText(mesh,speedText,margin,hudTop+6,speedSize,white);
    const float unitX=margin+static_cast<float>(speedText.size())*6.0F*speedSize+9;
    hudText(mesh,"KM/H",unitX,hudTop+8,1.2F,soft);
    const std::string gear="GEAR "+(frame.vehicle.gear<0?std::string("R"):std::to_string(frame.vehicle.gear));
    hudText(mesh,gear,unitX,hudTop+29,1.3F,teal);
    const float rpmY=hudTop+(compact?54.0F:65.0F);
    const float rpmWidth=compact?145.0F:200.0F;
    const float rpmRatio=static_cast<float>(std::clamp(frame.vehicle.rpm/9000.0,0.0,1.0));
    for (int i=0;i<24;++i) {
        const float t=static_cast<float>(i)/24.0F;
        const Color on=i>=20?Color{0.97F,0.20F,0.10F,1}:teal;
        hudRect(mesh,margin+t*rpmWidth,rpmY,rpmWidth/24.0F-2,5,t<rpmRatio?on:Color{0.08F,0.14F,0.16F,1});
    }
    hudText(mesh,"13B-REW",margin,rpmY+12,1.0F,soft);
    const float scoreX=compact?width-margin-116:width-margin-204;
    hudText(mesh,"DRIFT SCORE",scoreX,hudTop+7,compact?1.05F:1.35F,soft);
    const std::string score=integer(frame.score);
    const float scoreSize=std::min(compact?2.5F:4.0F,(width-margin-scoreX)/(6.0F*static_cast<float>(score.size())));
    hudText(mesh,score,scoreX,hudTop+26,scoreSize,white);
    hudText(mesh,"BEST "+integer(frame.bestCombo),scoreX,hudTop+(compact?54.0F:65.0F),1.0F,soft);
    const float driftY=compact?hudTop+90:hudTop+101;
    const float driftWidth=compact?width-2*margin:std::min(520.0F,width-2*margin);
    const float driftAngle=static_cast<float>(frame.vehicle.driftAngle*180.0/std::numbers::pi);
    const float driftPosition=std::clamp(driftAngle/65.0F,-1.0F,1.0F);
    hudRect(mesh,margin,driftY,driftWidth,4,{0.075F,0.15F,0.16F,1});
    hudRect(mesh,margin+driftWidth*0.5F-1,driftY-3,2,10,soft);
    hudRect(mesh,margin+driftWidth*(0.5F+0.48F*driftPosition)-3,driftY-3,6,10,
            std::abs(driftAngle)>9.0F?amber:teal);
    hudText(mesh,"SLIP "+integer(std::abs(static_cast<double>(driftAngle)))+" DEG",margin,driftY+13,1.0F,soft);
    const std::string help="H / CONTROLS";
    hudText(mesh,help,width-margin-static_cast<float>(help.size())*6.0F,driftY+13,1.0F,soft);
    const bool shortHelp=height<550.0F;
    if (frame.combo>1.0 && !frame.paused && !(shortHelp && frame.showHelp)) {
        const std::string combo="+"+integer(frame.combo)+"  LINKED";
        const float scale=compact?1.5F:2.0F;
        const float tw=static_cast<float>(combo.size())*6*scale;
        hudRect(mesh,width*0.5F-tw*0.5F-15,hudTop-51,tw+30,30,panel);
        hudText(mesh,combo,width*0.5F-tw*0.5F,hudTop-43,scale,amber);
    }
    if (frame.showHelp && !frame.paused) {
        constexpr std::array<std::string_view,7> controls{{
            "W/S  THROTTLE / BRAKE", "A/D  STEER", "SPACE  HANDBRAKE",
            "SHIFT+W  REVERSE", "R  RESET    C  CAMERA", "M  MUTE     P  PAUSE", "H  HIDE     ESC  QUIT"}};
        const float pw=std::min(318.0F,width-2*margin);
        const float px=compact?margin:width-margin-pw;
        const float py=shortHelp?92.0F:compact?105.0F:90.0F;
        const float panelHeight=shortHelp?146.0F:170.0F;
        const float scale=std::min(shortHelp?1.1F:1.25F,(pw-28.0F)/(6.0F*23.0F));
        hudRect(mesh,px,py,pw,panelHeight,panel);
        hudRect(mesh,px,py,3,panelHeight,teal);
        hudText(mesh,"GARAGE SESSION",px+16,py+13,shortHelp?1.2F:1.4F,teal);
        for (std::size_t i=0;i<controls.size();++i) {
            hudText(mesh,controls[i],px+16,py+(shortHelp?34.0F:41.0F)+static_cast<float>(i)*(shortHelp?13.0F:16.0F),scale,white);
        }
        hudText(mesh,"BRAKE. TURN. FEED THROTTLE.",px+16,py+panelHeight-16.0F,0.95F,soft);
    }
    if (frame.paused) {
        const float pw=std::min(250.0F,width-32.0F);
        hudRect(mesh,(width-pw)*0.5F,height*0.46F-25,pw,70,panel);
        hudText(mesh,"PAUSED",width*0.5F-66,height*0.46F-10,3.1F,white);
        hudText(mesh,"P / RESUME",width*0.5F-45,height*0.46F+23,1.5F,teal);
    }
    return mesh;
}
} // namespace drift::gfx
