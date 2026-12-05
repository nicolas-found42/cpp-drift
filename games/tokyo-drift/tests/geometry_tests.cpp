#include "geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool value,const std::string& message) {
    if (!value) {throw std::runtime_error(message);}
}
void finiteMesh(const drift::gfx::Mesh& mesh,const std::string& label) {
    require(!mesh.empty(),label+" is empty");
    require(mesh.size()%3==0,label+" has an incomplete triangle");
    for (const auto& vertex:mesh) {
        const std::array values{vertex.position.x,vertex.position.y,vertex.position.z,vertex.position.w,
            vertex.normal.x,vertex.normal.y,vertex.normal.z,vertex.normal.w,
            vertex.color.x,vertex.color.y,vertex.color.z,vertex.color.w,
            vertex.material.x,vertex.material.y,vertex.material.z,vertex.material.w};
        require(std::all_of(values.begin(),values.end(),[](float value){return std::isfinite(value);}),
                label+" contains a non-finite vertex component");
        const float normal2=vertex.normal.x*vertex.normal.x+vertex.normal.y*vertex.normal.y+vertex.normal.z*vertex.normal.z;
        require(std::abs(normal2-1.0F)<0.0001F,label+" contains an invalid normal");
        require(vertex.color.w>=0.0F && vertex.color.w<=1.0F,label+" contains invalid opacity");
    }
}
void checkHud(float width,float height,bool help,bool paused) {
    drift::RenderFrame frame;
    frame.vehicle=drift::resetVehicle();
    frame.vehicle.velocity={83.0,0.0};
    frame.vehicle.rpm=8800;
    frame.vehicle.driftAngle=0.92;
    frame.vehicle.gear=-1;
    frame.score=999999999;
    frame.combo=999999999;
    frame.bestCombo=999999999;
    frame.showHelp=help;
    frame.paused=paused;
    frame.muted=true;
    frame.audioAvailable=false;
    const auto mesh=drift::gfx::makeHud(frame,width,height,2);
    finiteMesh(mesh,"HUD");
    for (const auto& v:mesh) {
        require(v.position.x>=0 && v.position.x<=width,"HUD extends beyond horizontal viewport");
        require(v.position.y>=0 && v.position.y<=height,"HUD extends beyond vertical viewport");
    }
    // At short window heights, the actual helper panel rectangle must leave a
    // visible gap before the footer. This checks generated geometry, not only bounds.
    if (height<550 && help && !paused) {
        constexpr float expectedHelpTop=92.0F;
        constexpr float expectedHelpBottom=238.0F;
        const float footerTop=height-(width<720?16.0F:28.0F)-(width<720?133.0F:120.0F)-12.0F;
        bool foundPanel=false;
        for (std::size_t i=0;i+5<mesh.size();i+=6) {
            const auto& a=mesh[i];const auto& c=mesh[i+2];
            if (std::abs(a.color.w-0.88F)<0.001F &&
                std::abs(a.position.y-expectedHelpTop)<0.001F &&
                std::abs(c.position.y-expectedHelpBottom)<0.001F) {
                foundPanel=true;
                require(c.position.y+16.0F<=footerTop,"Short-window help overlaps the footer");
            }
        }
        require(foundPanel,"Short-window helper panel is missing");
    }
}
void matrices() {
    using namespace drift::gfx;
    const V3 translated=transformPoint(translation({3,2,-5}),{1,2,3});
    require(std::abs(translated.x-4)<0.0001F && std::abs(translated.y-4)<0.0001F &&
            std::abs(translated.z+2)<0.0001F,"column-major translation is incorrect");
    const Mat4 ortho=orthographic(360,420);
    const V3 top=transformPoint(ortho,{0,0,0});
    const V3 bottom=transformPoint(ortho,{360,420,0});
    require(std::abs(top.x+1)<0.0001F && std::abs(top.y-1)<0.0001F &&
            std::abs(bottom.x-1)<0.0001F && std::abs(bottom.y+1)<0.0001F,"HUD projection does not map viewport edges");
    const Mat4 projection=perspective(1.1F,1.6F,0.08F,220.0F);
    const auto& m=projection.values;
    const auto depth=[&](float z){return (m[10]*z+m[14])/z;};
    require(std::abs(depth(0.08F))<0.00001F && std::abs(depth(220.0F)-1)<0.00001F,
            "perspective depth must use Metal's zero-to-one range");
    const Mat4 view=lookAt({0,3,-7},{0,0,2},{0,1,0});
    const V3 center=transformPoint(view,{0,0,0});
    const V3 physicalRight=transformPoint(view,{1,0,0});
    require(physicalRight.x>center.x && center.z>0,
            "physics +X / positive steering must project to screen right");
    drift::VehicleState driven=drift::resetVehicle();
    const drift::VehicleConfig config;
    drift::Garage garage;
    drift::DriverInput input;
    input.throttle=0.6;input.steer=0.3; // D / right-stick-right uses positive input.
    for (int tick=0;tick<180;++tick) {
        drift::stepVehicle(driven,input,garage,config,drift::Simulation::fixedStep);
    }
    const Mat4 initialChase=lookAt({0,3.1F,-45.5F},{0,0.6F,-35.5F},{0,1,0});
    const V3 renderedCar=transformPoint(initialChase,
        {static_cast<float>(driven.position.x),0,static_cast<float>(driven.position.z)});
    require(renderedCar.x>0.05F && renderedCar.z>0,
            "an actual positive steering run must turn right in the chase view");
}
} // namespace
int main() {
    try {
        finiteMesh(drift::gfx::makeGarageMesh(drift::makeGarage()),"garage");
        finiteMesh(drift::gfx::makeCarMesh(),"RX-7");
        finiteMesh(drift::gfx::makeWheelMesh(),"wheel");
        finiteMesh(drift::gfx::makeCarShadow(),"shadow");
        constexpr std::array<std::array<float,2>,5> sizes{{{360,420},{420,760},{720,420},{960,600},{1440,900}}};
        for (const auto& size:sizes) {
            for (const bool help:std::array{false,true}) {
                for (const bool paused:std::array{false,true}) {checkHud(size[0],size[1],help,paused);}
            }
        }
        matrices();
        std::cout<<"PASS: procedural meshes, finite normals, 20 HUD layouts, short-window spacing, Metal matrix depth\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr<<"FAIL: "<<error.what()<<'\n';return 1;
    }
}
