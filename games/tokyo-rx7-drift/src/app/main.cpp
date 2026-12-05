#include "audio.hpp"
#include "hud.hpp"
#include "physics/garage_map.hpp"
#include "physics/vehicle.hpp"
#include "renderer.hpp"

#include <SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace {

rx7::phys::ControlInput readKeyboardInput(const Uint8* keys) noexcept {
  rx7::phys::ControlInput in{};
  const bool up = (keys[SDL_SCANCODE_W] != 0) || (keys[SDL_SCANCODE_UP] != 0);
  const bool down = (keys[SDL_SCANCODE_S] != 0) || (keys[SDL_SCANCODE_DOWN] != 0);
  const bool left = (keys[SDL_SCANCODE_A] != 0) || (keys[SDL_SCANCODE_LEFT] != 0);
  const bool right = (keys[SDL_SCANCODE_D] != 0) || (keys[SDL_SCANCODE_RIGHT] != 0);

  in.throttle = up ? 1.0 : 0.0;
  in.brake = down ? 1.0 : 0.0;
  in.reverse = down && !up;
  if (in.reverse) {
    in.throttle = 1.0;
  }
  in.steer = (left ? 1.0 : 0.0) - (right ? 1.0 : 0.0);
  in.handbrake = (keys[SDL_SCANCODE_SPACE] != 0);
  return in;
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;

  if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO) != 0) {
    std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
    return 1;
  }

  SDL_Window* window = SDL_CreateWindow(
      "Tokyo B3F Drift — Mazda RX-7 FD3S (Pure C++26 + metal-cpp)",
      SDL_WINDOWPOS_CENTERED,
      SDL_WINDOWPOS_CENTERED,
      1280,
      720,
      SDL_WINDOW_METAL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);

  if (window == nullptr) {
    std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
    SDL_Quit();
    return 1;
  }
  SDL_SetWindowMinimumSize(window, 420, 320);

  const rx7::phys::GarageMap map = rx7::phys::createTokyoGarageMap();
  const rx7::phys::VehicleParams params{};

  rx7::app::MetalRenderer renderer{};
  if (!renderer.init(window, map)) {
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 1;
  }

  rx7::app::RotaryAudioEngine audio{};
  (void)audio.init();  // Non-fatal if headless/no audio device

  rx7::phys::VehicleState prevState{};
  rx7::phys::VehicleState currState{};
  rx7::phys::resetVehicle(currState, params, map);
  prevState = currState;

  // Smooth chase camera state
  rx7::phys::Vec3 camEye{0.0f, 3.2f, 36.0f};
  rx7::phys::Vec3 camTarget{0.0f, 0.9f, 25.0f};
  float shakeAmp = 0.0f;

  // Previous rear wheel positions for continuous skid ribbon generation
  std::array<rx7::phys::Vec2, 2> prevRearPos{};
  bool havePrevRear = false;

  // Fixed-timestep physics accumulator (240 Hz) with clamped frame delta (<= 50 ms)
  constexpr double kFixedDt = 1.0 / 240.0;
  constexpr double kMaxFrameDt = 0.05;
  double accumulator = 0.0;
  double elapsedTotal = 0.0;
  float smoothFps = 60.0f;

  Uint64 lastCounter = SDL_GetPerformanceCounter();
  const double perfFreq = static_cast<double>(SDL_GetPerformanceFrequency());

  bool running = true;
  while (running) {
    SDL_Event ev{};
    while (SDL_PollEvent(&ev) != 0) {
      if (ev.type == SDL_QUIT) {
        running = false;
      } else if (ev.type == SDL_KEYDOWN && ev.key.repeat == 0) {
        if (ev.key.keysym.scancode == SDL_SCANCODE_ESCAPE) {
          running = false;
        } else if (ev.key.keysym.scancode == SDL_SCANCODE_M) {
          audio.toggleMute();
        } else if (ev.key.keysym.scancode == SDL_SCANCODE_R) {
          rx7::phys::resetVehicle(currState, params, map);
          prevState = currState;
          renderer.clearSkidMarks();
          havePrevRear = false;
          shakeAmp = 0.0f;
          accumulator = 0.0;
        }
      }
    }

    const Uint64 nowCounter = SDL_GetPerformanceCounter();
    const double rawDt = static_cast<double>(nowCounter - lastCounter) / perfFreq;
    lastCounter = nowCounter;

    const double frameDt = std::clamp(rawDt, 0.0, kMaxFrameDt);
    elapsedTotal += frameDt;
    if (rawDt > 1e-4) {
      const float instFps = static_cast<float>(1.0 / rawDt);
      smoothFps += (instFps - smoothFps) * 0.08f;
    }

    const Uint8* keys = SDL_GetKeyboardState(nullptr);
    const rx7::phys::ControlInput input = readKeyboardInput(keys);

    accumulator += frameDt;
    double maxImpactThisFrame = 0.0;

    while (accumulator >= kFixedDt) {
      prevState = currState;
      rx7::phys::stepVehicle(currState, input, params, map, kFixedDt);
      maxImpactThisFrame = std::max(maxImpactThisFrame, currState.lastImpactSpeed);

      // Lay down dual rear skid marks when rear slip exceeds drift threshold
      const rx7::phys::Vec2 fwd = rx7::phys::forwardFromYaw(currState.yaw);
      const rx7::phys::Vec2 right = rx7::phys::rightFromYaw(currState.yaw);
      const rx7::phys::Vec2 rlPos = currState.pos - fwd * params.cgToRear - right * 0.76;
      const rx7::phys::Vec2 rrPos = currState.pos - fwd * params.cgToRear + right * 0.76;

      if (havePrevRear) {
        if (currState.lastTires[2].slipIntensity > 0.22) {
          renderer.appendSkidSegment(
              prevRearPos[0], rlPos, static_cast<float>(currState.lastTires[2].slipIntensity));
        }
        if (currState.lastTires[3].slipIntensity > 0.22) {
          renderer.appendSkidSegment(
              prevRearPos[1], rrPos, static_cast<float>(currState.lastTires[3].slipIntensity));
        }
      }
      prevRearPos[0] = rlPos;
      prevRearPos[1] = rrPos;
      havePrevRear = true;

      accumulator -= kFixedDt;
    }

    if (maxImpactThisFrame > 1.8) {
      shakeAmp = std::min(0.45f, shakeAmp + static_cast<float>(maxImpactThisFrame) * 0.025f);
    }
    shakeAmp = std::max(0.0f, shakeAmp - static_cast<float>(frameDt) * 1.4f);

    // Interpolated render state eliminates 60 Hz / 120 Hz ProMotion stutter
    const double alpha = accumulator / kFixedDt;
    const rx7::phys::VehicleState renderCar =
        rx7::phys::interpolateVehicleState(prevState, currState, alpha);

    // Chase camera tracks velocity direction during slides so apexes stay visible
    const rx7::phys::Vec2 carFwd = rx7::phys::forwardFromYaw(renderCar.yaw);
    const double speed = rx7::phys::length(renderCar.vel);
    rx7::phys::Vec2 lookDir = carFwd;
    if (speed > 3.5) {
      const rx7::phys::Vec2 velDir = renderCar.vel / speed;
      lookDir = rx7::phys::normalizeOrZero(carFwd * 0.65 + velDir * 0.35);
    }

    const rx7::phys::Vec3 desiredEye{
        static_cast<float>(renderCar.pos.x - lookDir.x * 6.8),
        2.55f,
        static_cast<float>(renderCar.pos.z - lookDir.z * 6.8),
    };
    const rx7::phys::Vec3 desiredTarget{
        static_cast<float>(renderCar.pos.x + lookDir.x * 3.0),
        0.95f,
        static_cast<float>(renderCar.pos.z + lookDir.z * 3.0),
    };

    const float camBlend = 1.0f - std::exp(-static_cast<float>(frameDt) * 9.5f);
    camEye = camEye + (desiredEye - camEye) * camBlend;
    camTarget = camTarget + (desiredTarget - camTarget) * camBlend;

    // Clamp camera inside garage interior walls & below ceiling
    camEye.x = std::clamp(camEye.x, -static_cast<float>(map.halfWidth) + 0.6f,
                          static_cast<float>(map.halfWidth) - 0.6f);
    camEye.z = std::clamp(camEye.z, -static_cast<float>(map.halfLength) + 0.6f,
                          static_cast<float>(map.halfLength) - 0.6f);
    camEye.y = std::clamp(camEye.y, 1.2f, static_cast<float>(map.ceilingHeight) - 0.45f);

    const float shakeX = std::sin(static_cast<float>(elapsedTotal) * 55.0f) * shakeAmp;
    const float shakeY = std::cos(static_cast<float>(elapsedTotal) * 67.0f) * shakeAmp * 0.6f;
    const rx7::phys::Vec3 shakenEye{camEye.x + shakeX, camEye.y + shakeY, camEye.z};

    audio.updateTelemetry(static_cast<float>(currState.engineRpm),
                          static_cast<float>(input.throttle),
                          static_cast<float>(currState.tireScreechLevel),
                          static_cast<float>(maxImpactThisFrame));

    rx7::app::HudTelemetry hud{};
    hud.vehicle = renderCar;
    hud.muted = audio.isMuted();
    hud.fps = smoothFps;

    renderer.renderFrame(window, renderCar, shakenEye, camTarget, hud,
                         static_cast<float>(elapsedTotal));
  }

  audio.shutdown();
  renderer.shutdown();
  SDL_DestroyWindow(window);
  SDL_Quit();
  return 0;
}
