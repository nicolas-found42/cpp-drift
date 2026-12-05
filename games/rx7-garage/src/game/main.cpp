#include "renderer.hpp"
#include "audio.hpp"
#include "sim/garage.hpp"
#include "sim/vehicle.hpp"
#include <SDL.h>
#include <cmath>
#include <cstdio>
#include <exception>

int main(int, char**) {
  if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO) != 0) {
    std::printf("SDL_Init: %s\n", SDL_GetError());
    return 1;
  }
  SDL_Window* window = SDL_CreateWindow(
      "RX-7 // TOKYO B2F", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
      1280, 720, SDL_WINDOW_METAL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
  if (!window) {
    std::printf("SDL_CreateWindow: %s\n", SDL_GetError());
    SDL_Quit();
    return 1;
  }
  SDL_SetWindowMinimumSize(window, 360, 240);
  SDL_MetalView view = SDL_Metal_CreateView(window);

  int exitCode = 0;
  {
    auto* initPool = NS::AutoreleasePool::alloc()->init();
    try {
      gfx::Renderer renderer(window, view);
      snd::Audio audio;
      audio.start();

      sim::Garage garage;
      sim::Vehicle car;
      car.reset(garage.spawn, garage.spawnYaw);

      bool quit = false;
      float accumulator = 0.0f;
      Uint64 freq = SDL_GetPerformanceFrequency();
      Uint64 last = SDL_GetPerformanceCounter();
      sim::Vec2 lastRear[2] = {{0, 0}, {0, 0}};
      bool rearValid = false;

      while (!quit) {
        // One autorelease pool per frame: drains all metal-cpp temporaries.
        auto* pool = NS::AutoreleasePool::alloc()->init();

        Uint64 now = SDL_GetPerformanceCounter();
        float frameDt = static_cast<float>(static_cast<double>(now - last) /
                                           static_cast<double>(freq));
        last = now;
        frameDt = sim::clampf(frameDt, 0.0f, 0.1f); // spiral-of-death clamp

        bool resetKey = false;
        SDL_Event e;
        while (SDL_PollEvent(&e) != 0) {
          if (e.type == SDL_QUIT) quit = true;
          if (e.type == SDL_KEYDOWN && e.key.repeat == 0) {
            switch (e.key.keysym.scancode) {
              case SDL_SCANCODE_ESCAPE: quit = true; break;
              case SDL_SCANCODE_R: resetKey = true; break;
              case SDL_SCANCODE_C: renderer.cycleCamera(); break;
              case SDL_SCANCODE_M: audio.toggleMute(); break;
              default: break;
            }
          }
        }
        if (resetKey) {
          car.reset(garage.spawn, garage.spawnYaw);
          rearValid = false;
        }

        const Uint8* keys = SDL_GetKeyboardState(nullptr);
        sim::Input input;
        float left = (keys[SDL_SCANCODE_A] || keys[SDL_SCANCODE_LEFT]) ? 1.0f : 0.0f;
        float right = (keys[SDL_SCANCODE_D] || keys[SDL_SCANCODE_RIGHT]) ? 1.0f : 0.0f;
        input.steer = left - right;
        input.throttle = (keys[SDL_SCANCODE_W] || keys[SDL_SCANCODE_UP]) ? 1.0f : 0.0f;
        input.brake = (keys[SDL_SCANCODE_S] || keys[SDL_SCANCODE_DOWN]) ? 1.0f : 0.0f;
        input.handbrake = keys[SDL_SCANCODE_SPACE] != 0;

        // Fixed-timestep accumulator: 240 Hz regardless of 60/120 Hz display.
        accumulator += frameDt;
        float impactJ = 0.0f;
        while (accumulator >= sim::Vehicle::kDt) {
          car.step(input);
          impactJ = std::max(impactJ, garage.collide(car));
          accumulator -= sim::Vehicle::kDt;
        }
        float alpha = accumulator / sim::Vehicle::kDt;
        sim::Pose rp = car.interpolated(alpha);

        if (impactJ > 600.0f) audio.impact();
        float slipMetric = car.rearSlipMetric();
        audio.update(car.rpm(), input.throttle, slipMetric, car.speed());

        // Skid marks from rear contact patches while sliding.
        float fx = std::cos(rp.yaw), fy = std::sin(rp.yaw);
        sim::Vec2 rear[2] = {
            {rp.x - fx * 1.24f - fy * 0.71f, rp.y - fy * 1.24f + fx * 0.71f},
            {rp.x - fx * 1.24f + fy * 0.71f, rp.y - fy * 1.24f - fx * 0.71f}};
        if (slipMetric > 0.25f && car.speed() > 4.0f) {
          for (int i = 0; i < 2; ++i) {
            sim::Vec2 d = rear[i] - lastRear[i];
            float dist = sim::len(d);
            if (rearValid && dist > 0.06f && dist < 1.5f)
              renderer.addSkid(lastRear[i], rear[i], sim::clampf(slipMetric, 0, 0.6f));
            lastRear[i] = rear[i];
          }
          rearValid = true;
        } else {
          lastRear[0] = rear[0];
          lastRear[1] = rear[1];
          rearValid = false;
        }

        gfx::HudInfo hud;
        hud.speedKmh = car.speed() * 3.6f;
        hud.rpm = car.rpm();
        hud.gear = car.gear();
        hud.reverse = car.reversing();
        hud.driftDeg = std::abs(car.slipAngle()) * 180.0f / sim::kPi;
        hud.muted = audio.muted();
        renderer.draw(rp, car.speed(), input.brake > 0.0f || input.handbrake,
                      hud, frameDt);
        pool->release();
      }
      audio.shutdown();
    } catch (const std::exception& ex) {
      std::printf("fatal: %s\n", ex.what());
      exitCode = 1;
    }
    initPool->release();
  }
  SDL_Metal_DestroyView(view);
  SDL_DestroyWindow(window);
  SDL_Quit();
  return exitCode;
}
