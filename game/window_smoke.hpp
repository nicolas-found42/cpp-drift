// Capture checkpoints and scripted controls for the live-window smoke test.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <SDL.h>

#include "camera.hpp"
#include "drift/simulation.hpp"

namespace app {

class WindowSmoke {
public:
    explicit WindowSmoke(const std::string& directory) : directory_(directory) {
        if (!enabled()) return;
        std::filesystem::create_directories(directory_);
        log_.open(directory_ / "window-smoke.log");
        if (!log_) throw std::runtime_error("cannot open the window smoke log");
    }

    bool enabled() const { return !directory_.empty(); }
    bool complete() const { return complete_; }
    bool physics_complete() const { return physics_ticks_ >= tick_at(19'000); }

    bool queue_controls(SDL_Window* window) const {
        if (course_index_ == course_swaps_.size() ||
            physics_ticks_ < tick_at(course_swaps_[course_index_].time_ms)) return false;
        push_key(window, SDLK_n);
        if (course_index_ == 0) push_key(window, SDLK_c);
        return true;
    }

    void check_course_change(const drift::Simulation& sim, const gfx::CameraRig& camera) {
        const auto expected = course_swaps_[course_index_].level;
        if (sim.garage().level != expected || sim.state().vel != drift::Vec2{} || sim.ticks() != 0) {
            throw std::runtime_error("course key did not open the expected fresh run");
        }
        log_ << "Course key verified: " << drift::level_name(expected) << " tick=" << physics_ticks_ << '\n';
        if (course_index_ == 0) {
            if (camera.mode() != gfx::CameraRig::Low) {
                throw std::runtime_error("camera key did not select the low camera");
            }
            log_ << "Camera key verified: " << camera.name() << '\n';
        }
        ++course_index_;
    }

    drift::ControlInput controls() const {
        drift::ControlInput input{};
        if (physics_ticks_ >= tick_at(800) && physics_ticks_ < tick_at(9'500)) input.throttle = 1.0;
        if (physics_ticks_ >= tick_at(10'500) && physics_ticks_ < tick_at(16'000)) {
            input.throttle = 0.8;
            input.steer = physics_ticks_ < tick_at(13'500) ? 0.32 : -0.40;
            input.handbrake = physics_ticks_ >= tick_at(13'000) && physics_ticks_ < tick_at(13'400) ? 1.0 : 0.0;
        }
        if (physics_ticks_ >= tick_at(16'000)) input.brake = 1.0;
        return input;
    }

    void observe(const drift::Simulation& sim) {
        const auto& car = sim.state();
        if (!drift::is_finite(car.pos) || !drift::is_finite(car.vel) ||
            !std::isfinite(car.yaw) || !std::isfinite(car.yaw_rate) || !std::isfinite(car.engine_rpm)) {
            throw std::runtime_error("non-finite car state during the window smoke test");
        }
        if (sim.last_impact_impulse() > 0.5 * sim.params().mass) ++impact_steps_;
        ++physics_ticks_;
    }

    void resize_if_due(SDL_Window* window) {
        if (index_ >= schedule_.size() || physics_ticks_ < tick_at(schedule_[index_].time_ms) ||
            resize_tick_ != 0) return;
        const auto& shot = schedule_[index_];
        SDL_SetWindowSize(window, shot.width, shot.height);
        resize_tick_ = physics_ticks_;
    }

    bool capture_due(SDL_Window* window) const {
        if (resize_tick_ == 0 || physics_ticks_ - resize_tick_ < tick_at(250)) return false;
        int w = 0;
        int h = 0;
        SDL_GetWindowSize(window, &w, &h);
        const auto& shot = schedule_[index_];
        return w == shot.width && h == shot.height;
    }

    std::string capture_path() const { return (directory_ / schedule_[index_].name).string(); }

    void captured(int width, int height, drift::Level level) {
        const auto& shot = schedule_[index_];
        log_ << shot.name << " logical=" << shot.width << 'x' << shot.height
             << " drawable=" << width << 'x' << height << " level=" << drift::level_name(level)
             << " resize_tick=" << resize_tick_ << " capture_tick=" << physics_ticks_ << '\n';
        ++index_;
        resize_tick_ = 0;
    }

    void finish_if_due(std::uint64_t gpu_errors, double wall_seconds) {
        const bool timed_out = wall_seconds >= 120.0;
        if (!physics_complete() && !timed_out) return;
        log_ << "Physics ticks: " << physics_ticks_ << "\nImpact steps: " << impact_steps_
             << "\nGPU errors: " << gpu_errors << '\n';
        if (timed_out || index_ != schedule_.size() || course_index_ != course_swaps_.size()
            || impact_steps_ == 0 || gpu_errors != 0) {
            log_.flush();
            throw std::runtime_error(std::string(timed_out ? "window smoke timed out" : "window smoke incomplete")
                + " after " + std::to_string(physics_ticks_) + " physics ticks, "
                + std::to_string(index_) + "/" + std::to_string(schedule_.size()) + " captures, "
                + std::to_string(course_index_) + "/" + std::to_string(course_swaps_.size()) + " course swaps, "
                + std::to_string(impact_steps_) + " impact steps and " + std::to_string(gpu_errors) + " GPU errors");
        }
        log_ << "Window smoke completed. All sampled physics states were finite.\n";
        log_.flush();
        if (!log_) throw std::runtime_error("could not write the window smoke log");
        complete_ = true;
    }

private:
    static constexpr std::uint64_t tick_at(std::uint64_t milliseconds) {
        return milliseconds * drift::Simulation::kHz / 1'000;
    }

    static void push_key(SDL_Window* window, SDL_Keycode key) {
        SDL_Event event{};
        event.type = SDL_KEYDOWN;
        event.key.windowID = SDL_GetWindowID(window);
        event.key.state = SDL_PRESSED;
        event.key.keysym.sym = key;
        if (SDL_PushEvent(&event) != 1) {
            throw std::runtime_error(std::string("could not send smoke control: ") + SDL_GetError());
        }
    }

    struct CourseSwap {
        std::uint64_t time_ms;
        drift::Level level;
    };
    static constexpr std::array<CourseSwap, 7> course_swaps_{{
        {10'200, drift::Level::OpenDeck},
        {16'200, drift::Level::Practice},
        {16'400, drift::Level::Plaza},
        {16'600, drift::Level::FigureEight},
        {16'800, drift::Level::NightShift},
        {17'000, drift::Level::Slalom},
        {17'200, drift::Level::TokyoB2},
    }};
    struct Shot {
        std::uint64_t time_ms;
        int width;
        int height;
        const char* name;
    };
    static constexpr std::array<Shot, 5> schedule_{{
        {200, 1280, 720, "01-wide.ppm"},
        {2'000, 420, 760, "02-narrow.ppm"},
        {4'000, 960, 540, "03-resized.ppm"},
        {10'200, 960, 540, "04-roof-reset.ppm"},
        {15'000, 1280, 800, "05-roof-driving.ppm"},
    }};
    std::filesystem::path directory_;
    std::ofstream log_;
    std::uint64_t resize_tick_{0};
    std::size_t index_{0};
    std::size_t course_index_{0};
    std::uint64_t impact_steps_{0};
    std::uint64_t physics_ticks_{0};
    bool complete_{false};
};

}  // namespace app
