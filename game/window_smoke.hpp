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
    void queue_controls(SDL_Window* window) {
        if (course_index_ == course_swaps_.size() || seconds() < course_swaps_[course_index_].time) return;
        push_key(window, SDLK_n);
        if (course_index_ == 0) push_key(window, SDLK_c);
        awaiting_course_ = true;
    }

    void check_course_change(const drift::Simulation& sim) {
        if (!awaiting_course_) return;
        const auto expected = course_swaps_[course_index_].level;
        if (sim.garage().level != expected || sim.state().vel != drift::Vec2{} || sim.ticks() != 0) {
            throw std::runtime_error("course key did not open the expected fresh run");
        }
        log_ << "Course key verified: " << drift::level_name(expected) << '\n';
        ++course_index_;
        awaiting_course_ = false;
    }

    drift::ControlInput controls() const {
        const double time = seconds();
        drift::ControlInput input{};
        if (time >= 0.8 && time < 9.5) input.throttle = 1.0;
        if (time >= 10.5 && time < 16.0) {
            input.throttle = 0.8;
            input.steer = time < 13.5 ? 0.32 : -0.40;
            input.handbrake = time >= 13.0 && time < 13.4 ? 1.0 : 0.0;
        }
        if (time >= 16.0) input.brake = 1.0;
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

    void tick(SDL_Window* window) {
        const double time = seconds();
        if (index_ >= schedule_.size() || time < schedule_[index_].time || resize_at_ != 0.0) return;
        const auto& shot = schedule_[index_];
        SDL_SetWindowSize(window, shot.width, shot.height);
        resize_at_ = time;
    }

    bool capture_due(SDL_Window* window) const {
        if (resize_at_ == 0.0 || seconds() - resize_at_ < 0.25) return false;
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
             << " drawable=" << width << 'x' << height << " level=" << drift::level_name(level) << '\n';
        ++index_;
        resize_at_ = 0.0;
    }

    void finish_if_due(std::uint64_t gpu_errors, double wall_seconds) {
        const bool timed_out = wall_seconds >= 120.0;
        if (seconds() < 19.0 && !timed_out) return;
        log_ << "Impact steps: " << impact_steps_ << "\nGPU errors: " << gpu_errors << '\n';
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
    // Slow frames can discard real time when the game's fixed-step clock caps catch-up work.
    double seconds() const { return static_cast<double>(physics_ticks_) * drift::Simulation::kDt; }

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
        double time;
        drift::Level level;
    };
    static constexpr std::array<CourseSwap, 7> course_swaps_{{
        {10.2, drift::Level::OpenDeck},
        {16.2, drift::Level::Practice},
        {16.4, drift::Level::Plaza},
        {16.6, drift::Level::FigureEight},
        {16.8, drift::Level::NightShift},
        {17.0, drift::Level::Slalom},
        {17.2, drift::Level::TokyoB2},
    }};
    struct Shot {
        double time;
        int width;
        int height;
        const char* name;
    };
    static constexpr std::array<Shot, 5> schedule_{{
        {0.2, 1280, 720, "01-wide.ppm"},
        {2.0, 420, 760, "02-narrow.ppm"},
        {4.0, 960, 540, "03-resized.ppm"},
        {10.2, 960, 540, "04-roof-reset.ppm"},
        {15.0, 1280, 800, "05-roof-driving.ppm"},
    }};
    std::filesystem::path directory_;
    std::ofstream log_;
    double resize_at_{0.0};
    std::size_t index_{0};
    std::size_t course_index_{0};
    std::uint64_t impact_steps_{0};
    std::uint64_t physics_ticks_{0};
    bool awaiting_course_{false};
    bool complete_{false};
};

}  // namespace app
