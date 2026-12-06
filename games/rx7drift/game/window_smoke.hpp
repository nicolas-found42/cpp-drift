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
    bool driving() const { return seconds_ >= 0.8 && seconds_ < 9.5; }
    bool switch_to_deck(double seconds) const {
        return index_ == 3 && resize_at_ == 0.0 && seconds >= schedule_[3].time;
    }

    drift::ControlInput controls() const {
        drift::ControlInput input{};
        if (driving()) input.throttle = 1.0;
        if (seconds_ >= 10.5 && seconds_ < 16.0) {
            input.throttle = 0.8;
            input.steer = seconds_ < 13.5 ? 0.32 : -0.40;
            input.handbrake = seconds_ >= 13.0 && seconds_ < 13.4 ? 1.0 : 0.0;
        }
        if (seconds_ >= 16.0) input.brake = 1.0;
        return input;
    }

    void observe(const drift::Simulation& sim) {
        const auto& car = sim.state();
        if (!drift::is_finite(car.pos) || !drift::is_finite(car.vel) ||
            !std::isfinite(car.yaw) || !std::isfinite(car.yaw_rate) || !std::isfinite(car.engine_rpm)) {
            throw std::runtime_error("non-finite car state during the window smoke test");
        }
        if (sim.last_impact_impulse() > 0.5 * sim.params().mass) ++impact_steps_;
    }

    void tick(SDL_Window* window, double seconds) {
        seconds_ = seconds;
        if (index_ >= schedule_.size() || seconds_ < schedule_[index_].time || resize_at_ != 0.0) return;
        const auto& shot = schedule_[index_];
        SDL_SetWindowSize(window, shot.width, shot.height);
        resize_at_ = seconds_;
    }

    bool capture_due(SDL_Window* window) const {
        if (resize_at_ == 0.0 || seconds_ - resize_at_ < 0.25) return false;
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

    void finish_if_due(std::uint64_t gpu_errors) {
        if (seconds_ < 18.0) return;
        log_ << "Impact steps: " << impact_steps_ << "\nGPU errors: " << gpu_errors << '\n';
        if (index_ != schedule_.size() || impact_steps_ == 0 || gpu_errors != 0) {
            throw std::runtime_error("window smoke test missed a capture or collision, or recorded a GPU error");
        }
        log_ << "Window smoke completed. All sampled physics states were finite.\n";
        log_.flush();
        if (!log_) throw std::runtime_error("could not write the window smoke log");
        complete_ = true;
    }

private:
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
    double seconds_{0.0};
    double resize_at_{0.0};
    std::size_t index_{0};
    std::uint64_t impact_steps_{0};
    bool complete_{false};
};

}  // namespace app
