// Ownership and event routing for the single controller used by the game loop.
#pragma once

#include <SDL.h>

namespace app {

class Controller {
public:
    Controller() = default;
    Controller(const Controller&) = delete;
    Controller& operator=(const Controller&) = delete;
    ~Controller() { if (pad_ != nullptr) SDL_GameControllerClose(pad_); }

    SDL_GameController* get() const { return pad_; }

    bool owns(SDL_JoystickID instance) const {
        return pad_ != nullptr && SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(pad_)) == instance;
    }

    void added(int index) {
        if (pad_ == nullptr && SDL_IsGameController(index) == SDL_TRUE) pad_ = SDL_GameControllerOpen(index);
    }

    void find_first() {
        const int count = SDL_NumJoysticks();
        for (int i = 0; pad_ == nullptr && i < count; ++i) added(i);
    }

    void removed(SDL_JoystickID instance) {
        if (!owns(instance)) return;
        SDL_GameControllerClose(pad_);
        pad_ = nullptr;
        find_first();
    }

private:
    SDL_GameController* pad_{nullptr};
};

}  // namespace app
