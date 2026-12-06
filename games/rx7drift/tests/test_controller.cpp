// Exercise routing with SDL's own virtual devices, without a window or physical pad.
#define SDL_MAIN_HANDLED
#include "controller.hpp"

#include <cstdio>

namespace {

bool exercise() {
    const int first = SDL_JoystickAttachVirtual(SDL_JOYSTICK_TYPE_GAMECONTROLLER, SDL_CONTROLLER_AXIS_MAX,
                                                SDL_CONTROLLER_BUTTON_MAX, 0);
    const int second = SDL_JoystickAttachVirtual(SDL_JOYSTICK_TYPE_GAMECONTROLLER, SDL_CONTROLLER_AXIS_MAX,
                                                 SDL_CONTROLLER_BUTTON_MAX, 0);
    if (first < 0 || second < 0) return false;
    const SDL_JoystickID first_id = SDL_JoystickGetDeviceInstanceID(first);
    const SDL_JoystickID second_id = SDL_JoystickGetDeviceInstanceID(second);
    app::Controller selected;
    selected.added(first);
    selected.added(second);
    if (!selected.owns(first_id) || selected.owns(second_id)) return false;
    selected.removed(second_id);  // an inactive disconnect must not replace the active pad
    if (!selected.owns(first_id)) return false;
    if (SDL_JoystickDetachVirtual(first) != 0) return false;
    selected.removed(first_id);
    if (selected.get() == nullptr || selected.owns(first_id)) return false;
    // With only the two virtual pads, the fallback must select the second one.
    // A physical controller connected to the test host may legitimately win the fallback.
    return first != 0 || selected.owns(second_id);
}

}  // namespace

int main() {
    SDL_SetMainReady();
    if (SDL_Init(SDL_INIT_GAMECONTROLLER) != 0) {
        std::fprintf(stderr, "SDL initialization: %s\n", SDL_GetError());
        return 1;
    }
    const bool ok = exercise();
    if (ok) std::puts("Virtual pad routing and fallback passed.");
    else std::fprintf(stderr, "Virtual pad routing or fallback failed: %s\n", SDL_GetError());
    SDL_Quit();
    return ok ? 0 : 1;
}
