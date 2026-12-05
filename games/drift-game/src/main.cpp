#include "audio_synth.hpp"
#include "car_physics.hpp"
#include "garage.hpp"
#include "hud_layout.hpp"
#include "renderer.hpp"

#include "raylib.h"
#include <algorithm>

namespace {

rx7::AudioSynth* gAudioSynth = nullptr;

void RotaryAudioCallback(void* bufferData, unsigned int frames) {
    if (gAudioSynth && bufferData) {
        gAudioSynth->RenderMonoFloat(static_cast<float*>(bufferData), frames);
    }
}

rx7::ControlInput PollControls() {
    rx7::ControlInput in;
    if (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP))    in.throttle = 1.0f;
    if (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN))  in.brake = 1.0f;
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT))  in.steer -= 1.0f;
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) in.steer += 1.0f;
    in.handbrake = IsKeyDown(KEY_SPACE);
    return in;
}

} // namespace

int main() {
    // Enable resizable window, 4x MSAA anti-aliasing, and VSync to prevent shimmer/flicker
    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT | FLAG_VSYNC_HINT);
    InitWindow(1280, 720, "Tokyo RX-7 Drift — Shuto Parking Garage");
    SetWindowMinSize(420, 320);

    // Procedural 13B-REW rotary + tire audio stream (44.1 kHz, 32-bit float mono)
    InitAudioDevice();
    SetAudioStreamBufferSizeDefault(1024);
    rx7::AudioSynth audioSynth(44100.0f);
    gAudioSynth = &audioSynth;

    AudioStream audioStream = LoadAudioStream(44100, 32, 1);
    SetAudioStreamCallback(audioStream, RotaryAudioCallback);
    PlayAudioStream(audioStream);

    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    rx7::GameRenderer renderer;

    sim.Reset(garage);
    renderer.ResetCamera(sim.State());

    constexpr float kFixedDt = 1.0f / 120.0f;
    float accumulator = 0.0f;

    while (!WindowShouldClose()) {
        const float frameDt = std::min(GetFrameTime(), 0.05f);
        accumulator += frameDt;

        const rx7::HudLayout hudLayout = rx7::ComputeHudLayout(GetScreenWidth(), GetScreenHeight());

        if (IsKeyPressed(KEY_R)) {
            sim.Reset(garage);
            renderer.ResetCamera(sim.State());
            accumulator = 0.0f;
        }
        if (IsKeyPressed(KEY_M)) {
            audioSynth.ToggleMute();
        }
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
            const Vector2 mp = GetMousePosition();
            if (hudLayout.muteButton.Contains(mp.x, mp.y)) {
                audioSynth.ToggleMute();
            }
        }
        if (IsKeyPressed(KEY_C)) {
            renderer.CycleCameraMode();
        }

        const rx7::ControlInput input = PollControls();

        float peakImpact = 0.0f;
        while (accumulator >= kFixedDt) {
            sim.Step(kFixedDt, input, garage);
            peakImpact = std::max(peakImpact, sim.State().lastImpactSpeed);
            accumulator -= kFixedDt;
        }

        const rx7::CarState& st = sim.State();
        rx7::AudioTelemetry tele;
        tele.rpm = st.rpm;
        tele.throttle = input.throttle;
        tele.boost = st.boost;
        tele.bovTimer = st.bovTimer;
        tele.tireSlip = st.rearTireSlip;
        tele.speedKmh = st.speedKmh;
        tele.impactSpeed = peakImpact;
        audioSynth.PushTelemetry(tele);

        renderer.UpdateCamera(frameDt, st, garage);

        BeginDrawing();
        renderer.DrawWorld(sim, garage);
        renderer.DrawHud(sim, hudLayout, audioSynth.IsMuted());
        EndDrawing();
    }

    StopAudioStream(audioStream);
    gAudioSynth = nullptr;
    UnloadAudioStream(audioStream);
    CloseAudioDevice();
    CloseWindow();
    return 0;
}

