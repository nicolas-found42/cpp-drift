#include "audio_synth.hpp"
#include "car_physics.hpp"
#include "garage.hpp"
#include "hud_layout.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void Check(bool cond, const std::string& name, const std::string& detail = "") {
    if (cond) {
        std::cout << "[PASS] " << name << "\n";
    } else {
        ++gFailures;
        std::cerr << "[FAIL] " << name;
        if (!detail.empty()) std::cerr << " -> " << detail;
        std::cerr << "\n";
    }
}

void TestSteeringWeightTransferAndDrift() {
    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    sim.Reset(garage);

    const float dt = 1.0f / 120.0f;

    rx7::ControlInput accel{1.0f, 0.0f, 0.0f, false};
    for (int i = 0; i < 180; ++i) sim.Step(dt, accel, garage);
    const float launchSpeed = sim.State().speedMs;
    const float squatFrontFrac = sim.State().frontLoadFrac;
    const float squatPitch = sim.State().pitchRad;
    Check(launchSpeed > 10.0f, "Straight launch reaches drift entry speed",
          "speed=" + std::to_string(launchSpeed));
    Check(squatFrontFrac < 0.48f && squatPitch > 0.005f,
          "Acceleration shifts weight rearward & pitches nose up (squat)",
          "frontFrac=" + std::to_string(squatFrontFrac) + " pitch=" + std::to_string(squatPitch));

    rx7::ControlInput brake{0.0f, 1.0f, 0.0f, false};
    for (int i = 0; i < 40; ++i) sim.Step(dt, brake, garage);
    Check(sim.State().frontLoadFrac > 0.54f && sim.State().pitchRad < -0.005f,
          "Braking shifts weight forward & induces nose dive",
          "frontFrac=" + std::to_string(sim.State().frontLoadFrac) + " pitch=" + std::to_string(sim.State().pitchRad));

    sim.Reset(garage);
    for (int i = 0; i < 200; ++i) sim.Step(dt, accel, garage);

    rx7::ControlInput initiate{0.6f, 0.0f, 1.0f, true};
    for (int i = 0; i < 35; ++i) sim.Step(dt, initiate, garage);

    float peakSlipDeg = 0.0f;
    bool drifted = false;
    float maxLatTransfer = 0.0f;
    for (int i = 0; i < 140; ++i) {
        rx7::ControlInput hold{0.85f, 0.0f, (sim.State().slipAngleDeg < -26.0f) ? -0.4f : 0.65f, false};
        sim.Step(dt, hold, garage);
        peakSlipDeg = std::max(peakSlipDeg, std::fabs(sim.State().slipAngleDeg));
        maxLatTransfer = std::max(maxLatTransfer, std::fabs(sim.State().rightLoadFrac - 0.50f));
        if (sim.State().isDrifting) drifted = true;
    }

    Check(drifted && peakSlipDeg >= 18.0f && peakSlipDeg <= 62.0f,
          "Controllable drift slide initiated and held in sweet spot (18-62 deg)",
          "peakSlipDeg=" + std::to_string(peakSlipDeg));
    Check(maxLatTransfer > 0.05f, "Cornering produces measurable lateral weight transfer",
          "maxLatDelta=" + std::to_string(maxLatTransfer));
    Check(!sim.Skids().empty(), "Drifting deposits persistent rubber skidmarks");

    for (int i = 0; i < 150; ++i) {
        float counter = rx7::Clamp(sim.State().slipAngleDeg * 0.04f, -1.0f, 1.0f);
        sim.Step(dt, {0.15f, 0.0f, counter, false}, garage);
    }
    Check(std::fabs(sim.State().slipAngleDeg) < 12.0f,
          "RX-7 recovers cleanly out of drift upon throttle lift + countersteer",
          "exitSlipDeg=" + std::to_string(sim.State().slipAngleDeg));
}

void TestGarageCollisionsAndRestart() {
    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    sim.Reset(garage);

    const float dt = 1.0f / 120.0f;

    sim.MutableStateForTests().pos = {-15.0f, 10.0f};
    sim.MutableStateForTests().yaw = 0.0f;
    sim.MutableStateForTests().vel = {14.0f, 0.0f};

    bool hitRecorded = false;
    float maxImpact = 0.0f;
    for (int i = 0; i < 120; ++i) {
        sim.Step(dt, {1.0f, 0.0f, 0.0f, false}, garage);
        if (sim.State().lastImpactSpeed > 1.0f) {
            hitRecorded = true;
            maxImpact = std::max(maxImpact, sim.State().lastImpactSpeed);
        }
    }
    Check(hitRecorded && maxImpact > 4.0f, "Pillar collision detected with realistic impact speed",
          "maxImpact=" + std::to_string(maxImpact));
    Check(sim.State().pos.x < -8.8f, "Car prevented from tunneling through structural pillar",
          "pos.x=" + std::to_string(sim.State().pos.x));

    sim.MutableStateForTests().pos = {garage.HalfWidth() - 4.0f, 0.0f};
    sim.MutableStateForTests().yaw = 0.0f;
    sim.MutableStateForTests().vel = {18.0f, 0.0f};
    for (int i = 0; i < 80; ++i) {
        sim.Step(dt, {1.0f, 0.0f, 0.0f, false}, garage);
    }
    Check(sim.State().pos.x <= garage.HalfWidth() - rx7::Rx7Simulation::kHalfLength + 0.1f,
          "Perimeter wall stops RX-7 cleanly inside garage deck",
          "pos.x=" + std::to_string(sim.State().pos.x));

    sim.Reset(garage);
    const rx7::CarState& r = sim.State();
    Check(std::fabs(r.pos.x - garage.SpawnPosition().x) < 1e-4f &&
          std::fabs(r.pos.y - garage.SpawnPosition().y) < 1e-4f &&
          r.speedMs < 1e-4f &&
          std::fabs(r.yawRate) < 1e-4f &&
          std::fabs(r.pitchRad) < 1e-4f &&
          std::fabs(r.rollRad) < 1e-4f &&
          r.currentDriftScore == 0.0f &&
          sim.Skids().empty(),
          "Restart resets pose, velocities, suspension springs, skids, and active combo cleanly");
}

void TestResponsiveHudScaling() {
    struct Viewport { int w; int h; const char* label; };
    const std::vector<Viewport> viewports = {
        {1920, 1080, "1920x1080 Full HD"},
        {1280, 720,  "1280x720 Default"},
        {800,  600,  "800x600 Compact"},
        {540,  800,  "540x800 Narrow Portrait"},
        {480,  720,  "480x720 Narrow Split"},
        {1400, 420,  "1400x420 Short Ultrawide"},
        {420,  320,  "420x320 Minimum Window"}
    };

    for (const auto& vp : viewports) {
        rx7::HudLayout l = rx7::ComputeHudLayout(vp.w, vp.h);
        std::vector<rx7::RectF> activePanels = {l.scorePanel, l.muteButton, l.telemetryPanel};
        if (l.showControlsPanel && l.controlsPanel.w > 0.0f) activePanels.push_back(l.controlsPanel);
        if (l.driftBanner.w > 0.0f) activePanels.push_back(l.driftBanner);

        bool allInBounds = true;
        for (const auto& r : activePanels) {
            if (r.x < 0.0f || r.y < 0.0f || r.Right() > static_cast<float>(vp.w) + 0.5f ||
                r.Bottom() > static_cast<float>(vp.h) + 0.5f || r.w < 40.0f || r.h < 20.0f) {
                allInBounds = false;
            }
        }

        bool noOverlaps = true;
        for (std::size_t i = 0; i < activePanels.size(); ++i) {
            for (std::size_t j = i + 1; j < activePanels.size(); ++j) {
                if (activePanels[i].Overlaps(activePanels[j])) {
                    noOverlaps = false;
                }
            }
        }

        Check(allInBounds && noOverlaps && l.fontSmall >= 10 && l.muteButton.w >= 100.0f,
              std::string("HUD bounds & zero overlap verified for ") + vp.label);
    }
}

void TestZFightingAndDepthInvariants() {
    using namespace rx7::GarageLayers;
    const bool strictOrder = (kFloorY < kMarkingY) && (kMarkingY < kSkidY) && (kSkidY < kCurbHeight);
    const bool minGap = (kMarkingY - kFloorY >= 0.01f) && (kSkidY - kMarkingY >= 0.01f) && (kStripeOutset >= 0.01f);
    const float clipRatio = kClipFar / kClipNear;

    Check(strictOrder && minGap,
          "Floor, painted markings, skidmarks, and hazard stripes have strict non-coplanar separation");
    Check(clipRatio <= 1500.0f && kClipNear >= 0.2f,
          "Depth clip plane ratio is tight (<= 1500:1) to prevent 24-bit z-fighting",
          "ratio=" + std::to_string(clipRatio));
}

void TestProceduralAudioAndMute() {
    rx7::AudioSynth synth(44100.0f);
    std::vector<float> buf(2048, 0.0f);

    rx7::AudioTelemetry idle{1100.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    synth.PushTelemetry(idle);
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));

    auto computeRmsAndFinite = [](const std::vector<float>& b, bool& finiteOk, float& peak) {
        double sumSq = 0.0;
        peak = 0.0f;
        finiteOk = true;
        for (float v : b) {
            if (!std::isfinite(v)) finiteOk = false;
            peak = std::max(peak, std::fabs(v));
            sumSq += static_cast<double>(v) * static_cast<double>(v);
        }
        return static_cast<float>(std::sqrt(sumSq / static_cast<double>(b.size())));
    };

    bool finIdle = true;
    float peakIdle = 0.0f;
    float rmsIdle = computeRmsAndFinite(buf, finIdle, peakIdle);
    Check(finIdle && rmsIdle > 0.01f && peakIdle <= 0.96f,
          "Procedural 13B-REW idle audio renders finite, non-clipping waveform");

    rx7::AudioTelemetry drift{7900.0f, 1.0f, 0.9f, 0.3f, 0.85f, 74.0f, 6.5f};
    synth.PushTelemetry(drift);
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));
    bool finDrift = true;
    float peakDrift = 0.0f;
    float rmsDrift = computeRmsAndFinite(buf, finDrift, peakDrift);
    Check(finDrift && rmsDrift > rmsIdle && peakDrift <= 0.96f,
          "High-RPM rotary + tire screech + thud raises RMS cleanly without clipping");

    synth.ToggleMute();
    Check(synth.IsMuted(), "Mute toggle updates state");
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));
    bool finMute = true;
    float peakMute = 0.0f;
    computeRmsAndFinite(buf, finMute, peakMute);
    Check(finMute && peakMute < 1e-5f, "Muted audio stream outputs exact silence after smooth fade",
          "peakMute=" + std::to_string(peakMute));
}

} // namespace

int main() {
    std::cout << "=== Tokyo RX-7 Drift Automated Verification Suite ===\n";
    TestSteeringWeightTransferAndDrift();
    TestGarageCollisionsAndRestart();
    TestResponsiveHudScaling();
    TestZFightingAndDepthInvariants();
    TestProceduralAudioAndMute();

    if (gFailures == 0) {
        std::cout << "=== ALL TESTS PASSED ===\n";
        return 0;
    }
    std::cerr << "=== " << gFailures << " TEST(S) FAILED ===\n";
    return 1;
}

