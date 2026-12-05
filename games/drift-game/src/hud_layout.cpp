#include "hud_layout.hpp"
#include "math_types.hpp"

#include <algorithm>
#include <cmath>

namespace rx7 {

HudLayout ComputeHudLayout(int screenW, int screenH) {
    const float w = static_cast<float>(std::max(screenW, 320));
    const float h = static_cast<float>(std::max(screenH, 240));

    HudLayout layout;
    layout.scale = Clamp(std::min(w / 1280.0f, h / 720.0f), 0.52f, 1.30f);
    layout.narrowMode = (w < 640.0f);
    layout.compactMode = (!layout.narrowMode && w < 900.0f);

    const float pad = std::round(Clamp(14.0f * layout.scale, 8.0f, 20.0f));
    const float gap = std::round(Clamp(10.0f * layout.scale, 6.0f, 14.0f));

    layout.fontTitle = std::max(14, static_cast<int>(std::round(24.0f * layout.scale)));
    layout.fontBody  = std::max(11, static_cast<int>(std::round(16.0f * layout.scale)));
    layout.fontSmall = std::max(10, static_cast<int>(std::round(13.0f * layout.scale)));

    // Top Row: Score panel (left) + Clickable Mute pill (right)
    const float muteW = std::round(Clamp(156.0f * layout.scale, 108.0f, 200.0f));
    const float muteH = std::round(Clamp(38.0f * layout.scale, 28.0f, 48.0f));
    layout.muteButton = {w - pad - muteW, pad, muteW, muteH};

    const float maxScoreW = std::max(140.0f, layout.muteButton.x - pad - gap);
    const float desiredScoreW = std::round(Clamp(275.0f * layout.scale, 165.0f, 340.0f));
    const float scoreW = std::min(desiredScoreW, maxScoreW);
    const float scoreH = std::round(Clamp((layout.narrowMode ? 76.0f : 92.0f) * layout.scale, 62.0f, 118.0f));
    layout.scorePanel = {pad, pad, scoreW, scoreH};

    // Bottom Row: Telemetry (right) + Controls Legend (left or compact strip)
    const float teleH = std::round(Clamp((layout.narrowMode ? 96.0f : 122.0f) * layout.scale, 76.0f, 152.0f));
    const float desiredTeleW = std::round(Clamp((layout.narrowMode ? 245.0f : 315.0f) * layout.scale, 190.0f, 390.0f));
    const float teleW = std::min(desiredTeleW, w - 2.0f * pad);
    layout.telemetryPanel = {w - pad - teleW, h - pad - teleH, teleW, teleH};

    layout.showWeightBall = (teleW >= 225.0f && teleH >= 86.0f);

    const float availLeftW = layout.telemetryPanel.x - pad - gap;
    const float availVertGap = layout.telemetryPanel.y - layout.scorePanel.Bottom() - 2.0f * gap;

    if (availLeftW >= 185.0f) {
        const float ctrlW = std::min(std::round(Clamp(320.0f * layout.scale, 185.0f, 380.0f)), availLeftW);
        const float ctrlH = std::min(std::round(Clamp(88.0f * layout.scale, 60.0f, 110.0f)), teleH);
        layout.controlsPanel = {pad, h - pad - ctrlH, ctrlW, ctrlH};
        layout.showControlsPanel = true;
    } else if (availVertGap >= 46.0f) {
        const float ctrlH = std::round(Clamp(30.0f * layout.scale, 24.0f, 34.0f));
        const float ctrlW = w - 2.0f * pad;
        layout.controlsPanel = {pad, layout.telemetryPanel.y - gap - ctrlH, ctrlW, ctrlH};
        layout.showControlsPanel = true;
    } else {
        layout.controlsPanel = {0.0f, 0.0f, 0.0f, 0.0f};
        layout.showControlsPanel = false;
    }

    // Center-top live drift banner (sits strictly below top row, above bottom row)
    const float topClear = std::max(layout.scorePanel.Bottom(), layout.muteButton.Bottom()) + gap;
    const float bottomClear = (layout.showControlsPanel && layout.controlsPanel.y < layout.telemetryPanel.y)
        ? layout.controlsPanel.y - gap
        : layout.telemetryPanel.y - gap;
    const float bannerW = std::min(std::round(Clamp(270.0f * layout.scale, 170.0f, 330.0f)), w - 2.0f * pad);
    const float bannerH = std::round(Clamp(44.0f * layout.scale, 30.0f, 54.0f));
    if (topClear + bannerH <= bottomClear) {
        layout.driftBanner = {(w - bannerW) * 0.5f, topClear, bannerW, bannerH};
    } else {
        layout.driftBanner = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    return layout;
}

} // namespace rx7

