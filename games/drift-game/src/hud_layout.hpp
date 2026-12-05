#pragma once

namespace rx7 {

struct RectF {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;

    float Right() const { return x + w; }
    float Bottom() const { return y + h; }

    bool Contains(float px, float py) const {
        return px >= x && px <= Right() && py >= y && py <= Bottom();
    }

    bool Overlaps(const RectF& other) const {
        return x < other.Right() && Right() > other.x &&
               y < other.Bottom() && Bottom() > other.y;
    }
};

struct HudLayout {
    float scale = 1.0f;
    bool narrowMode = false;
    bool compactMode = false;
    bool showControlsPanel = true;
    bool showWeightBall = true;

    RectF scorePanel;
    RectF muteButton;
    RectF telemetryPanel;
    RectF controlsPanel;
    RectF driftBanner;

    int fontTitle = 22;
    int fontBody = 16;
    int fontSmall = 13;
};

HudLayout ComputeHudLayout(int screenW, int screenH);

} // namespace rx7

