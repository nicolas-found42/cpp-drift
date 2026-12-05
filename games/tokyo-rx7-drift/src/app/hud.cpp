#include "hud.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string_view>

namespace rx7::app {

namespace {

struct RectCtx {
  std::vector<Vertex2D>& out;
  float invW;
  float invH;

  void quad(float x0, float y0, float x1, float y1, const float col[4]) const {
    const float nx0 = x0 * invW * 2.0f - 1.0f;
    const float nx1 = x1 * invW * 2.0f - 1.0f;
    const float ny0 = 1.0f - y0 * invH * 2.0f;
    const float ny1 = 1.0f - y1 * invH * 2.0f;

    out.push_back(Vertex2D{{nx0, ny0}, {col[0], col[1], col[2], col[3]}});
    out.push_back(Vertex2D{{nx0, ny1}, {col[0], col[1], col[2], col[3]}});
    out.push_back(Vertex2D{{nx1, ny1}, {col[0], col[1], col[2], col[3]}});

    out.push_back(Vertex2D{{nx0, ny0}, {col[0], col[1], col[2], col[3]}});
    out.push_back(Vertex2D{{nx1, ny1}, {col[0], col[1], col[2], col[3]}});
    out.push_back(Vertex2D{{nx1, ny0}, {col[0], col[1], col[2], col[3]}});
  }
};

// Minimal crisp 5x7 bitmap font encoded directly in code (zero external font files)
constexpr std::array<uint8_t, 7> glyphRows(char ch) noexcept {
  switch (ch) {
    case '0': return {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E};
    case '1': return {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E};
    case '2': return {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F};
    case '3': return {0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E};
    case '4': return {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02};
    case '5': return {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E};
    case '6': return {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E};
    case '7': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08};
    case '8': return {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E};
    case '9': return {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C};
    case 'A': return {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
    case 'B': return {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E};
    case 'C': return {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E};
    case 'D': return {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C};
    case 'E': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F};
    case 'F': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10};
    case 'G': return {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F};
    case 'H': return {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
    case 'I': return {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E};
    case 'K': return {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11};
    case 'L': return {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F};
    case 'M': return {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11};
    case 'N': return {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11};
    case 'O': return {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
    case 'P': return {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10};
    case 'R': return {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11};
    case 'S': return {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E};
    case 'T': return {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
    case 'U': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
    case 'V': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04};
    case 'W': return {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11};
    case 'X': return {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11};
    case 'Y': return {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04};
    case ':': return {0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00};
    case '/': return {0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10};
    case '.': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06};
    case '-': return {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
    case '+': return {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00};
    default:  return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  }
}

void drawText(const RectCtx& ctx,
              float x,
              float y,
              float px,
              std::string_view text,
              const float col[4]) {
  float cursorX = x;
  for (char ch : text) {
    const auto rows = glyphRows(ch);
    for (std::size_t r = 0; r < 7; ++r) {
      const uint8_t bits = rows[r];
      for (std::size_t c = 0; c < 5; ++c) {
        if ((bits & (1U << (4U - c))) != 0U) {
          const float gx = cursorX + static_cast<float>(c) * px;
          const float gy = y + static_cast<float>(r) * px;
          ctx.quad(gx, gy, gx + px, gy + px, col);
        }
      }
    }
    cursorX += 6.0f * px;
  }
}

}  // namespace

void buildHudGeometry(std::vector<Vertex2D>& out,
                      const HudTelemetry& hud,
                      int logicalWidth,
                      int logicalHeight) {
  out.clear();
  const float w = static_cast<float>(std::max(1, logicalWidth));
  const float h = static_cast<float>(std::max(1, logicalHeight));
  const RectCtx ctx{out, 1.0f / w, 1.0f / h};

  // Responsive scale keeps panels legible and non-overlapping even on narrow 480px windows
  const float s = std::clamp(std::min(w / 1280.0f, h / 720.0f), 0.45f, 1.25f);
  const float pad = 16.0f * s;

  constexpr float kBg[4] = {0.04f, 0.05f, 0.07f, 0.76f};
  constexpr float kBorder[4] = {0.95f, 0.74f, 0.10f, 0.90f};
  constexpr float kWhite[4] = {0.95f, 0.96f, 0.98f, 1.0f};
  constexpr float kMutedText[4] = {0.66f, 0.70f, 0.76f, 0.95f};
  constexpr float kAccent[4] = {0.98f, 0.78f, 0.14f, 1.0f};
  constexpr float kRed[4] = {0.96f, 0.22f, 0.18f, 1.0f};
  constexpr float kGreen[4] = {0.22f, 0.86f, 0.46f, 1.0f};

  // --- 1. Top-Left: Drift Telemetry & Score ---
  const float tlW = std::min(270.0f * s, w * 0.46f);
  const float tlH = 88.0f * s;
  ctx.quad(pad, pad, pad + tlW, pad + tlH, kBg);
  ctx.quad(pad, pad, pad + tlW, pad + 3.0f * s, kBorder);

  char buf[64]{};
  std::snprintf(buf, sizeof(buf), "TOTAL %d", static_cast<int>(hud.vehicle.driftScoreTotal));
  drawText(ctx, pad + 12.0f * s, pad + 12.0f * s, 2.3f * s, buf, kWhite);

  if (hud.vehicle.driftScoreCurrent > 1.0) {
    std::snprintf(buf,
                  sizeof(buf),
                  "DRIFT +%d X%.1f",
                  static_cast<int>(hud.vehicle.driftScoreCurrent),
                  hud.vehicle.driftMultiplier);
    drawText(ctx, pad + 12.0f * s, pad + 38.0f * s, 2.2f * s, buf, kAccent);
  } else {
    drawText(ctx, pad + 12.0f * s, pad + 38.0f * s, 2.0f * s, "TOKYO B3F RX-7", kMutedText);
  }

  std::snprintf(buf,
                sizeof(buf),
                "SLIP %d DEG",
                static_cast<int>(std::abs(hud.vehicle.bodySlipDeg)));
  drawText(ctx, pad + 12.0f * s, pad + 62.0f * s, 1.9f * s, buf,
           hud.vehicle.drifting ? kAccent : kMutedText);

  // --- 2. Top-Right: Audio Mute Badge & FPS ---
  const float trW = std::min(190.0f * s, w * 0.40f);
  const float trH = 54.0f * s;
  const float trX = w - pad - trW;
  ctx.quad(trX, pad, trX + trW, pad + trH, kBg);
  ctx.quad(trX, pad, trX + trW, pad + 3.0f * s, hud.muted ? kRed : kGreen);

  drawText(ctx,
           trX + 12.0f * s,
           pad + 12.0f * s,
           2.0f * s,
           hud.muted ? "AUDIO: MUTED" : "AUDIO: ON",
           hud.muted ? kRed : kGreen);
  std::snprintf(buf, sizeof(buf), "FPS %d", static_cast<int>(std::clamp(hud.fps, 0.0f, 999.0f)));
  drawText(ctx, trX + 12.0f * s, pad + 32.0f * s, 1.8f * s, buf, kMutedText);

  // --- 3. Bottom-Right: Speedometer, Gear, & Segmented 8500-RPM Tachometer ---
  const float brW = std::min(290.0f * s, w * 0.48f);
  const float brH = 104.0f * s;
  const float brX = w - pad - brW;
  const float brY = h - pad - brH;
  ctx.quad(brX, brY, brX + brW, brY + brH, kBg);
  ctx.quad(brX, brY, brX + brW, brY + 3.0f * s, kBorder);

  const int kmh = static_cast<int>(std::clamp(hud.vehicle.speedKmh, 0.0, 999.0));
  std::snprintf(buf, sizeof(buf), "%3d KM/H", kmh);
  drawText(ctx, brX + 12.0f * s, brY + 14.0f * s, 3.2f * s, buf, kWhite);

  if (hud.vehicle.gear == 0) {
    drawText(ctx, brX + brW - 44.0f * s, brY + 14.0f * s, 3.2f * s, "R", kRed);
  } else {
    std::snprintf(buf, sizeof(buf), "G%d", hud.vehicle.gear);
    drawText(ctx, brX + brW - 58.0f * s, brY + 14.0f * s, 2.8f * s, buf, kAccent);
  }

  // Segmented RPM bar (950 -> 8500 RPM)
  const float rpmNorm =
      std::clamp(static_cast<float>((hud.vehicle.engineRpm - 950.0) / 7550.0), 0.0f, 1.0f);
  constexpr int kRpmBars = 20;
  const float barAreaW = brW - 24.0f * s;
  const float barStep = barAreaW / static_cast<float>(kRpmBars);
  const float barY0 = brY + 54.0f * s;
  const float barY1 = brY + 74.0f * s;

  for (int i = 0; i < kRpmBars; ++i) {
    const float frac = static_cast<float>(i + 1) / static_cast<float>(kRpmBars);
    const bool lit = (rpmNorm >= frac - 0.03f);
    const float bx0 = brX + 12.0f * s + static_cast<float>(i) * barStep;
    const float bx1 = bx0 + barStep - 2.5f * s;
    constexpr float kOff[4] = {0.16f, 0.18f, 0.22f, 0.9f};
    const float* col = kOff;
    if (lit) {
      col = (frac > 0.84f) ? kRed : ((frac > 0.65f) ? kAccent : kGreen);
    }
    ctx.quad(bx0, barY0, bx1, barY1, col);
  }

  std::snprintf(buf, sizeof(buf), "13B %4d RPM", static_cast<int>(hud.vehicle.engineRpm));
  drawText(ctx, brX + 12.0f * s, brY + 82.0f * s, 1.8f * s, buf, kMutedText);

  // --- 4. Bottom-Left: Live 4-Wheel Weight Transfer Visualizer + Compact Controls ---
  const float blW = std::min(275.0f * s, w * 0.46f);
  const float blH = 104.0f * s;
  const float blY = h - pad - blH;
  ctx.quad(pad, blY, pad + blW, blY + blH, kBg);

  const float maxRefLoad = 5200.0f;
  const float padW = 24.0f * s;
  const float padH = 16.0f * s;
  const float cx = pad + 42.0f * s;
  const float cy = blY + 34.0f * s;

  const std::array<std::pair<float, float>, 4> wheelPos{{
      {cx - 20.0f * s, cy - 14.0f * s},  // FL
      {cx + 20.0f * s, cy - 14.0f * s},  // FR
      {cx - 20.0f * s, cy + 14.0f * s},  // RL
      {cx + 20.0f * s, cy + 14.0f * s},  // RR
  }};

  for (std::size_t i = 0; i < 4; ++i) {
    const float loadNorm = std::clamp(
        static_cast<float>(hud.vehicle.wheelLoads.n[i]) / maxRefLoad, 0.0f, 1.0f);
    const float wc[4] = {0.20f + 0.78f * loadNorm, 0.82f - 0.55f * loadNorm, 0.25f, 0.95f};
    const float wx = wheelPos[i].first;
    const float wy = wheelPos[i].second;
    ctx.quad(wx - padW * 0.5f, wy - padH * 0.5f, wx + padW * 0.5f, wy + padH * 0.5f, wc);
  }

  drawText(ctx, pad + 84.0f * s, blY + 12.0f * s, 1.8f * s, "WASD/ARR: DRIVE", kWhite);
  drawText(ctx, pad + 84.0f * s, blY + 32.0f * s, 1.8f * s, "SPACE: HANDBRAKE", kMutedText);
  drawText(ctx, pad + 84.0f * s, blY + 52.0f * s, 1.8f * s, "R: RESET  M: MUTE", kMutedText);
  drawText(ctx, pad + 12.0f * s, blY + 78.0f * s, 1.6f * s, "LOAD FL/FR/RL/RR", kMutedText);
}

}  // namespace rx7::app
