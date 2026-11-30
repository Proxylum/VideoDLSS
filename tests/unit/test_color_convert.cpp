#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "convert/Bands.h"
#include "convert/ColorConvert.h"
#include "convert/ColorPlan.h"

using namespace dlssvid;

namespace {
CpuFrame Frame(uint32_t w, uint32_t h, uint8_t y, uint8_t u, uint8_t v) {
    CpuFrame f;
    f.Allocate(FrameDesc{w, h, PixelFormat::Yuv420p});
    std::fill(f.Plane(0), f.Plane(0) + f.desc.PlaneSize(0), y);
    std::fill(f.Plane(1), f.Plane(1) + f.desc.PlaneSize(1), u);
    std::fill(f.Plane(2), f.Plane(2) + f.desc.PlaneSize(2), v);
    return f;
}
}  // namespace

TEST_CASE("YUV -> RGB: limited-range white, black and grey (BT.709)", "[convert][color]") {
    ColorInfo ci{ColorMatrix::Bt709, ColorRange::Limited};
    const PassImage white = YuvToRgb(Frame(4, 2, 235, 128, 128), ci, PixelType::F32);
    CHECK(white.channels == std::vector<std::string>{"R", "G", "B"});
    for (size_t c = 0; c < 3; ++c) CHECK(std::fabs(white.Get(1, 1, c) - 1.f) < 1e-6f);
    const PassImage black = YuvToRgb(Frame(4, 2, 16, 128, 128), ci, PixelType::F32);
    for (size_t c = 0; c < 3; ++c) CHECK(black.Get(0, 0, c) == 0.f);
    const PassImage grey = YuvToRgb(Frame(4, 2, 126, 128, 128), ci, PixelType::F32);  // (126-16)/219
    for (size_t c = 0; c < 3; ++c) CHECK(std::fabs(grey.Get(3, 1, c) - 110.f / 219.f) < 1e-6f);
    // super-white clamps
    const PassImage sw = YuvToRgb(Frame(2, 2, 255, 128, 128), ci, PixelType::F32);
    CHECK(sw.Get(0, 0, 0) == 1.f);
}

TEST_CASE("YUV -> RGB: full range and BT.601 red", "[convert][color]") {
    ColorInfo full{ColorMatrix::Bt709, ColorRange::Full};
    const PassImage w = YuvToRgb(Frame(2, 2, 255, 128, 128), full, PixelType::F32);
    CHECK(std::fabs(w.Get(0, 0, 1) - 1.f) < 1e-6f);
    // BT.601 limited: pure red (R=1,G=0,B=0) is Y=81, Cb=90, Cr=240
    ColorInfo c601{ColorMatrix::Bt601, ColorRange::Limited};
    const PassImage red = YuvToRgb(Frame(2, 2, 81, 90, 240), c601, PixelType::F32);
    CHECK(std::fabs(red.Get(0, 0, 0) - 1.f) < 0.01f);
    CHECK(red.Get(0, 0, 1) < 0.01f);
    CHECK(red.Get(0, 0, 2) < 0.01f);
    // BT.709 limited: pure blue is Y=32, Cb=240, Cr=118
    ColorInfo c709{ColorMatrix::Bt709, ColorRange::Limited};
    const PassImage blue = YuvToRgb(Frame(2, 2, 32, 240, 118), c709, PixelType::F32);
    CHECK(blue.Get(1, 1, 2) > 0.98f);
    CHECK(blue.Get(1, 1, 0) < 0.02f);
}

TEST_CASE("YUV -> RGB: output types and chroma replication", "[convert][color]") {
    ColorInfo ci{ColorMatrix::Bt709, ColorRange::Limited};
    CpuFrame f = Frame(4, 2, 126, 128, 128);  // mid grey so a chroma shift is visible without clamping
    f.Plane(1)[0] = 200;  // first 2x2 block gets a chroma shift
    const PassImage u16 = YuvToRgb(f, ci, PixelType::U16);
    CHECK(u16.type == PixelType::U16);
    CHECK(u16.Get(3, 1, 0) == std::round(110.f / 219.f * 65535.f));
    // the chroma shift affects pixels (0..1, 0..1) identically, not (2, 0)
    CHECK(u16.Get(0, 0, 2) == u16.Get(1, 1, 2));
    CHECK(u16.Get(0, 0, 2) != u16.Get(2, 0, 2));
    const PassImage f16 = YuvToRgb(f, ci, PixelType::F16);
    CHECK(f16.type == PixelType::F16);
    CHECK(std::fabs(f16.Get(3, 1, 1) - 110.f / 219.f) < 1e-3f);  // half precision of the grey level
}

TEST_CASE("ColorInfoFromStream uses metadata or resolution", "[convert][color]") {
    VideoStreamInfo i;
    i.width = 1920;
    i.height = 1080;
    i.colorSpace = 2;
    CHECK(ColorInfoFromStream(i).matrix == ColorMatrix::Bt709);
    i.height = 480;
    CHECK(ColorInfoFromStream(i).matrix == ColorMatrix::Bt601);
    i.colorSpace = 1;
    CHECK(ColorInfoFromStream(i).matrix == ColorMatrix::Bt709);
    i.colorRange = 2;
    CHECK(ColorInfoFromStream(i).range == ColorRange::Full);
    CHECK(ToString(ColorMatrix::Bt601) == "bt601");
    CHECK(ToString(ColorMatrix::Bt709) == "bt709");  // stage_params.matrix of every SDR manifest
}

// ---- TASK-0034: any bit depth and chroma layout; the 8-bit 4:2:0 path stays bit-identical ----------------------------

namespace {

// The 8-bit 4:2:0 converters as they were before the formats work: the generic ones must match them bit for bit
// (the golden references were made with these).
PassImage RefYuv420pToRgb(const CpuFrame& frame, const ColorInfo& info, PixelType outType) {
    const uint32_t w = frame.desc.width, h = frame.desc.height;
    PassImage out = MakePassImage(PassKind::ColorSource, w, h, outType);
    const bool full = info.range == ColorRange::Full;
    const float yScale = full ? 1.f / 255.f : 1.f / 219.f;
    const float yOff = full ? 0.f : 16.f;
    const float cScale = full ? 1.f / 255.f : 1.f / 224.f;
    const float kr = info.matrix == ColorMatrix::Bt709 ? 0.2126f : 0.299f;
    const float kb = info.matrix == ColorMatrix::Bt709 ? 0.0722f : 0.114f;
    const float kg = 1.f - kr - kb;
    const float crR = 2.f * (1.f - kr), cbB = 2.f * (1.f - kb), cbG = -2.f * kb * (1.f - kb) / kg, crG = -2.f * kr * (1.f - kr) / kg;
    const uint8_t* Y = frame.Plane(0);
    const uint8_t* U = frame.Plane(1);
    const uint8_t* V = frame.Plane(2);
    const size_t cw = frame.desc.PlaneWidth(1);
    const float scaleOut = outType == PixelType::U16 ? 65535.f : (outType == PixelType::U8 ? 255.f : 1.f);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const float yy = (static_cast<float>(Y[static_cast<size_t>(y) * w + x]) - yOff) * yScale;
            const size_t ci = static_cast<size_t>(y / 2) * cw + x / 2;
            const float cb = (static_cast<float>(U[ci]) - 128.f) * cScale;
            const float cr = (static_cast<float>(V[ci]) - 128.f) * cScale;
            out.Set(x, y, 0, std::clamp(yy + crR * cr, 0.f, 1.f) * scaleOut);
            out.Set(x, y, 1, std::clamp(yy + cbG * cb + crG * cr, 0.f, 1.f) * scaleOut);
            out.Set(x, y, 2, std::clamp(yy + cbB * cb, 0.f, 1.f) * scaleOut);
        }
    return out;
}

void RefRgbToYuv420p(const PassImage& rgb, const ColorInfo& info, CpuFrame& out) {
    const uint32_t w = rgb.width, h = rgb.height;
    out.Allocate(FrameDesc{w, h, PixelFormat::Yuv420p});
    const bool full = info.range == ColorRange::Full;
    const float kr = info.matrix == ColorMatrix::Bt709 ? 0.2126f : 0.299f;
    const float kb = info.matrix == ColorMatrix::Bt709 ? 0.0722f : 0.114f;
    const float kg = 1.f - kr - kb;
    const float scale = rgb.type == PixelType::U8 ? 1.f / 255.f : rgb.type == PixelType::U16 ? 1.f / 65535.f : 1.f;
    const float yScale = full ? 255.f : 219.f, yOff = full ? 0.f : 16.f, cScale = full ? 255.f : 224.f;
    uint8_t* Y = out.Plane(0);
    uint8_t* U = out.Plane(1);
    uint8_t* V = out.Plane(2);
    const size_t cw = out.desc.PlaneWidth(1), ch = out.desc.PlaneHeight(1);
    std::vector<float> cb(static_cast<size_t>(w) * h), cr(static_cast<size_t>(w) * h);
    auto q = [](float v) { return static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L)); };
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const float r = std::clamp(rgb.Get(x, y, 0) * scale, 0.f, 1.f);
            const float g = std::clamp(rgb.Get(x, y, 1) * scale, 0.f, 1.f);
            const float b = std::clamp(rgb.Get(x, y, 2) * scale, 0.f, 1.f);
            const float yy = kr * r + kg * g + kb * b;
            Y[static_cast<size_t>(y) * w + x] = q(yOff + yScale * yy);
            cb[static_cast<size_t>(y) * w + x] = (b - yy) / (2.f * (1.f - kb));
            cr[static_cast<size_t>(y) * w + x] = (r - yy) / (2.f * (1.f - kr));
        }
    for (size_t cy = 0; cy < ch; ++cy)
        for (size_t cx = 0; cx < cw; ++cx) {
            float sb = 0.f, sr = 0.f;
            int n = 0;
            for (uint32_t dy = 0; dy < 2; ++dy)
                for (uint32_t dx = 0; dx < 2; ++dx) {
                    const uint32_t x = std::min<uint32_t>(static_cast<uint32_t>(cx * 2 + dx), w - 1);
                    const uint32_t y = std::min<uint32_t>(static_cast<uint32_t>(cy * 2 + dy), h - 1);
                    sb += cb[static_cast<size_t>(y) * w + x];
                    sr += cr[static_cast<size_t>(y) * w + x];
                    ++n;
                }
            U[cy * cw + cx] = q(128.f + cScale * sb / static_cast<float>(n));
            V[cy * cw + cx] = q(128.f + cScale * sr / static_cast<float>(n));
        }
}

CpuFrame Pattern8(uint32_t w, uint32_t h) {
    CpuFrame f;
    f.Allocate(FrameDesc{w, h, PixelFormat::Yuv420p});
    for (size_t i = 0; i < f.desc.PlaneSize(0); ++i) f.Plane(0)[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    for (size_t i = 0; i < f.desc.PlaneSize(1); ++i) f.Plane(1)[i] = static_cast<uint8_t>((i * 13 + 40) & 0xFF);
    for (size_t i = 0; i < f.desc.PlaneSize(2); ++i) f.Plane(2)[i] = static_cast<uint8_t>((i * 5 + 200) & 0xFF);
    return f;
}

CpuFrame Frame16(uint32_t w, uint32_t h, PixelFormat fmt, int depth, uint16_t y, uint16_t u, uint16_t v) {
    CpuFrame f;
    f.Allocate(FrameDesc{w, h, fmt, static_cast<uint8_t>(depth)});
    std::fill(f.Plane16(0), f.Plane16(0) + f.desc.PlaneCols(0) * f.desc.PlaneHeight(0), y);
    std::fill(f.Plane16(1), f.Plane16(1) + f.desc.PlaneCols(1) * f.desc.PlaneHeight(1), u);
    std::fill(f.Plane16(2), f.Plane16(2) + f.desc.PlaneCols(2) * f.desc.PlaneHeight(2), v);
    return f;
}

}  // namespace

TEST_CASE("8-bit 4:2:0 conversions are bit-identical to the pre-10-bit implementation", "[convert][color][regression]") {
    const CpuFrame f = Pattern8(37, 23);  // odd sizes: the chroma edge handling too
    for (const ColorInfo ci : {ColorInfo{ColorMatrix::Bt709, ColorRange::Limited}, ColorInfo{ColorMatrix::Bt601, ColorRange::Full}}) {
        for (const PixelType t : {PixelType::F32, PixelType::F16, PixelType::U16, PixelType::U8}) {
            const PassImage a = YuvToRgb(f, ci, t), b = RefYuv420pToRgb(f, ci, t);
            REQUIRE(a.SameLayout(b));
            CHECK(a.data == b.data);
        }
        const PassImage rgba = YuvToRgba16f(f, ci), ref16 = RefYuv420pToRgb(f, ci, PixelType::F16);
        for (uint32_t y = 0; y < f.desc.height; ++y)
            for (uint32_t x = 0; x < f.desc.width; ++x)
                for (size_t c = 0; c < 3; ++c) REQUIRE(rgba.As<uint16_t>()[(static_cast<size_t>(y) * f.desc.width + x) * 4 + c] == ref16.As<uint16_t>()[(static_cast<size_t>(y) * f.desc.width + x) * 3 + c]);
        const PassImage rgb = YuvToRgb(f, ci, PixelType::F16);
        CpuFrame back, refBack;
        RgbToYuv420p(rgb, ci, back);
        RefRgbToYuv420p(rgb, ci, refBack);
        REQUIRE(back.desc == refBack.desc);
        CHECK(back.data == refBack.data);
    }
}

TEST_CASE("10-bit and 12-bit limited range scale with the depth", "[convert][color]") {
    const ColorInfo ci{ColorMatrix::Bt709, ColorRange::Limited};
    const PassImage white = YuvToRgb(Frame16(4, 2, PixelFormat::Yuv420p16, 10, 940, 512, 512), ci, PixelType::F32);
    for (size_t c = 0; c < 3; ++c) CHECK(std::fabs(white.Get(1, 1, c) - 1.f) < 1e-6f);
    const PassImage black = YuvToRgb(Frame16(4, 2, PixelFormat::Yuv420p16, 10, 64, 512, 512), ci, PixelType::F32);
    for (size_t c = 0; c < 3; ++c) CHECK(black.Get(0, 0, c) == 0.f);
    const PassImage grey = YuvToRgb(Frame16(4, 2, PixelFormat::Yuv422p16, 10, 502, 512, 512), ci, PixelType::F32);  // (502-64)/876 = 0.5
    for (size_t c = 0; c < 3; ++c) CHECK(std::fabs(grey.Get(3, 1, c) - 0.5f) < 1e-6f);
    const PassImage superWhite = YuvToRgb(Frame16(2, 2, PixelFormat::Yuv444p16, 10, 1023, 512, 512), ci, PixelType::F32);
    CHECK(superWhite.Get(0, 0, 0) == 1.f);
    // BT.709 pure blue at 10 bits is 4x the 8-bit code values 32 / 240 / 118
    const PassImage blue = YuvToRgb(Frame16(2, 2, PixelFormat::Yuv420p16, 10, 128, 960, 472), ci, PixelType::F32);
    CHECK(blue.Get(1, 1, 2) > 0.98f);
    CHECK(blue.Get(1, 1, 0) < 0.02f);
    CHECK(blue.Get(1, 1, 1) < 0.02f);
    const PassImage white12 = YuvToRgb(Frame16(2, 2, PixelFormat::Yuv444p16, 12, 3760, 2048, 2048), ci, PixelType::F32);
    CHECK(std::fabs(white12.Get(1, 1, 1) - 1.f) < 1e-6f);
    const ColorInfo full{ColorMatrix::Bt709, ColorRange::Full};
    const PassImage fullWhite = YuvToRgb(Frame16(2, 2, PixelFormat::Yuv420p16, 10, 1023, 512, 512), full, PixelType::F32);
    CHECK(std::fabs(fullWhite.Get(0, 0, 0) - 1.f) < 1e-6f);
    const PassImage fullGrey16 = YuvToRgb(Frame16(2, 2, PixelFormat::Yuv420p16, 16, 32768, 32768, 32768), full, PixelType::F32);
    CHECK(std::fabs(fullGrey16.Get(0, 0, 0) - 32768.f / 65535.f) < 1e-6f);
    // the RGBA16F path agrees with the generic one
    const CpuFrame g = Frame16(4, 2, PixelFormat::Yuv422p16, 10, 502, 600, 400);
    const PassImage a = YuvToRgba16f(g, ci), b = YuvToRgb(g, ci, PixelType::F16);
    for (size_t i = 0; i < 8; ++i)
        for (size_t c = 0; c < 3; ++c) CHECK(a.As<uint16_t>()[i * 4 + c] == b.As<uint16_t>()[i * 3 + c]);
    CHECK(a.As<uint16_t>()[3] == 0x3C00);  // alpha 1.0
    CpuFrame empty;
    empty.desc = FrameDesc{4, 2, PixelFormat::Yuv420p16, 10};
    CHECK_THROWS(YuvToRgb(empty, ci));
}

TEST_CASE("10-bit round trip keeps every luma code; 4:2:2 and 4:4:4 chroma are replicated and averaged per block", "[convert][color]") {
    // every 10-bit luma code in one row, full range: RGB -> back must give the code itself
    const ColorInfo full{ColorMatrix::Bt709, ColorRange::Full};
    CpuFrame ramp;
    ramp.Allocate(FrameDesc{1024, 1, PixelFormat::Yuv444p16, 10});
    for (uint32_t x = 0; x < 1024; ++x) {
        ramp.Plane16(0)[x] = static_cast<uint16_t>(x);
        ramp.Plane16(1)[x] = 512;
        ramp.Plane16(2)[x] = 512;
    }
    const PassImage rgb32 = YuvToRgb(ramp, full, PixelType::F32);
    CpuFrame back;
    RgbToYuv(rgb32, full, FrameDesc{0, 0, PixelFormat::Yuv444p16, 10}, back);
    REQUIRE(back.desc == ramp.desc);
    int exact = 0;
    for (uint32_t x = 0; x < 1024; ++x) exact += back.Plane16(0)[x] == x;
    CHECK(exact == 1024);
    CHECK(back.Plane16(1)[100] == 512);
    // through half floats the code can move by one at most
    const PassImage rgb16 = YuvToRgb(ramp, full, PixelType::F16);
    CpuFrame back16;
    RgbToYuv(rgb16, full, FrameDesc{0, 0, PixelFormat::Yuv444p16, 10}, back16);
    int maxDiff = 0;
    for (uint32_t x = 0; x < 1024; ++x) maxDiff = std::max(maxDiff, std::abs(static_cast<int>(back16.Plane16(0)[x]) - static_cast<int>(x)));
    CHECK(maxDiff <= 1);
    // limited range: the legal codes 64..940 come back exactly
    const ColorInfo lim{ColorMatrix::Bt709, ColorRange::Limited};
    CpuFrame backLim;
    RgbToYuv(YuvToRgb(ramp, lim, PixelType::F32), lim, FrameDesc{0, 0, PixelFormat::Yuv444p16, 10}, backLim);
    for (uint32_t x = 64; x <= 940; x += 7) CHECK(backLim.Plane16(0)[x] == x);
    CHECK(backLim.Plane16(0)[1000] == 940);  // above white clamps to white

    // 4:2:2: chroma shared by horizontal pairs, every row its own; 4:4:4: every pixel its own
    CpuFrame c422;
    c422.Allocate(FrameDesc{4, 2, PixelFormat::Yuv422p16, 10});
    std::fill(c422.Plane16(0), c422.Plane16(0) + 8, static_cast<uint16_t>(502));
    const uint16_t u[4] = {400, 600, 300, 700};  // (col 0, row 0), (col 1, row 0), (col 0, row 1), (col 1, row 1)
    for (int i = 0; i < 4; ++i) {
        c422.Plane16(1)[i] = u[i];
        c422.Plane16(2)[i] = 512;
    }
    const PassImage r422 = YuvToRgb(c422, lim, PixelType::F32);
    CHECK(r422.Get(0, 0, 2) == r422.Get(1, 0, 2));  // the pair shares its chroma
    CHECK(r422.Get(0, 0, 2) != r422.Get(2, 0, 2));
    CHECK(r422.Get(0, 0, 2) != r422.Get(0, 1, 2));  // rows differ: no vertical subsampling
    CpuFrame back422;
    RgbToYuv(r422, lim, FrameDesc{0, 0, PixelFormat::Yuv422p16, 10}, back422);
    for (int i = 0; i < 4; ++i) CHECK(std::abs(static_cast<int>(back422.Plane16(1)[i]) - u[i]) <= 1);
    CpuFrame c444;
    c444.Allocate(FrameDesc{2, 1, PixelFormat::Yuv444p, 8});
    c444.Plane(0)[0] = c444.Plane(0)[1] = 126;
    c444.Plane(1)[0] = 100;
    c444.Plane(1)[1] = 160;
    c444.Plane(2)[0] = c444.Plane(2)[1] = 128;
    const PassImage r444 = YuvToRgb(c444, lim, PixelType::F32);
    CHECK(r444.Get(0, 0, 2) != r444.Get(1, 0, 2));
    CpuFrame back444;
    RgbToYuv(r444, lim, FrameDesc{0, 0, PixelFormat::Yuv444p, 8}, back444);
    CHECK(back444.Plane(1)[0] == 100);
    CHECK(back444.Plane(1)[1] == 160);
    // RgbToYuv takes the size from the image and the layout from the target
    CpuFrame to10;
    RgbToYuv(r444, lim, FrameDesc{99, 99, PixelFormat::Yuv420p16, 10}, to10);
    CHECK(to10.desc == FrameDesc{2, 1, PixelFormat::Yuv420p16, 10});
    CHECK(std::abs(static_cast<int>(to10.Plane16(0)[0]) - 504) <= 1);  // 126 at 8 bits is 504 at 10
    CHECK(std::abs(static_cast<int>(to10.Plane16(1)[0]) - 520) <= 1);  // the mean of 100 and 160 is 130 -> 520
}

// TASK-0040: the viewport converts in bands of rows on several threads (8-12 ms single-threaded at 1080p); every pixel
// is computed alone, so any thread count - more threads than rows too - gives the same halves.
TEST_CASE("YuvToRgba16f in bands of rows is the same bit for bit whatever the thread count", "[convert][color][regression]") {
    struct Layout {
        uint32_t w, h;
        PixelFormat fmt;
        uint8_t depth;
    };
    for (const Layout lay : {Layout{37, 23, PixelFormat::Yuv420p, 8}, Layout{64, 40, PixelFormat::Yuv422p16, 10}, Layout{30, 5, PixelFormat::Yuv444p, 8},
                             Layout{48, 300, PixelFormat::Yuv420p16, 12}}) {
        CpuFrame f;
        f.Allocate(FrameDesc{lay.w, lay.h, lay.fmt, lay.depth});
        uint32_t seed = 12345;
        const uint32_t maxv = (1u << lay.depth) - 1u;
        if (f.desc.HighBitDepth()) {
            auto* p = reinterpret_cast<uint16_t*>(f.data.data());
            for (size_t i = 0; i < f.data.size() / 2; ++i) p[i] = static_cast<uint16_t>((seed = seed * 1664525u + 1013904223u) >> 16 & maxv);
        } else {
            for (auto& b : f.data) b = static_cast<uint8_t>((seed = seed * 1664525u + 1013904223u) >> 24);
        }
        const ColorInfo ci{ColorMatrix::Bt709, ColorRange::Limited};
        const PassImage one = YuvToRgba16f(f, ci, 1);
        for (const int threads : {2, 3, 7, 16, 0}) {
            INFO(lay.w << "x" << lay.h << " threads " << threads);
            CHECK(YuvToRgba16f(f, ci, threads).data == one.data);
        }
    }
}

// ---- TASK-0075 (HDR, PR TA): the BT.2020 matrix, one ResolveColor for every consumer, YuvToRgb in bands -----------------

namespace {

// ColorTagsFor as it was before ResolveColor (frozen here): the result tags of every SDR source must stay these.
ColorTags FrozenColorTagsFor(const ColorInfo& ci, const VideoStreamInfo& info) {
    ColorTags t;
    t.range = ci.range == ColorRange::Full ? 2 : 1;
    if (ci.matrix == ColorMatrix::Bt709) t.matrix = 1;
    else t.matrix = info.colorSpace == 5 ? 5 : 6;
    t.primaries = info.colorPrimaries;
    t.transfer = info.colorTrc;
    return t;
}

// TC-2 (tc-plan 2.1), written apart from ColorPlan.cpp: the Y'CbCr matrix a source off the legacy path is read with - its tag (M'):
// 2 (unsaid) and 9 BT.2020, 1 BT.709, 5 / 6 BT.601; any other has none here.
std::optional<ColorMatrix> MatrixByTag(int matrix) {
    if (matrix == 2 || matrix == 9) return ColorMatrix::Bt2020;
    if (matrix == 1) return ColorMatrix::Bt709;
    if (matrix == 5 || matrix == 6) return ColorMatrix::Bt601;
    return std::nullopt;
}

}  // namespace

// Pure BT.2020 red is (Kr, -Kr / (2 (1 - Kb)), 1/2): Y 294, Cb 387, Cr 960 at 10 bits limited. White (940/512/512) would not
// tell the matrices apart - Kr and Kb do not enter it.
TEST_CASE("BT.2020 matrix: pure red at 10 bits limited is Y 294, Cb 387, Cr 960 both ways", "[convert][color][hdr]") {
    const ColorInfo c2020{ColorMatrix::Bt2020, ColorRange::Limited};
    CHECK(ToString(ColorMatrix::Bt2020) == "bt2020");
    const PassImage red = YuvToRgb(Frame16(2, 2, PixelFormat::Yuv444p16, 10, 294, 387, 960), c2020, PixelType::F32);
    CHECK(std::fabs(red.Get(1, 1, 0) - 1.f) < 1e-3f);
    CHECK(std::fabs(red.Get(1, 1, 1)) < 1e-3f);
    CHECK(std::fabs(red.Get(1, 1, 2)) < 1e-3f);
    PassImage rgb;
    rgb.Allocate(2, 2, PixelType::F32, {"R", "G", "B"});
    for (uint32_t y = 0; y < 2; ++y)
        for (uint32_t x = 0; x < 2; ++x) rgb.Set(x, y, 0, 1.f);
    CpuFrame yuv;
    RgbToYuv(rgb, c2020, FrameDesc{0, 0, PixelFormat::Yuv444p16, 10}, yuv);
    CHECK(yuv.Plane16(0)[3] == 294);
    CHECK(yuv.Plane16(1)[3] == 387);
    CHECK(yuv.Plane16(2)[3] == 960);
    // the result of a BT.2020 conversion is tagged BT.2020 NCL, whatever the source said
    VideoStreamInfo i;
    i.colorSpace = 1;
    CHECK(ResultColorTags(c2020, i).matrix == 9);
}

// TA moved every consumer onto ResolveColor without changing what any of them reads; TB-2 (TASK-0079) stopped every other source; TC-2
// (TASK-0082) processes PQ / HLG as SDR from HDR and wide gamut / log as their codes (tc-plan 2.1). For every tag the stream can carry,
// both ranges and both sides of the 720-line rule: a source on the legacy path has each role ColorInfoFromStream with no conversion, the
// result tags the old ones and no colour token; any other has the roles, tags, pass colours and tokens of its class - the matrix by its
// tag, not by the height, the primaries and the range as the effective tags say them (WithoutReserved: 0, 3 and unnamed values unsaid) -
// or its stop, the very one ProcessStopOf gives the source card. ColorInfo is compared whole: a role that converts where it should not
// (or does not where it should) differs in convert / curve / gamut, not in the matrix. TC-3 (TASK-0083): a recent project's thumbnail
// reads as the guides do, a stopped source as the viewport does (its guides' reading is never set: ColorInfo{}, which the SDR reading at
// 576 lines and other gamuts' codes differ from), and never throws; the result's colour of a plan (PlanColourOf) is none on the legacy
// path, else the source as it is under the passthrough's tags - with HDR words exactly for PQ / HLG - or with a colour pass SDR from HDR /
// the codes under the result's tags (a stopped plan has no colour pass: it throws).
TEST_CASE("ResolveColor: legacy as before, PQ and HLG read SDR from HDR, wide and log codes, stops for other gamut matrices and mixed signalling",
          "[convert][color][hdr][regression]") {
    VideoStreamInfo i;
    int checked = 0, wrong = 0, legacy = 0, fromHdr2020 = 0, fromHdr709 = 0, codes = 0, byTag = 0;
    int thumbThrew = 0, codesStopApart = 0, gamutStopApart = 0;  // TC-3: Thumbnail() threw; a stop whose View() is not ColorInfo{}
    std::array<int, 7> stopped{};  // by ColourStop
    auto stops = [](auto&& role) {
        try {
            role();
        } catch (const ColourUnsupported&) {
            return true;
        }
        return false;
    };
    auto thumbnailOf = [](const ColorPlan& p) -> std::optional<ColorInfo> {  // nullopt: it threw
        try {
            return p.Thumbnail();
        } catch (...) {
            return std::nullopt;
        }
    };
    for (const uint32_t h : {576u, 1080u})
        for (int range = 0; range <= 2; ++range)
            for (int m = 0; m <= 18; ++m)
                for (int p = 0; p <= 18; ++p)
                    for (int t = 0; t <= 18; ++t) {
                        i.width = h * 16 / 9;
                        i.height = h;
                        i.codedHeight = h;
                        i.colorRange = range;
                        i.colorSpace = m;
                        i.colorPrimaries = p;
                        i.colorTrc = t;
                        ColourLayers in;
                        in.stream = in.container = RawTags{m, p, t, range, 0};
                        i.color = SourceColorOf(in, "420", "hevc");
                        const SourceColor& c = i.color;
                        const RawTags& e = c.effective;
                        const ColorInfo sdr = ColorInfoFromStream(i);
                        const ColorPlan plan = ResolveColor(i);
                        const std::optional<ColorInfo> thumb = thumbnailOf(plan);
                        if (!thumb) ++thumbThrew;
                        bool ok = plan.legacy == c.legacyPath && plan.cls == c.cls && ProcessStopOf(c) == plan.process &&
                                  plan.PassthroughMeta().Empty();  // no HDR records in this grid
                        if (c.legacyPath) {
                            ++legacy;
                            const ColorTags frozen = FrozenColorTagsFor(sdr, i);
                            ok = ok && plan.process == ColourStop::None && plan.all == ColourStop::None && plan.codes == ColourStop::None &&
                                 sdr.convert == Convert::None && plan.Colour() == sdr && plan.Guide() == sdr && plan.View() == sdr &&
                                 plan.MeasureDecode() == sdr && plan.Codes() == sdr && plan.ResultEncode() == sdr && plan.EncodeTags() == frozen &&
                                 plan.PassthroughTags() == frozen && plan.ColourPass() == PassColour{"srgb", ""} &&
                                 plan.CodesPass() == PassColour{"srgb", ""} && plan.ColourToken().empty() && plan.GuideToken().empty() &&
                                 !plan.FromHdr() && plan.why.empty() && thumb == sdr && !PlanColourOf(plan, false) && !PlanColourOf(plan, true);
                        } else {
                            const bool ipt = m == 15, rgb = m == 0 && (t == 16 || t == 18 || p == 9);
                            const ColourStop all = ipt ? ColourStop::DolbyVisionIpt : rgb ? ColourStop::RgbHdr : ColourStop::None;
                            const std::optional<ColorMatrix> matrix = MatrixByTag(e.matrix);
                            const int primaries = e.primaries == 2 ? 9 : e.primaries;
                            const ColorRange r = e.range == 2 ? ColorRange::Full : ColorRange::Limited;
                            ColourStop process = all;
                            if (process == ColourStop::None) {
                                if (m == 10 || m == 14) process = ColourStop::Matrix;  // BT.2020 CL, ICtCp (TB-2)
                                else if (c.cls == SourceClass::Legacy) process = ColourStop::LayersDiffer;  // not in this grid: below
                                else if (!matrix) process = ColourStop::Matrix;  // D5: fcc, smpte240m, ycgco ... - no Y'CbCr of theirs here
                                else if (c.Hdr() && primaries != 1 && primaries != 9) process = ColourStop::OtherGamut;  // P3, BT.601 ...
                            }
                            const ColourStop codesStop = all != ColourStop::None ? all
                                                         : process == ColourStop::Matrix || process == ColourStop::LayersDiffer ? process
                                                                                                                                  : ColourStop::None;
                            ok = ok && plan.all == all && plan.process == process && plan.codes == codesStop &&
                                 plan.PassthroughTags() == WrittenTags(c);
                            // TC-3: no colour pass - the source as it is, whatever its stop; HDR words for PQ / HLG only
                            const std::optional<PlanColour> asIs = PlanColourOf(plan, false);
                            ok = ok && asIs == PlanColour{PlanColour::Domain::AsIs, WrittenTags(c)} &&
                                 PlanColourWords(*asIs).rfind(c.Hdr() ? "the source as it is, with its HDR - " : "the source as it is, with its colour tags - ",
                                                              0) == 0;
                            if (codesStop != ColourStop::None) {  // nothing reads its codes: the viewport, info and compare keep the SDR reading
                                ok = ok && plan.View() == sdr && plan.MeasureDecode() == sdr && stops([&] { (void)plan.Codes(); });
                            } else {
                                const ColorInfo byTagInfo{*matrix, r};
                                const char* domain = c.cls == SourceClass::Pq    ? "pq"
                                                     : c.cls == SourceClass::Hlg ? "hlg"
                                                     : c.cls == SourceClass::Log ? "log"
                                                                                 : "srgb";
                                ok = ok && plan.View() == byTagInfo && plan.MeasureDecode() == byTagInfo && plan.Codes() == byTagInfo &&
                                     plan.CodesPass() == PassColour{domain, PrimariesName(primaries)};
                                if (byTagInfo.matrix != sdr.matrix) ++byTag;  // the height's rule would have read another matrix
                            }
                            if (process != ColourStop::None) {
                                ++stopped[static_cast<size_t>(process)];
                                ok = ok && !plan.why.empty() && !ToString(process).empty() && stops([&] { (void)plan.Colour(); }) &&
                                     stops([&] { (void)plan.Guide(); }) && stops([&] { (void)plan.ResultEncode(); }) &&
                                     stops([&] { (void)plan.EncodeTags(); }) && plan.ColourToken().empty() && plan.GuideToken().empty() &&
                                     !plan.FromHdr() && thumb == plan.View() && stops([&] { (void)PlanColourOf(plan, true); });
                                if (plan.View() != ColorInfo{}) ++(codesStop != ColourStop::None ? codesStopApart : gamutStopApart);
                            } else if (c.Hdr()) {  // SDR BT.709 from HDR: the matrix by the tag, then sdr1 (BT.709 primaries skip the gamut step)
                                if (primaries == 1) ++fromHdr709;
                                else ++fromHdr2020;
                                const ColorInfo toSdr{*matrix, r, Convert::HdrToSdr1, c.cls == SourceClass::Pq ? Curve::Pq : Curve::Hlg,
                                                      primaries == 1 ? Gamut::Bt709 : Gamut::Bt2020};
                                const std::string domain = c.cls == SourceClass::Pq ? "pq.sdr1" : "hlg.sdr1";
                                ok = ok && plan.Colour() == toSdr && plan.Guide() == toSdr &&
                                     plan.ResultEncode() == ColorInfo{ColorMatrix::Bt709, r} &&
                                     plan.EncodeTags() == ColorTags{r == ColorRange::Full ? 2 : 1, 1, 1, 1} &&
                                     plan.ColourPass() == PassColour{"srgb", "bt709"} && plan.ColourToken() == "c." + domain &&
                                     plan.GuideToken() == "g." + domain && plan.FromHdr() && plan.why.empty() && thumb == toSdr &&
                                     PlanColourOf(plan, true) == PlanColour{PlanColour::Domain::SdrFromHdr, ColorTags{r == ColorRange::Full ? 2 : 1, 1, 1, 1}};
                            } else {  // wide gamut, log: the codes under the source's tags, no conversion anywhere
                                ++codes;
                                const ColorInfo byTagInfo{*matrix, r};
                                const std::string domain = c.cls == SourceClass::Log ? "log" : "2020";
                                ok = ok && plan.Colour() == byTagInfo && plan.Guide() == byTagInfo && plan.ResultEncode() == byTagInfo &&
                                     plan.EncodeTags() == WrittenTags(c) && plan.ColourPass() == plan.CodesPass() &&
                                     plan.ColourToken() == "c." + domain && plan.GuideToken() == "g." + domain && !plan.FromHdr() &&
                                     plan.why.empty() && thumb == byTagInfo &&
                                     PlanColourOf(plan, true) == PlanColour{PlanColour::Domain::Codes, WrittenTags(c)};
                            }
                        }
                        if (!ok && ++wrong <= 5) {
                            INFO("height " << h << " range " << range << " matrix " << m << " primaries " << p << " trc " << t << " class "
                                           << ToString(c.cls) << " stop " << ToString(plan.process));
                            CHECK(ok);
                        }
                        ++checked;
                    }
    CHECK(wrong == 0);
    CHECK(checked == 2 * 3 * 19 * 19 * 19);
    CHECK(legacy > 0);
    CHECK(fromHdr2020 > 0);
    CHECK(fromHdr709 > 0);
    CHECK(codes > 0);
    CHECK(byTag > 0);  // 9 / 2 at 576 and at 1080 lines: BT.2020, not the height's BT.601 / BT.709
    CHECK(thumbThrew == 0);
    CHECK(codesStopApart > 0);  // a thumbnail of the guides' reading of a stop (ColorInfo{}) would be wrong there: BT.601 at 576 lines ...
    CHECK(gamutStopApart > 0);  // ... and the codes of another gamut by their matrix's tag
    for (const ColourStop s : {ColourStop::Matrix, ColourStop::DolbyVisionIpt, ColourStop::RgbHdr, ColourStop::OtherGamut}) {
        INFO(ToString(s));
        CHECK(stopped[static_cast<size_t>(s)] > 0);
    }
    CHECK(stopped[static_cast<size_t>(ColourStop::LayersDiffer)] == 0);  // one class in every layer here
    // every kind of stop has its own name (a switch without the kind's case would say "")
    std::vector<std::string_view> names;
    for (const ColourStop s : {ColourStop::None, ColourStop::Matrix, ColourStop::DolbyVisionIpt, ColourStop::RgbHdr, ColourStop::NoContainerTags,
                               ColourStop::OtherGamut, ColourStop::LayersDiffer})
        names.push_back(ToString(s));
    CHECK(names == std::vector<std::string_view>{"", "matrix", "dolby vision ipt", "rgb hdr", "no container tags", "other gamut", "layers differ"});
    // mixed signalling: SDR frames over PQ codec parameters (a ProRes colr) - stopped as layers that disagree, its codes too; not read as SDR
    ColourLayers mixed;
    mixed.stream = mixed.container = RawTags{9, 9, 16, 1, 0};
    mixed.containerRecords.mdcv = Mdcv{};  // a stale colr's records: not written with the frames' SDR tags
    mixed.containerRecords.mdcv->maxLum = {1000, 1};
    mixed.containerRecords.mdcv->hasLuminance = true;
    mixed.containerRecords.cll = Cll{1000, 400};
    FirstLookColor frame;
    frame.how = FirstLook::Decode;
    frame.tags = RawTags{1, 1, 1, 1, 0};
    mixed.first = frame;
    i.color = SourceColorOf(mixed, "422", "prores");
    REQUIRE(i.color.cls == SourceClass::Legacy);
    REQUIRE_FALSE(i.color.legacyPath);
    REQUIRE(i.color.hdr.cll);
    const ColorPlan m = ResolveColor(i);
    CHECK(ProcessStopOf(i.color) == ColourStop::LayersDiffer);
    CHECK(m.process == ColourStop::LayersDiffer);
    CHECK(m.codes == ColourStop::LayersDiffer);
    CHECK(m.all == ColourStop::None);
    CHECK(m.why.find("layers disagree") != std::string::npos);
    CHECK(m.why.find("its processing is not supported") != std::string::npos);
    CHECK(m.View() == ColorInfoFromStream(i));
    CHECK(m.Thumbnail() == m.View());  // TC-3: by its frames, as the viewport - not as PQ by the codec parameters
    CHECK(m.PassthroughTags().transfer == 1);  // the frames' tags as they are
    CHECK(m.PassthroughMeta().Empty());
    CHECK(m.ColourToken().empty());
    // TC-3: passed through as it is, under the frames' SDR tags - no HDR words; no colour pass of it
    REQUIRE(PlanColourOf(m, false) == PlanColour{PlanColour::Domain::AsIs, m.PassthroughTags()});
    CHECK(PlanColourWords(*PlanColourOf(m, false)) == "the source as it is, with its colour tags - matrix bt709, primaries bt709, transfer bt709, range tv");
    CHECK_THROWS_AS(PlanColourOf(m, true), ColourUnsupported);
    CHECK_THROWS_AS(RequireColour(m, ColourUse::Process, "process"), ColourUnsupported);
    CHECK_THROWS_AS(RequireColour(m, ColourUse::Codes, "export"), ColourUnsupported);
    CHECK_NOTHROW(RequireColour(m, ColourUse::Passthrough, "process"));
    // HLG of a ProRes frame header over colr 9/9/14 (the codec parameters say wide gamut): one source of the effective class, not layers
    // that disagree - processed as HLG
    ColourLayers hlg;
    hlg.stream = hlg.container = RawTags{9, 9, 14, 1, 0};
    FirstLookColor header;
    header.how = FirstLook::Decode;
    header.tags = RawTags{9, 9, 18, 1, 0};
    hlg.first = header;
    i.color = SourceColorOf(hlg, "422", "prores");
    REQUIRE(i.color.cls == SourceClass::Hlg);
    REQUIRE(i.color.rawCls == SourceClass::Wide);
    const ColorPlan h = ResolveColor(i);
    CHECK(ProcessStopOf(i.color) == ColourStop::None);
    CHECK(h.process == ColourStop::None);
    CHECK(h.codes == ColourStop::None);
    CHECK(h.Colour() == ColorInfo{ColorMatrix::Bt2020, ColorRange::Limited, Convert::HdrToSdr1, Curve::Hlg, Gamut::Bt2020});
    CHECK(h.ColourToken() == "c.hlg.sdr1");
    CHECK(h.Thumbnail() == h.Colour());  // TC-3: SDR from HLG, as the guides
    CHECK(PlanColourOf(h, true) == PlanColour{PlanColour::Domain::SdrFromHdr, ColorTags{1, 1, 1, 1}});
    CHECK(PlanColourOf(h, false) == PlanColour{PlanColour::Domain::AsIs, ColorTags{1, 9, 9, 18}});  // the frame header's HLG passed through
    // an IPT base: refused in every mode, with its kind
    ColourLayers ipt;
    DoviConf p5;
    p5.profile = 5;
    ipt.dovi = p5;
    i.color = SourceColorOf(ipt, "420", "hevc");
    try {
        RequireColour(ResolveColor(i), ColourUse::Passthrough, "process --passthrough: a.mkv");
        FAIL("passthrough of an IPT base was not refused");
    } catch (const ColourUnsupported& e) {
        CHECK(e.kind == ColourStop::DolbyVisionIpt);
        CHECK(std::string(e.what()).rfind("process --passthrough: a.mkv: a Dolby Vision IPT base layer", 0) == 0);
    }
}

// TC-2 (TASK-0082): what a processed result is tagged and what its colour passes hold, by domain, as literal values. SDR from HDR is
// tagged BT.709 with the source's range whatever the source said, its passes srgb / bt709, its codes pq / hlg under the primaries; wide
// gamut and log keep the tags passthrough writes (WrittenTags: the unsaid ones filled), their passes srgb / log under the primaries; the
// tokens name the domain; an SDR source has none of it. TC-3: the words `process --plan` says the result's colour in, by domain.
TEST_CASE("Result passthrough and pass colour of each domain", "[convert][color][hdr]") {
    auto plan = [](const RawTags& tags) {
        VideoStreamInfo i;
        i.width = 1920;
        i.height = i.codedHeight = 1080;
        i.colorSpace = tags.matrix;
        i.colorPrimaries = tags.primaries;
        i.colorTrc = tags.trc;
        i.colorRange = tags.range;
        ColourLayers in;
        in.stream = in.container = tags;
        i.color = SourceColorOf(in, "420", "hevc");
        return ResolveColor(i);
    };
    const ColorPlan pq = plan(RawTags{9, 9, 16, 1, 0});
    CHECK(pq.EncodeTags() == ColorTags{1, 1, 1, 1});  // range, matrix, primaries, transfer: not the source's
    CHECK(pq.PassthroughTags() == ColorTags{1, 9, 9, 16});
    CHECK(pq.ResultEncode() == ColorInfo{ColorMatrix::Bt709, ColorRange::Limited});
    CHECK(pq.ColourPass() == PassColour{"srgb", "bt709"});
    CHECK(pq.CodesPass() == PassColour{"pq", "bt2020"});
    CHECK(pq.ColourToken() == "c.pq.sdr1");
    CHECK(pq.GuideToken() == "g.pq.sdr1");
    CHECK(pq.FromHdr());
    const ColorPlan pqFull = plan(RawTags{2, 2, 16, 2, 0});  // no matrix nor primaries said, full range
    CHECK(pqFull.EncodeTags() == ColorTags{2, 1, 1, 1});
    CHECK(pqFull.PassthroughTags() == ColorTags{2, 9, 9, 16});
    CHECK(pqFull.ResultEncode() == ColorInfo{ColorMatrix::Bt709, ColorRange::Full});
    CHECK(pqFull.Colour() == ColorInfo{ColorMatrix::Bt2020, ColorRange::Full, Convert::HdrToSdr1, Curve::Pq, Gamut::Bt2020});
    const ColorPlan hlg709 = plan(RawTags{1, 1, 18, 1, 0});  // HLG under BT.709 primaries: no gamut step
    CHECK(hlg709.Colour() == ColorInfo{ColorMatrix::Bt709, ColorRange::Limited, Convert::HdrToSdr1, Curve::Hlg, Gamut::Bt709});
    CHECK(hlg709.EncodeTags() == ColorTags{1, 1, 1, 1});
    CHECK(hlg709.PassthroughTags() == ColorTags{1, 1, 1, 18});
    CHECK(hlg709.ColourPass() == PassColour{"srgb", "bt709"});
    CHECK(hlg709.CodesPass() == PassColour{"hlg", "bt709"});
    CHECK(hlg709.ColourToken() == "c.hlg.sdr1");
    const ColorPlan wide = plan(RawTags{9, 9, 2, 1, 0});  // BT.2020 without a curve: BT.709's written
    CHECK(wide.EncodeTags() == ColorTags{1, 9, 9, 1});
    CHECK(wide.PassthroughTags() == ColorTags{1, 9, 9, 1});
    CHECK(wide.Colour() == ColorInfo{ColorMatrix::Bt2020, ColorRange::Limited});
    CHECK(wide.ResultEncode() == ColorInfo{ColorMatrix::Bt2020, ColorRange::Limited});
    CHECK(wide.ColourPass() == PassColour{"srgb", "bt2020"});
    CHECK(wide.CodesPass() == PassColour{"srgb", "bt2020"});
    CHECK(wide.ColourToken() == "c.2020");
    CHECK(wide.GuideToken() == "g.2020");
    CHECK_FALSE(wide.FromHdr());
    const ColorPlan log = plan(RawTags{2, 9, 9, 2, 0});  // a log curve, the matrix unsaid, full range
    CHECK(log.EncodeTags() == ColorTags{2, 9, 9, 9});
    CHECK(log.PassthroughTags() == ColorTags{2, 9, 9, 9});
    CHECK(log.ResultEncode() == ColorInfo{ColorMatrix::Bt2020, ColorRange::Full});
    CHECK(log.ColourPass() == PassColour{"log", "bt2020"});
    CHECK(log.CodesPass() == PassColour{"log", "bt2020"});
    CHECK(log.ColourToken() == "c.log");
    CHECK(log.GuideToken() == "g.log");
    CHECK_FALSE(log.FromHdr());
    const ColorPlan sdr = plan(RawTags{1, 1, 1, 1, 0});
    CHECK(sdr.legacy);
    CHECK(sdr.EncodeTags() == ColorTags{1, 1, 1, 1});
    CHECK(sdr.PassthroughTags() == ColorTags{1, 1, 1, 1});
    CHECK(sdr.ColourPass() == PassColour{"srgb", ""});
    CHECK(sdr.CodesPass() == PassColour{"srgb", ""});
    CHECK(sdr.ColourToken().empty());
    CHECK(sdr.GuideToken().empty());
    CHECK_FALSE(sdr.FromHdr());
    // TC-3 (TASK-0083): the result's colour of each domain in `process --plan`'s words and its JSON's name (every domain: MSVC does not
    // warn of a case left out); none for SDR
    CHECK(PlanColourWords(*PlanColourOf(pq, true)) == "SDR BT.709 from HDR - matrix bt709, primaries bt709, transfer bt709, range tv");
    CHECK(PlanColourWords(*PlanColourOf(pqFull, true)) == "SDR BT.709 from HDR - matrix bt709, primaries bt709, transfer bt709, range pc");
    CHECK(PlanColourWords(*PlanColourOf(pq, false)) == "the source as it is, with its HDR - matrix bt2020nc, primaries bt2020, transfer smpte2084, range tv");
    CHECK(PlanColourWords(*PlanColourOf(hlg709, false)) == "the source as it is, with its HDR - matrix bt709, primaries bt709, transfer arib-std-b67, range tv");
    CHECK(PlanColourWords(*PlanColourOf(wide, true)) ==
          "the codes as they are, under the source's tags - matrix bt2020nc, primaries bt2020, transfer bt709, range tv");
    CHECK(PlanColourWords(*PlanColourOf(log, true)) == "the codes as they are, under the source's tags - matrix bt2020nc, primaries bt2020, transfer log100, range pc");
    CHECK(PlanColourWords(*PlanColourOf(wide, false)) == "the source as it is, with its colour tags - matrix bt2020nc, primaries bt2020, transfer bt709, range tv");
    CHECK_FALSE(PlanColourOf(sdr, true));
    CHECK_FALSE(PlanColourOf(sdr, false));
    std::vector<std::string_view> domains;
    for (const PlanColour::Domain d : {PlanColour::Domain::SdrFromHdr, PlanColour::Domain::Codes, PlanColour::Domain::AsIs}) domains.push_back(ToString(d));
    CHECK(domains == std::vector<std::string_view>{"sdr_from_hdr", "codes", "as_is"});
}

// U23 (TC-2, TASK-0082; tc-plan §4.5, §7.2): what export reads and writes, over the whole grid - class x --dynamic-range x the comfyui
// preset. By default the codes as they are (PQ / HLG under their primaries, wide gamut and log under their tags), an SDR source as
// before; SDR from HDR for sdr and comfyui; each refusal in its own words, and hdr with comfyui an error of the arguments whatever the
// source. The literals are the CLI's (`export: <input>: ...`, I19 / I21 read them through it).
TEST_CASE("Export colour by class, mode and preset", "[convert][color][hdr]") {
    const std::string where = "export: a.mkv";
    struct Source {
        const char* name;
        ColourLayers layers;
        const char* chroma;
        const char* codec;
    };
    auto layers = [](RawTags t) {
        ColourLayers in;
        in.stream = in.container = t;
        return in;
    };
    ColourLayers mixed = layers(RawTags{9, 9, 16, 1, 0});  // SDR frame headers under a PQ colr (ProRes)
    FirstLookColor frame;
    frame.how = FirstLook::Decode;
    frame.tags = RawTags{1, 1, 1, 1, 0};
    mixed.first = frame;
    const std::vector<Source> sources = {
        {"sdr", layers(RawTags{1, 1, 1, 1, 0}), "420", "hevc"},     {"pq", layers(RawTags{9, 9, 16, 1, 0}), "420", "hevc"},
        {"hlg", layers(RawTags{9, 9, 18, 1, 0}), "420", "hevc"},    {"wide", layers(RawTags{9, 9, 1, 1, 0}), "420", "hevc"},
        {"log", layers(RawTags{9, 9, 9, 1, 0}), "420", "hevc"},     {"p3", layers(RawTags{9, 12, 16, 1, 0}), "420", "hevc"},
        {"ycgco", layers(RawTags{8, 9, 16, 1, 0}), "420", "hevc"},  {"mixed", mixed, "422", "prores"},
        {"ictcp", layers(RawTags{14, 9, 16, 1, 0}), "420", "hevc"},
    };
    // the outcome of a cell: what is read and written, or the refusal (its text, and its kind when it is a stop)
    struct Outcome {
        std::optional<ExportColour> ec;
        std::string text;
        std::optional<ColourStop> kind;
    };
    auto cell = [&](const ColorPlan& plan, DynamicRange mode, bool comfy) {
        Outcome o;
        try {
            o.ec = ResolveExportColour(plan, mode, comfy, where);
        } catch (const ColourUnsupported& e) {
            o.text = e.what();
            o.kind = e.kind;
        } catch (const Error& e) {
            o.text = e.what();
        }
        return o;
    };
    auto same = [](const ExportColour& a, const ExportColour& b) { return a.decode == b.decode && a.pass == b.pass && a.converted == b.converted; };
    const ColorInfo codes2020{ColorMatrix::Bt2020, ColorRange::Limited};
    const std::string argError = where + ": --dynamic-range hdr does not go with the comfyui preset: it takes SDR";
    std::vector<std::string> refusals;  // every refusal text met, once per distinct text
    int cells = 0;
    for (const Source& s : sources) {
        VideoStreamInfo i;
        i.width = 1920;
        i.height = i.codedHeight = 1080;
        i.colorSpace = s.layers.stream.matrix;
        i.colorPrimaries = s.layers.stream.primaries;
        i.colorTrc = s.layers.stream.trc;
        i.colorRange = s.layers.stream.range;
        i.color = SourceColorOf(s.layers, s.chroma, s.codec);
        const ColorPlan plan = ResolveColor(i);
        const std::string name = s.name;
        for (const DynamicRange mode : {DynamicRange::Auto, DynamicRange::Hdr, DynamicRange::Sdr})
            for (const bool comfy : {false, true}) {
                INFO(name << " " << ToString(mode) << (comfy ? " comfyui" : ""));
                ++cells;
                const Outcome o = cell(plan, mode, comfy);
                if (!o.text.empty() && std::find(refusals.begin(), refusals.end(), o.text) == refusals.end()) refusals.push_back(o.text);
                if (mode == DynamicRange::Hdr && comfy) {  // first, whatever the source
                    CHECK(o.text == argError);
                    CHECK_FALSE(o.kind);
                    continue;
                }
                const bool sdr = mode == DynamicRange::Sdr || comfy;
                if (name == "sdr") {
                    REQUIRE(plan.legacy);
                    if (mode == DynamicRange::Hdr) {
                        CHECK(o.text == where + ": the source is SDR: it has no HDR codes - export it without --dynamic-range hdr");
                        CHECK_FALSE(o.kind);
                    } else {  // as before: ColorInfoFromStream, srgb without primaries
                        REQUIRE(o.ec);
                        CHECK(same(*o.ec, ExportColour{ColorInfoFromStream(i), PassColour{"srgb", ""}, false}));
                    }
                } else if (name == "pq" || name == "hlg") {
                    REQUIRE(o.ec);
                    if (!sdr) CHECK(same(*o.ec, ExportColour{codes2020, PassColour{name, "bt2020"}, false}));
                    else {
                        CHECK(same(*o.ec, ExportColour{plan.Colour(), PassColour{"srgb", "bt709"}, true}));
                        CHECK(o.ec->decode.convert == Convert::HdrToSdr1);
                    }
                } else if (name == "p3") {  // its codes under their primaries; no SDR reading of that gamut yet
                    REQUIRE(plan.process == ColourStop::OtherGamut);
                    if (!sdr) {
                        REQUIRE(o.ec);
                        CHECK(same(*o.ec, ExportColour{codes2020, PassColour{"pq", "smpte432"}, false}));
                    } else {
                        CHECK(o.kind == ColourStop::OtherGamut);
                        CHECK(o.text == where + (comfy ? ": the comfyui preset takes SDR, and HDR PQ under primaries smpte432 has no SDR reading yet - export "
                                                         "its codes without the preset"
                                                       : ": the SDR reading of HDR PQ under primaries smpte432 comes with HDR results (a later version) - "
                                                         "export its codes without --dynamic-range sdr"));
                    }
                } else if (name == "wide" || name == "log") {  // the codes under their tags: neither SDR nor HDR
                    const std::string what = name == "wide" ? "wide gamut SDR" : "log curve";
                    if (comfy)
                        CHECK(o.text == where + ": the comfyui preset takes SDR BT.709, and " + what +
                                            " is not converted - export its codes as they are without the preset");
                    else if (mode == DynamicRange::Sdr)
                        CHECK(o.text == where + ": SDR is not available for " + what +
                                            ": wide gamut and log curves are not converted - export its codes as they are without --dynamic-range sdr");
                    else if (mode == DynamicRange::Hdr)
                        CHECK(o.text == where + ": the source is not HDR (" + what +
                                            "): its codes are written as they are anyway - export it without --dynamic-range hdr");
                    else {
                        REQUIRE(o.ec);
                        CHECK(same(*o.ec, ExportColour{codes2020, PassColour{name == "wide" ? "srgb" : "log", "bt2020"}, false}));
                    }
                    if (!o.ec) CHECK_FALSE(o.kind);
                } else {  // a matrix the reading has no Y'CbCr for, layers that disagree: neither the codes nor SDR, in the plan's words
                    const ColourStop want = name == "mixed" ? ColourStop::LayersDiffer : ColourStop::Matrix;
                    REQUIRE(plan.codes == want);
                    CHECK(o.kind == want);
                    CHECK_FALSE(plan.why.empty());
                    CHECK(o.text == where + ": " + plan.why);
                }
            }
    }
    CHECK(cells == 54);
    // the refusals: the arguments' one, SDR's hdr, P3's two, three of wide and three of log, and the three stops - 13 texts, none shared
    CHECK(refusals.size() == 13);
}

// The guides (depth, flow), FG, export, compare and the thumbnails convert with YuvToRgb; in bands of rows it must give the very same
// values as the single-threaded walk it was, whatever the count - more threads than rows too.
TEST_CASE("YuvToRgb in bands of rows is the same bit for bit whatever the thread count", "[convert][color][hdr][regression]") {
    struct Layout {
        uint32_t w, h;
        PixelFormat fmt;
        uint8_t depth;
    };
    for (const Layout lay : {Layout{22, 37, PixelFormat::Yuv420p, 8}, Layout{22, 37, PixelFormat::Yuv422p, 8}, Layout{22, 37, PixelFormat::Yuv444p, 8},
                             Layout{22, 37, PixelFormat::Yuv420p16, 10}, Layout{22, 37, PixelFormat::Yuv422p16, 12}, Layout{22, 37, PixelFormat::Yuv444p16, 10},
                             Layout{48, 301, PixelFormat::Yuv420p16, 10}}) {
        CpuFrame f;
        f.Allocate(FrameDesc{lay.w, lay.h, lay.fmt, lay.depth});
        uint32_t seed = 4242;
        const uint32_t maxv = (1u << lay.depth) - 1u;
        if (f.desc.HighBitDepth()) {
            auto* p = reinterpret_cast<uint16_t*>(f.data.data());
            for (size_t k = 0; k < f.data.size() / 2; ++k) p[k] = static_cast<uint16_t>((seed = seed * 1664525u + 1013904223u) >> 16 & maxv);
        } else {
            for (auto& b : f.data) b = static_cast<uint8_t>((seed = seed * 1664525u + 1013904223u) >> 24);
        }
        for (const ColorInfo ci : {ColorInfo{ColorMatrix::Bt709, ColorRange::Limited}, ColorInfo{ColorMatrix::Bt2020, ColorRange::Full}})
            for (const PixelType t : {PixelType::F32, PixelType::F16, PixelType::U16, PixelType::U8}) {
                const PassImage one = YuvToRgb(f, ci, t, 1);
                for (const int threads : {2, 3, 8, 64, 0}) {
                    INFO(ToString(lay.fmt) << " " << int(lay.depth) << " bits " << lay.w << "x" << lay.h << " " << ToString(ci.matrix) << " threads " << threads);
                    CHECK(YuvToRgb(f, ci, t, threads).data == one.data);
                }
            }
    }
}

// A frame without its data is refused on the caller's thread, once, before any band starts (TASK-0077; before TASK-0080 an exception in a
// band ended the process with std::terminate - now ForEachBand hands it to the caller too, tested below).
TEST_CASE("YuvToRgb and YuvToRgba16f refuse a frame without data before converting in bands", "[convert][color][hdr][regression]") {
    const ColorInfo ci{ColorMatrix::Bt709, ColorRange::Limited};
    CpuFrame tall;
    tall.desc = FrameDesc{4, 300, PixelFormat::Yuv420p16, 10};  // >= 256 rows: the automatic count takes several threads too
    tall.data.resize(16);                                        // short, not empty
    for (const int threads : {4, 0}) {
        INFO("threads " << threads);
        CHECK_THROWS(YuvToRgb(tall, ci, PixelType::F16, threads));
        CHECK_THROWS(YuvToRgba16f(tall, ci, threads));
    }
}

// TASK-0080: the bands cover [0, h) once, and an exception in any band - the caller's own or a worker's - reaches the caller after every
// band has finished (a failed allocation of the HDR rows' buffers must not end the process).
TEST_CASE("ForEachBand covers the rows once and hands a band's exception to the caller after the join", "[convert][color][hdr]") {
    for (const int threads : {1, 3, 4, 8}) {
        INFO("threads " << threads);
        std::vector<int> seen(401, 0);
        std::mutex m;
        detail::ForEachBand(401, threads, [&](uint32_t y0, uint32_t y1) {
            const std::lock_guard<std::mutex> lock(m);
            for (uint32_t y = y0; y < y1; ++y) ++seen[y];
        });
        CHECK(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }));
    }
    for (const uint32_t bad : {0u, 399u}) {  // the band of the caller's thread, the last worker's
        INFO("throwing row " << bad);
        std::atomic<int> finished{0};
        const auto rows = [&](uint32_t y0, uint32_t y1) {
            if (bad >= y0 && bad < y1) throw std::runtime_error("band");
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            ++finished;
        };
        bool thrown = false;
        try {
            detail::ForEachBand(400, 4, rows);
        } catch (const std::runtime_error& e) {
            thrown = std::string(e.what()) == "band";
        }
        CHECK(thrown);
        CHECK(finished == 3);  // the other bands ran to their end before the throw reached the caller
    }
}

// TASK-0080 (TC-1, guard of the SDR path): YuvToRgb of 10-bit 4:2:0 and 4:4:4 frames is frozen - the HDR->SDR branch of ForEachRgbOf
// (ColorInfo::convert) must leave the plain branch bit for bit. The 8-bit 4:2:0 path is held by the reference converters above.
TEST_CASE("The SDR branch of YuvToRgb is untouched: frozen 10-bit samples", "[convert][color][hdr][regression]") {
    auto fnv = [](const std::vector<uint8_t>& bytes) {
        uint64_t h = 1469598103934665603ull;
        for (const uint8_t b : bytes) h = (h ^ b) * 1099511628211ull;
        return h;
    };
    struct Case {
        PixelFormat fmt;
        ColorInfo ci;
        PixelType type;
        uint64_t hash;
    };
    const ColorInfo l709{ColorMatrix::Bt709, ColorRange::Limited}, f601{ColorMatrix::Bt601, ColorRange::Full}, l2020{ColorMatrix::Bt2020, ColorRange::Limited};
    const Case cases[] = {
        {PixelFormat::Yuv420p16, l709, PixelType::F32, 0xc76b94cfdca6a4b2ull},  {PixelFormat::Yuv420p16, l709, PixelType::F16, 0xc9a6e8f67b4d4969ull},
        {PixelFormat::Yuv420p16, l709, PixelType::U16, 0xa99976db72db8c0cull},  {PixelFormat::Yuv420p16, l709, PixelType::U8, 0x64e667bb7f2d9351ull},
        {PixelFormat::Yuv420p16, f601, PixelType::F32, 0x88f311b61c8e95f9ull},  {PixelFormat::Yuv420p16, l2020, PixelType::F32, 0x4d24493ad006ad8bull},
        {PixelFormat::Yuv444p16, l709, PixelType::F32, 0x6537dc22561faa0eull},  {PixelFormat::Yuv444p16, l2020, PixelType::F16, 0x85d500dc73567988ull},
    };
    for (const Case& c : cases) {
        CpuFrame f;
        f.Allocate(FrameDesc{22, 37, c.fmt, 10});
        uint32_t seed = 2026;
        auto* p = reinterpret_cast<uint16_t*>(f.data.data());
        for (size_t k = 0; k < f.data.size() / 2; ++k) p[k] = static_cast<uint16_t>((seed = seed * 1664525u + 1013904223u) >> 16 & 1023u);
        INFO(ToString(c.fmt) << " " << ToString(c.ci.matrix) << " " << ToString(c.type));
        CHECK(fnv(YuvToRgb(f, c.ci, c.type).data) == c.hash);
        if (c.type == PixelType::F16) {
            const PassImage a = YuvToRgba16f(f, c.ci);
            std::vector<uint8_t> rgb;
            for (size_t i = 0; i < a.data.size() / 8; ++i) rgb.insert(rgb.end(), a.data.begin() + i * 8, a.data.begin() + i * 8 + 6);
            CHECK(fnv(rgb) == c.hash);
        }
    }
}
