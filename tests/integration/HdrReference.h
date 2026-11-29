#pragma once

// TASK-0082 (HDR step TC-2): the tests' own BT.2100 - PQ (SMPTE ST 2084) and HLG light and their code values, in double, written from the
// standard on purpose: a test that checks the product's HDR -> SDR path (core's hdr::) does not borrow the code it checks for its inputs
// and anchors. Header-only - the unit tests (which compile no TestClips) take it as the integration tests do. Pinned to the numbers of
// Output/hdr-design/tc-plan.md §6 by tests/unit/test_hdr_reference.cpp.

#include <algorithm>
#include <cmath>

namespace dlssvid::test::hdrref {

// ---- PQ (ST 2084): absolute luminance, 0 .. 10000 cd/m2 ----
inline constexpr double kPqM1 = 2610.0 / 16384;
inline constexpr double kPqM2 = 2523.0 / 4096 * 128;
inline constexpr double kPqC1 = 3424.0 / 4096;
inline constexpr double kPqC2 = 2413.0 / 4096 * 32;
inline constexpr double kPqC3 = 2392.0 / 4096 * 32;

// The inverse EOTF: nits -> the non-linear signal E' in [0, 1] (below 0 as 0, above 10000 as 10000)
inline double PqSignalOfNits(double nits) {
    const double y = std::pow(std::clamp(nits / 10000.0, 0.0, 1.0), kPqM1);
    return std::pow((kPqC1 + kPqC2 * y) / (1.0 + kPqC3 * y), kPqM2);
}
// The EOTF: E' -> nits
inline double NitsOfPqSignal(double signal) {
    const double p = std::pow(std::clamp(signal, 0.0, 1.0), 1.0 / kPqM2);
    return 10000.0 * std::pow(std::max(p - kPqC1, 0.0) / (kPqC2 - kPqC3 * p), 1.0 / kPqM1);
}

// ---- HLG (ARIB STD-B67): relative scene light E in [0, 1], a display of peak Lw by the OOTF ----
inline constexpr double kHlgA = 0.17883277;
inline constexpr double kHlgB = 1.0 - 4.0 * kHlgA;
inline double HlgC() { return 0.5 - kHlgA * std::log(4.0 * kHlgA); }  // 0.55991073

// The OETF: scene light E -> the signal E'
inline double HlgSignalOfScene(double e) {
    e = std::clamp(e, 0.0, 1.0);
    return e <= 1.0 / 12.0 ? std::sqrt(3.0 * e) : kHlgA * std::log(12.0 * e - kHlgB) + HlgC();
}
// The inverse OETF: E' -> E
inline double SceneOfHlgSignal(double signal) {
    signal = std::clamp(signal, 0.0, 1.0);
    return signal <= 0.5 ? signal * signal / 3.0 : (std::exp((signal - HlgC()) / kHlgA) + kHlgB) / 12.0;
}
// The system gamma of a display of peak `peakNits` (1.2 at 1000 cd/m2; BT.2100 note 5f: 400 .. 2000)
inline double HlgGamma(double peakNits) { return 1.2 + 0.42 * std::log10(peakNits / 1000.0); }
// The OOTF of a grey (R = G = B: the scene luminance Ys is E): the display's nits Lw * E^gamma (black level 0)
inline double HlgGreyNits(double signal, double peakNits = 1000.0, double gamma = 0.0) {
    return peakNits * std::pow(SceneOfHlgSignal(signal), gamma > 0.0 ? gamma : HlgGamma(peakNits));
}
// Its inverse: the signal of a grey shown at `nits`
inline double HlgSignalOfGreyNits(double nits, double peakNits = 1000.0) {
    return HlgSignalOfScene(std::pow(std::clamp(nits / peakNits, 0.0, 1.0), 1.0 / HlgGamma(peakNits)));
}

// ---- code values (BT.2100 table 9): `bits` 8 .. 16; narrow range unless `full` ----
// Y' (R', G', B'): E' in [0, 1] -> (219 E' + 16) 2^(bits-8), full range (2^bits - 1) E' - not rounded
inline double CodeOfSignal(double signal, int bits = 10, bool full = false) {
    return full ? (std::ldexp(1.0, bits) - 1.0) * signal : (219.0 * signal + 16.0) * std::ldexp(1.0, bits - 8);
}
inline double SignalOfCode(double code, int bits = 10, bool full = false) {
    return full ? code / (std::ldexp(1.0, bits) - 1.0) : (code / std::ldexp(1.0, bits - 8) - 16.0) / 219.0;
}
// Cb, Cr: E' in [-0.5, 0.5] -> (224 E' + 128) 2^(bits-8), full range (2^bits - 1) E' + 2^(bits-1)
inline double ChromaCodeOfSignal(double signal, int bits = 10, bool full = false) {
    return full ? (std::ldexp(1.0, bits) - 1.0) * signal + std::ldexp(1.0, bits - 1) : (224.0 * signal + 128.0) * std::ldexp(1.0, bits - 8);
}
// The written code: the value rounded half away from zero (the standard's Round)
inline int Code(double codeValue) { return static_cast<int>(std::lround(codeValue)); }

// The codes of the anchors: the PQ code of `nits`, the nits of a PQ code; the code of an HLG signal (its grey nits: HlgGreyNits)
inline int PqCode(double nits, int bits = 10, bool full = false) { return Code(CodeOfSignal(PqSignalOfNits(nits), bits, full)); }
inline double NitsOfPqCode(double code, int bits = 10, bool full = false) { return NitsOfPqSignal(SignalOfCode(code, bits, full)); }
inline int HlgCode(double signal, int bits = 10, bool full = false) { return Code(CodeOfSignal(signal, bits, full)); }

}  // namespace dlssvid::test::hdrref
