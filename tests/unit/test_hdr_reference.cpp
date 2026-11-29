// TASK-0082 (HDR step TC-2): the tests' own BT.2100 reference (tests/integration/HdrReference.h) against the absolute numbers of
// Output/hdr-design/tc-plan.md §6 (recomputed in double by Output/hdr-design/tc-checks/) - the inputs and anchors the HDR -> SDR tests
// build their clips from must be right before those tests can say anything about the product.
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "HdrReference.h"

using namespace dlssvid::test;

TEST_CASE("The tests' BT.2100 reference hits the plan's PQ codes 450 509 573 723 855 940 and HLG codes 721 and 502", "[unit][hdr][reference]") {
    struct Row {
        double nits, signal, code;
        int written;
    };
    // §6: nits -> E' -> the 10-bit narrow-range code, unrounded and written
    for (const Row r : {Row{50, 0.440282, 449.69, 450}, Row{100, 0.508078, 509.08, 509}, Row{203, 0.580689, 572.68, 573},
                        Row{1000, 0.751827, 722.60, 723}, Row{4000, 0.902572, 854.65, 855}, Row{10000, 1.0, 940.0, 940}}) {
        INFO(r.nits << " nits");
        CHECK(std::fabs(hdrref::PqSignalOfNits(r.nits) - r.signal) < 1e-6);
        CHECK(std::fabs(hdrref::CodeOfSignal(hdrref::PqSignalOfNits(r.nits)) - r.code) < 0.01);
        CHECK(hdrref::PqCode(r.nits) == r.written);
        CHECK(std::fabs(hdrref::NitsOfPqSignal(hdrref::PqSignalOfNits(r.nits)) / r.nits - 1.0) < 1e-9);  // the EOTF undoes its inverse
    }
    CHECK(std::fabs(hdrref::NitsOfPqCode(573) - 203.70) < 0.01);  // the code of 203 nits is 203.70 nits written
    CHECK(hdrref::PqCode(0) == 64);
    CHECK(hdrref::PqCode(10000, 12) == 3760);
    CHECK(std::fabs(hdrref::NitsOfPqCode(2292, 12) - hdrref::NitsOfPqCode(573)) < 1e-9);  // §6: 12-bit 2292 is the level of 10-bit 573
    CHECK(hdrref::PqCode(10000, 10, true) == 1023);
    CHECK(hdrref::PqCode(10000, 8) == 235);

    // HLG: the signal's code; the grey's light through the OOTF of a 1000-nit display (γ 1.2) and with γ 1.0
    CHECK(hdrref::HlgCode(0.75) == 721);
    CHECK(hdrref::HlgCode(0.5) == 502);
    CHECK(std::fabs(hdrref::HlgC() - 0.55991073) < 1e-8);
    CHECK(std::fabs(hdrref::HlgGamma(1000) - 1.2) < 1e-12);
    CHECK(std::fabs(hdrref::HlgGreyNits(hdrref::SignalOfCode(721)) - 203.15) < 0.01);
    CHECK(std::fabs(hdrref::HlgGreyNits(hdrref::SignalOfCode(502)) - 50.70) < 0.01);
    CHECK(std::fabs(hdrref::HlgGreyNits(0.75, 1000, 1.0) - 264.96) < 0.01);
    CHECK(std::fabs(hdrref::HlgGreyNits(1.0) - 1000.0) < 0.005);  // 1000.00: the signal's top is the display's peak (a, b, c rounded)
    CHECK(std::fabs(hdrref::HlgSignalOfGreyNits(hdrref::HlgGreyNits(0.75)) - 0.75) < 1e-9);
    CHECK(std::fabs(hdrref::HlgSignalOfScene(1.0 / 12.0) - 0.5) < 1e-12);  // the two pieces of the OETF meet at 1/12
    CHECK(std::fabs(hdrref::SceneOfHlgSignal(hdrref::HlgSignalOfScene(0.3)) - 0.3) < 1e-12);

    // neutral chroma, both ranges; a code's signal back
    CHECK(hdrref::Code(hdrref::ChromaCodeOfSignal(0.0)) == 512);
    CHECK(hdrref::Code(hdrref::ChromaCodeOfSignal(0.0, 8)) == 128);
    CHECK(hdrref::Code(hdrref::ChromaCodeOfSignal(0.0, 12, true)) == 2048);
    CHECK(hdrref::Code(hdrref::ChromaCodeOfSignal(0.5)) == 960);
    CHECK(hdrref::Code(hdrref::ChromaCodeOfSignal(-0.5)) == 64);
    CHECK(std::fabs(hdrref::SignalOfCode(940) - 1.0) < 1e-12);
    CHECK(std::fabs(hdrref::SignalOfCode(1023, 10, true) - 1.0) < 1e-12);
}
