#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "io/SourceColor.h"
#include "passes/Manifest.h"
#include "pipeline/Frame.h"

namespace dlssvid::test {

// TASK-0078: the HDR records a test clip's video stream carries (its coded side data: MP4 / MOV mdcv, clli, amve, dvcC / dvvC; Matroska's
// MasteringMetadata, MaxCLL / MaxFALL and its Dolby Vision mapping)
struct ClipHdr {
    std::optional<Mdcv> mastering;
    std::optional<Cll> light;
    std::optional<Amve> ambient;
    std::optional<DoviConf> dovi;
};

std::filesystem::path TempDir();  // per-run scratch directory under the build tree

// Deterministic synthetic frame: gradients + moving block, distinct per index.
CpuFrame SyntheticFrame(int64_t index, uint32_t width, uint32_t height);
// The same picture in another layout (8-bit 4:2:2 / 4:4:4 with the chroma replicated, 10 / 12 / 16-bit with the
// 8-bit samples scaled up by the depth difference plus a per-pixel ramp in the low bits so that every bit matters).
CpuFrame SyntheticFrame(int64_t index, const FrameDesc& desc);

struct ClipSpec {
    uint32_t width = 320;
    uint32_t height = 180;
    int frames = 24;
    int fpsNum = 24;
    int fpsDen = 1;
    bool audio = false;  // add a pcm_s16le sine tone track
    std::string codec = "ffv1";
    // Encoder input layout. "yuv420p" takes the frames as they are; "p010le" and "yuv444p16le" take 8-bit frames and
    // put their samples into the top bits of 16-bit words (sources NVDEC does not decode into NV12); "yuv420p10le",
    // "yuv422p10le", "yuv444p10le", "yuv444p12le" and the 8-bit "yuv422p" / "yuv444p" take frames of exactly that
    // layout (SyntheticFrame(index, desc) or WriteClipWith) and write them as they are — ffv1 and prores_ks keep them.
    std::string pixFmt = "yuv420p";
    int gop = 0;  // keyframe interval of the encoder (0 = its default: 12 for ffv1); 1 = intra only (TASK-0040)
    int bframes = -1;  // TASK-0076: the encoder's B-frames between references (max_b_frames); -1 = its default
    // The pts of frame i in 1/fps units (empty: i). A gap makes a variable-frame-rate clip (PR-10: the preview refuses to seek into it).
    std::function<int64_t(int64_t)> pts;
    // TASK-0072: how players show the clip - a display matrix on the video stream (av_display_rotation_set clockwise, then
    // av_display_matrix_flip left-right: FFmpeg's command line applies exactly this orientation), the frames written as they are (stored)
    DisplayOrientation orientation;
    std::string rotateTag;  // non-empty: the stream's old 'rotate' tag (degrees clockwise), written as well as any matrix
    // TASK-0073: the pixels' proportions, where they are said: "all" - the codec (FFV1 then at level 3: its slices carry it), the stream
    // (MKV DisplayWidth, MP4 / MOV pasp, AVI vprp) and the frames; "container" - the stream only; "codec" - the codec and the frames only
    // (with a container without the field - `format` "m4v", a raw MPEG-4 stream - the bitstream alone says it)
    PixelAspect sar;
    std::string sarIn = "all";
    // The muxer by name (empty: by the file's extension - FFmpeg takes its MP4 'ipod' muxer for .m4v, not the raw one)
    std::string format;
    // Non-square: the container says these pixels while the codec keeps `sar` (an MKV DisplayWidth correcting a stream's VUI) - the
    // codec parameters' SAR is cleared before the header (the muxer refuses two non-zero ones that differ)
    PixelAspect containerSar;
    // TASK-0078: colour. `color` - the encoder's (its context: the bitstream where the codec writes one - an NVENC VUI - and the frames'
    // unless `frameColor` says otherwise: a ProRes frame header); `containerColor` - the stream's parameters the muxer writes (MP4 / MOV
    // colr, Matroska Colour), the encoder's when not set; `frameColor(i)` - frame i's tags (prores_ks writes them into its header)
    RawTags color;
    std::optional<RawTags> containerColor;
    std::function<RawTags(int64_t)> frameColor;
    ClipHdr hdr;
    // the muxer's strictness (FF_COMPLIANCE_*; INT32_MIN: its default) - an MP4's Dolby Vision record needs «unofficial»
    int strict = INT32_MIN;
    // video packet i's bytes written anew (an SEI put into an HEVC access unit) and its side data (AV_PKT_DATA_* type, bytes)
    std::function<std::string(int64_t, const std::string&)> videoPacket;
    std::function<std::vector<std::pair<int, std::string>>(int64_t)> videoPacketSideData;
    // the video stream's extradata written anew before the header (an HEVC encoder's Annex B parameter sets: SEI added to them reach
    // the MP4 / MKV hvcC as its own array)
    std::function<std::string(const std::string&)> extradata;
};
// The CpuFrame layout `WriteClip` feeds the encoder for a ClipSpec::pixFmt.
FrameDesc FrameDescFor(const ClipSpec& spec);

// Writes a lossless (ffv1 + optional pcm audio) clip with SyntheticFrame(i) as frame i (in the layout of spec.pixFmt).
std::filesystem::path WriteClip(const std::filesystem::path& path, const ClipSpec& spec);
// Same with caller-supplied frames (the layout FrameDescFor(spec) expects; 8-bit 4:2:0 for p010le / yuv444p16le).
std::filesystem::path WriteClipWith(const std::filesystem::path& path, const ClipSpec& spec, const std::function<CpuFrame(int64_t)>& frame);

// Decodes every frame of a file in software into memory - with the product's VideoDecoder: a clip shown turned comes turned (TASK-0072).
std::vector<CpuFrame> DecodeAll(const std::filesystem::path& path);

struct StreamSummary {
    int videoStreams = 0;
    int audioStreams = 0;
    std::string audioCodec;
    int64_t audioPackets = 0;
    int64_t audioSamples = 0;  // sum of packet durations in samples, 0 if unknown
    std::string videoCodec;
    std::string pixelFormat;  // the video stream's pixel format name
    int profile = -1;         // the video stream's profile (codec-specific; HEVC: 1 Main, 2 Main 10, 4 Rext)
    int colorRange = 0, colorSpace = 2, colorPrimaries = 2, colorTrc = 2;  // AVCOL_* tags of the video stream
    // TASK-0073: the video stream's size and pixels' proportions - the container's (stream), the codec parameters', and the one players take
    // (av_guess_sample_aspect_ratio: the container's, else the codec's)
    uint32_t width = 0, height = 0;
    PixelAspect streamSar, codecSar, sar;
    std::string comment;  // the container's `comment` tag (the settings note, PR-11)
    // TASK-0078: the video stream's tags as the demuxer read them (before avformat_find_stream_info: colr, Matroska Colour), its HDR
    // records and Dolby Vision record (coded side data)
    RawTags container;
    HdrStatic hdr;
    std::optional<DoviConf> dovi;
};
StreamSummary Summarize(const std::filesystem::path& path);

// TASK-0078: the colour tags of the first `maxFrames` frames of a file, decoded in software by libavcodec itself (a ProRes frame header,
// what an HEVC SEI makes of the transfer) - not by the product's decoder. Throws for a codec without a software decoder (AV1).
// `bitstreamOnly` (TASK-0079): the decoder opened without the stream's tags - libavcodec fills a frame's unspecified tags from its
// context (decode.c), so only then does an empty ProRes frame header read as unspecified.
std::vector<RawTags> FrameColors(const std::filesystem::path& path, int maxFrames = 1, bool bitstreamOnly = false);
// An HDR10+ record (AVDynamicHDRPlus: one window, application version 1, 400 cd/m2 targeted) as a packet's side data
// (AV_PKT_DATA_DYNAMIC_HDR10_PLUS): matroskaenc writes it as a BlockAdditional (ITU-T T.35), matroskadec reads it back.
std::string Hdr10PlusSideData();
// HEVC: an Annex B prefix SEI NAL unit (type 39) with one payload, and an access unit with a NAL unit put before its first slice
std::string HevcPrefixSei(int payloadType, const std::string& payload);
std::string AlternativeTransferSei(int trc);  // SEI 147: preferred_transfer_characteristics (18: HLG under a VUI of 14)
std::string WithNalBeforeSlice(const std::string& accessUnit, const std::string& nal);
// H.264 (TASK-0079): an Annex B SEI NAL unit (type 6) with one payload, its alternative transfer SEI, and an access unit with a NAL unit
// put before its first slice (types 1-5)
std::string H264Sei(int payloadType, const std::string& payload);
std::string H264AlternativeTransferSei(int trc);
std::string WithNalBeforeH264Slice(const std::string& accessUnit, const std::string& nal);
// The bytes of `a` then `b` (two raw elementary streams joined)
std::filesystem::path ConcatFiles(const std::filesystem::path& a, const std::filesystem::path& b, const std::filesystem::path& out);

// FFmpeg's log while it lives (still written to stderr as before): what an encoder said when it refused. One at a time.
class FfmpegLogCapture {
public:
    FfmpegLogCapture();
    ~FfmpegLogCapture();
    FfmpegLogCapture(const FfmpegLogCapture&) = delete;
    FfmpegLogCapture& operator=(const FfmpegLogCapture&) = delete;
    std::string Text() const;

private:
    std::string text_;
};
// NVENC saying this GPU lacks the encoder, its depth or 4:4:4: «Codec not supported», «10 bit encode not supported», «YUV444P not
// supported» (libavcodec/nvenc.c).
// Nothing else: «No capable devices found» (also a session not opened now), «unsupported param», an invalid spec, a test's own
// error are failures.
bool SaysUnsupported(const std::string& text);
// WriteClip; nullopt (`why` says what the encoder said) when the encoder refuses the spec as not supported here (a GPU tests skip). Any
// other failure throws: a test fails on it rather than skipping (a broken spec or a regression is not «unsupported»).
std::optional<std::filesystem::path> WriteClipIfSupported(const std::filesystem::path& path, const ClipSpec& spec, std::string* why = nullptr);

// TASK-0076: AV1 streams NVENC does not write, made of ones it does (an IVF file holds a temporal unit per frame):
// `a` then `b` one after the other in one IVF file (b's timestamps going on from a's); `partB` may write b's units anew
std::filesystem::path ConcatIvf(const std::filesystem::path& a, const std::filesystem::path& b, const std::filesystem::path& out,
                                const std::function<std::string(const std::string&)>& partB = {});
// an IVF file `copies` times one after the other, the timestamps going on; `each(index, unit)` writes each unit anew
std::filesystem::path RepeatIvf(const std::filesystem::path& src, int copies, const std::filesystem::path& out,
                                const std::function<std::string(int, const std::string&)>& each);
// a temporal unit whose sequence headers (8-bit 4:2:0, profile 0) say 12-bit 4:2:0 (profile 2): av1dec asks for yuv420p12 - which
// FFmpeg offers to no NVDEC - before it decodes the frames after it
std::string TwelveBitTemporalUnit(const std::string& unit);
// a temporal unit without its sequence header OBUs
std::string WithoutSequenceHeaders(const std::string& unit);
// a temporal unit whose sequence headers (av1_nvenc's: no timing info, no initial display delay) say an initial display delay - other
// bytes, the same decoder (size, depth, chroma)
std::string InitialDisplayDelayTemporalUnit(const std::string& unit);
// a temporal unit whose sequence headers say a frame `rows` rows shorter (max_frame_height_minus_1 less by it, in the same bits): an odd
// height made of av1_nvenc's even one - the frames' headers (no frame size override in them) stay valid while the 8-row block rows
// (MiRows) stay the same
std::string ShorterFrameTemporalUnit(const std::string& unit, int rows);
// the same for the width (max_frame_width_minus_1): an odd width made of av1_nvenc's even one - the 8-pixel block columns (MiCols) the same
std::string NarrowerFrameTemporalUnit(const std::string& unit, int columns);
// the frame size an IVF file's header says (what the demuxer reports before any frame)
void SetIvfFrameSize(const std::filesystem::path& ivf, uint16_t width, uint16_t height);

// ---- TASK-0082 (HDR step TC-2): HDR clips of exact codes and what a test reads back (the reference light: HdrReference.h) ----

RawTags Tags(int m, int p, int t, int range = 1);  // matrix, primaries, transfer (AVCOL_* values); range 1 (limited) unless said
// The mastering display of an HDR10 master: BT.2020 primaries, D65, 0.0001 .. maxNits cd/m2 - in MP4 / MOV's units (1/50000, 1/10000):
// exact through mdcv (Matroska stores floats: compare its read-back within their rounding)
Mdcv Mastering(int maxNits);
Mdcv Mastering1000();  // Mastering(1000)
// TB-2's clips (TASK-0079): 64x48, `frames` frames - the smallest a stage takes; FFV1 10-bit 4:2:0 unless said
ClipSpec Small(const char* codec = "ffv1", const char* pixFmt = "yuv420p10le", int frames = 4);
// PQ in FFV1: Small() tagged `tags` (BT.2020 PQ by default) with `hdr` - the spec, and that clip of SyntheticFrame written to dir / name
ClipSpec PqFfv1Spec(const ClipHdr& hdr = {}, RawTags tags = Tags(9, 9, 16));
std::filesystem::path PqFfv1(const std::filesystem::path& dir, const char* name, ClipHdr hdr = {}, RawTags tags = Tags(9, 9, 16));
// HLG the camera's way: ProRes 4:2:2 10-bit whose colr says 9/9/14 (BT.2020 SDR) and whose frame headers say 9/9/18, with mastering 1000,
// a light level and amve - the spec, and that clip of SyntheticFrame written to dir / name (a MOV)
ClipSpec HlgProResSpec();
std::filesystem::path HlgProRes(const std::filesystem::path& dir, const char* name);

// Exact Y'/Cb/Cr codes, in the frame's bit depth (0 .. 2^depth - 1; 10-bit narrow-range grey: Cb = Cr = 512)
struct YuvCodes {
    int y = 0, cb = 0, cr = 0;
    bool operator==(const YuvCodes&) const = default;
};
// "573/512/512": what a failed check prints
inline std::ostream& operator<<(std::ostream& os, const YuvCodes& c) { return os << c.y << '/' << c.cb << '/' << c.cr; }
// A rectangle of other codes over a flat frame: luma pixels [x, x + width) x [y, y + height), and the chroma samples that cover them. Its
// sides must be multiples of the chroma subsampling (2 across in 4:2:0 / 4:2:2, 2 down in 4:2:0): the chroma then covers the patch exactly.
struct CodePatch {
    uint32_t x = 0, y = 0, width = 0, height = 0;
    YuvCodes codes;
};
// A frame of one code with patches of others (a later patch over an earlier one)
struct FlatPicture {
    YuvCodes fill;
    std::vector<CodePatch> patches;
};
// That picture as frame `index` of layout `desc` (8 / 10 / 12 / 16 bits, 4:2:0 / 4:2:2 / 4:4:4). Throws for a code the depth cannot hold
// and for a patch off the frame or off the chroma grid: a test's mistake, never a picture that tests something else.
CpuFrame FlatFrame(int64_t index, const FrameDesc& desc, const FlatPicture& picture);
// A clip of it (WriteClipWith in the layout of spec.pixFmt: 8-bit frames for p010le / yuv444p16le; the spec's tags - container, encoder,
// frameColor - and HDR records as it says). FFV1 keeps every code. prores_ks is lossy: an 8x8 block of one code (luma; 8x8 chroma
// samples, 16 pixels across in 4:2:2) keeps it, a block across an edge may ring by a few codes - sample a patch inside its blocks.
std::filesystem::path WriteFlatClip(const std::filesystem::path& path, const ClipSpec& spec, const FlatPicture& picture);
// The same with frame i's own picture (a cut, a fade of codes)
std::filesystem::path WriteFlatClipWith(const std::filesystem::path& path, const ClipSpec& spec,
                                        const std::function<FlatPicture(int64_t)>& pictureOf);

// What a video holds at a pixel - decoded in software by libavcodec itself (not by the product's decoder: a result as stored, nothing
// turned or converted), frame `frame` in display order.
struct YuvSample {
    YuvCodes codes;           // Y' of pixel (x, y); Cb and Cr of the chroma sample under it
    int bitDepth = 0;         // of the decoded samples
    std::string pixelFormat;  // the decoded layout by FFmpeg's name ("yuv420p10le")
    uint32_t width = 0, height = 0;
    RawTags tags;  // the frame's colour tags (libavcodec fills what the bitstream leaves unsaid from the stream's parameters)
};
// Throws for a pixel off the frame, a frame past the end, a layout that is not Y'CbCr (RGB, palette, big-endian) and a codec without a
// software decoder (AV1).
YuvSample SampleAt(const std::filesystem::path& video, int64_t frame, uint32_t x, uint32_t y);
// The codes of pixel (x, y) of a frame in memory (DecodeAll: the product's decoder, a turned clip turned; FlatFrame)
YuvCodes CodesAt(const CpuFrame& frame, uint32_t x, uint32_t y);

// A colour pass folder (color_sr, color_nr, color_fg, ...) of flat frames whose manifest says the colour a test picks: the colorspace and
// primaries a stage reading it checks (PassColourMismatch, the encode's domain check) and the label of the source it was made from.
// Everything else is Manifest::ForPass's (no fps, no source hash) - Load / Save the manifest to say more.
struct ColourPassSpec {
    PassKind kind = PassKind::ColorSr;
    uint32_t width = 64, height = 48;
    int64_t frames = 4;
    FileFormat format = FileFormat::Exr;
    std::string colorspace = "srgb";  // "srgb" | "pq" | "hlg" | "log" ("" - unsaid, read as srgb)
    std::string primaries;            // "" (an SDR source's pass: not written) | "bt709" | "bt2020" | "smpte432"
    std::string sourceFormat;         // `source.format` ("yuv420p10+c.pq.sdr1"); "" - not written (a pass from before the labels)
    float r = 0.5f, g = 0.5f, b = 0.5f;  // every pixel
};
std::filesystem::path WriteColourPass(const std::filesystem::path& dir, const ColourPassSpec& spec);

}  // namespace dlssvid::test
