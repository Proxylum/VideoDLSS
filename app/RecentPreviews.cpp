#include "RecentPreviews.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFileInfo>
#include <QMetaObject>
#include <QPainter>
#include <QStandardPaths>
#include <cmath>
#include <filesystem>

#include "convert/ColorConvert.h"
#include "convert/ColorPlan.h"
#include "io/NvdecSupport.h"
#include "io/VideoDecoder.h"
#include "passes/PassImage.h"
#include "util/Log.h"

namespace dlssvid {

namespace {

QString g_cacheDir;

std::filesystem::path FsPath(const QString& p) { return std::filesystem::path(p.toStdWString()); }

QString FpsText(const Rational& r) {
    const double v = r.ToDouble();
    if (v <= 0.0) return "?";
    if (std::abs(v - std::round(v)) < 1e-3) return QString::number(static_cast<int>(std::lround(v)));
    return QString::number(v, 'f', 2);
}

// as shown: an anamorphic video stretched to square pixels (TASK-0073)
QString SizeLine(const VideoStreamInfo& i) {
    const auto [w, h] = i.sar.DisplaySize(i.width, i.height);
    return QString("%1×%2 %3 fps").arg(w).arg(h).arg(FpsText(i.frameRate));
}

bool Probe(const QString& file, VideoStreamInfo& out) {
    if (file.isEmpty()) return false;
    try {
        VideoDecoder::Options options = VideoDecoder::Probe();
        options.colorProbe = false;  // TASK-0078: a size and a rate for the list; no first frame to read for the colour
        VideoDecoder dec(FsPath(file), options);
        out = dec.Info();
        return out.width > 0 && out.height > 0;
    } catch (const std::exception& e) {
        Log()->debug("recent preview: cannot probe '{}': {}", file.toStdString(), e.what());
        return false;
    }
}

// TASK-0083 (HDR step TC-3): how the shown file is read - a probe with its look at the first frame where the tags hint at HDR
// (VideoDecoder::Probe(): the look cached per file, FirstLookCached), so a thumbnail classifies the file as info and the viewport do;
// nullopt when it cannot be opened
std::optional<ColorPlan> ProbeColour(const QString& file) {
    if (file.isEmpty()) return std::nullopt;
    try {
        const VideoDecoder dec(FsPath(file), VideoDecoder::Probe());
        return ResolveColor(dec.Info());
    } catch (const std::exception& e) {
        Log()->debug("recent preview: cannot probe the colour of '{}': {}", file.toStdString(), e.what());
        return std::nullopt;
    }
}

// TASK-0083 (TC-3, tc-plan D28): the reading in the thumbnail's cache key - the guides' token (g.pq.sdr1, g.hlg.sdr1, g.2020, g.log), a
// stopped source's stop ("stop.other gamut", "stop.layers differ" ...: their reading changed too - P3 by its tag's matrix since TC-2,
// mixed signalling by its first frame since TC-3); none on the legacy path, whose key stays "v3"
QString KeyToken(const ColorPlan& plan) {
    if (plan.legacy) return {};
    if (!plan.GuideToken().empty()) return QString::fromStdString(plan.GuideToken());
    const std::string_view stop = ToString(plan.process);
    return "stop." + QString::fromUtf8(stop.data(), static_cast<qsizetype>(stop.size()));
}

// The first frame that is not a black lead-in (at most a dozen decoded), as an 8-bit RGB QImage read with `color` - as shown (an
// anamorphic video stretched to square pixels, TASK-0073).
QImage FirstFrame(const QString& file, const ColorInfo& color, bool* transient) {
    QImage last;
    PixelAspect sar;
    try {
        VideoDecoder::Options options;
        // TASK-0078; TC-3: no look at the first frame here - the frames are read with the colour of Make's probe (its plan's
        // Thumbnail()), so the cache key and the picture come of one reading and the file is looked at once
        options.colorProbe = false;
        VideoDecoder dec(FsPath(file), options);  // CPU decode: one frame, any GPU stays free for the pipeline (AV1: NVDEC, the only decoder - TASK-0076)
        sar = dec.Info().sar;
        CpuFrame f;
        for (int i = 0; i < 12 && dec.NextFrame(f); ++i) {
            const PassImage rgb = YuvToRgb(f, color, PixelType::U8);
            if (rgb.width == 0 || rgb.ChannelCount() != 3) break;
            last = QImage(rgb.data.data(), static_cast<int>(rgb.width), static_cast<int>(rgb.height), static_cast<qsizetype>(rgb.RowBytes()),
                          QImage::Format_RGB888)
                       .copy();
            // mean luma of a coarse grid: skip fades from black
            double sum = 0.0;
            int n = 0;
            for (int y = 0; y < last.height(); y += std::max(1, last.height() / 16))
                for (int x = 0; x < last.width(); x += std::max(1, last.width() / 16)) {
                    sum += qGray(last.pixel(x, y));
                    ++n;
                }
            if (n > 0 && sum / n > 16.0) break;
        }
    } catch (const DecodeUnavailable& e) {  // TASK-0076: NVDEC not started now is no verdict - made again later (forgetRetries)
        if (transient) *transient = e.support.Transient() && last.isNull();
        Log()->debug("recent preview: cannot decode '{}': {}", file.toStdString(), e.what());
    } catch (const std::exception& e) {
        Log()->debug("recent preview: cannot decode '{}': {}", file.toStdString(), e.what());
    }
    if (!last.isNull() && !sar.Square()) {
        const auto [w, h] = sar.DisplaySize(static_cast<uint32_t>(last.width()), static_cast<uint32_t>(last.height()));
        last = last.scaled(static_cast<int>(w), static_cast<int>(h), Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    }
    return last;
}

// object-fit: cover — scaled to fill w×h, the overflow cropped around the centre.
QImage Cover(const QImage& src, int w, int h) {
    const QImage scaled = src.scaled(w, h, Qt::KeepAspectRatioByExpanding, Qt::SmoothTransformation);
    const int x = std::max(0, (scaled.width() - w) / 2), y = std::max(0, (scaled.height() - h) / 2);
    return scaled.copy(x, y, w, h);
}

QString Stamp(const QString& file) {
    const QFileInfo fi(file);
    return file + "|" + QString::number(fi.size()) + "|" + QString::number(fi.lastModified().toMSecsSinceEpoch());
}

}  // namespace

RecentPreviews::RecentPreviews(QObject* parent) : QObject(parent) { pool_.setMaxThreadCount(1); }

RecentPreviews::~RecentPreviews() { pool_.waitForDone(); }

QString RecentPreviews::CacheDir() {
    if (!g_cacheDir.isEmpty()) return g_cacheDir;
    return QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + "/recent-previews";
}

void RecentPreviews::SetCacheDir(const QString& dir) { g_cacheDir = dir; }

QString RecentPreviews::CacheFile(const QString& video, const QString& result, const QString& token) {
    // "v2": the frames as shown (TASK-0072) - a thumbnail made of a turned source's stored frame, and its «1920×1080», are not reused;
    // "v3": an anamorphic video as shown too (TASK-0073); TC-3: the shown file's colour token after the stamps (KeyToken) - a thumbnail
    // of an HDR, wide-gamut, log or stopped source made before its reading changed is not reused; an SDR video has none, its key the
    // "v3" one byte for byte
    const QByteArray key = QCryptographicHash::hash(
        ("v3\n" + Stamp(video) + "\n" + (result.isEmpty() ? QString() : Stamp(result)) + (token.isEmpty() ? QString() : "\n" + token)).toUtf8(),
        QCryptographicHash::Sha1);
    return CacheDir() + "/" + QString::fromLatin1(key.toHex()) + ".png";
}

RecentPreviews::Preview RecentPreviews::Make(const QString& video, const QString& result) {
    // TASK-0083 (TC-3): one probe of the shown file (the result when there is one) - its token keys the cache, its Thumbnail() reads the
    // frame. A file it cannot open neither reads nor writes the cache: with no token it would take the "v3" PNG of another reading.
    const QString shown = result.isEmpty() ? video : result;
    const std::optional<ColorPlan> plan = ProbeColour(shown);
    const QString file = plan ? CacheFile(video, result, KeyToken(*plan)) : QString();
    Preview p;
    if (QImage cached; plan && cached.load(file)) {
        p.image = cached;
        p.meta = cached.text("meta");
        return p;
    }
    VideoStreamInfo src, res;
    if (Probe(video, src)) p.meta = SizeLine(src);
    if (Probe(result, res)) p.meta += (p.meta.isEmpty() ? "" : " → ") + SizeLine(res);
    if (!plan) return p;  // no image and no retry: the probe starts no NVDEC (VideoDecoder::Probe), its failure is no transient one
    const QImage frame = FirstFrame(shown, plan->Thumbnail(), &p.retry);
    if (!frame.isNull()) p.image = Cover(frame, kWidth * kScale, kHeight * kScale);
    if (!p.image.isNull()) {  // the cache holds decoded previews only: an unreadable file is retried next time
        QDir().mkpath(CacheDir());
        QImage out = p.image;
        out.setText("meta", p.meta);
        out.save(file, "PNG");
    }
    return p;
}

void RecentPreviews::forgetRetries() {
    for (const QString& key : std::as_const(retry_)) ready_.remove(key);
    retry_.clear();
}

std::optional<RecentPreviews::Preview> RecentPreviews::get(const QString& video, const QString& result) {
    const QString key = video + "\n" + result;
    if (const auto it = ready_.constFind(key); it != ready_.constEnd()) return *it;
    if (!pending_.contains(key)) {
        pending_.insert(key);
        pool_.start([this, video, result, key] {
            Preview p = Make(video, result);
            // delivered on this object's thread; dropped if the object is gone by then
            QMetaObject::invokeMethod(
                this,
                [this, key, video, p = std::move(p)]() mutable {
                    if (p.retry) retry_.insert(key);
                    ready_.insert(key, std::move(p));
                    pending_.remove(key);
                    emit previewReady(video);
                },
                Qt::QueuedConnection);
        });
    }
    return std::nullopt;
}

}  // namespace dlssvid
