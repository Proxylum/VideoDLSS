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

// The first frame that is not a black lead-in (at most a dozen decoded), as an 8-bit RGB QImage - as shown (an anamorphic video stretched
// to square pixels, TASK-0073).
QImage FirstFrame(const QString& file, bool* transient = nullptr) {
    QImage last;
    PixelAspect sar;
    try {
        VideoDecoder::Options options;
        // TASK-0078: no look at the first frame - View() of the tags alone: an HDR source's codes as they are (TE), a mixed-signalling one
        // by its codec parameters, not by its first frame as info and the viewport read it (TC-3)
        options.colorProbe = false;
        VideoDecoder dec(FsPath(file), options);  // CPU decode: one frame, any GPU stays free for the pipeline (AV1: NVDEC, the only decoder - TASK-0076)
        sar = dec.Info().sar;
        const ColorInfo color = ResolveColor(dec.Info()).View();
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

QString RecentPreviews::CacheFile(const QString& video, const QString& result) {
    // "v2": the frames as shown (TASK-0072) - a thumbnail made of a turned source's stored frame, and its «1920×1080», are not reused;
    // "v3": an anamorphic video as shown too (TASK-0073)
    const QByteArray key =
        QCryptographicHash::hash(("v3\n" + Stamp(video) + "\n" + (result.isEmpty() ? QString() : Stamp(result))).toUtf8(), QCryptographicHash::Sha1);
    return CacheDir() + "/" + QString::fromLatin1(key.toHex()) + ".png";
}

RecentPreviews::Preview RecentPreviews::Make(const QString& video, const QString& result) {
    const QString file = CacheFile(video, result);
    Preview p;
    if (QImage cached; cached.load(file)) {
        p.image = cached;
        p.meta = cached.text("meta");
        return p;
    }
    VideoStreamInfo src, res;
    if (Probe(video, src)) p.meta = SizeLine(src);
    if (Probe(result, res)) p.meta += (p.meta.isEmpty() ? "" : " → ") + SizeLine(res);
    const QImage frame = FirstFrame(result.isEmpty() ? video : result, &p.retry);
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
