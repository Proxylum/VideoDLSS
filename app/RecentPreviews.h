#pragma once

#include <QHash>
#include <QImage>
#include <QObject>
#include <QSet>
#include <QString>
#include <QThreadPool>
#include <optional>

namespace dlssvid {

// Previews for the start screen's recent cards (mockup «1 · Стартовый экран»): a 96×40 frame of the video and its
// «1920×800 24 fps» line — with the result's «→ 3840×1600 48 fps» and the result's frame when the result exists.
// Made once per file on a worker thread (FFmpeg on the CPU: the first frame that is not black, read as ColorPlan::Thumbnail()
// says - TASK-0083, TC-3: an HDR video as SDR BT.709 from HDR, as the guide stages read it, its class by the first look, a stopped
// one as the viewport shows it) and cached as a PNG under the cache directory, keyed by the files' paths, sizes and
// modification times and the shown file's colour reading, so the start screen never waits for a decoder and a re-encoded
// result gets a fresh preview.
class RecentPreviews : public QObject {
    Q_OBJECT
public:
    struct Preview {
        QImage image;  // kWidth×kHeight at kScale (cover-cropped); null when the video could not be decoded
        QString meta;  // «1920×800 24 fps» / «1920×800 24 fps → 3840×1600 48 fps»; empty when the file could not be opened
        bool retry = false;  // TASK-0076: no image because NVDEC did not start now (memory, the driver) - forgetRetries makes it again
    };
    static constexpr int kWidth = 96, kHeight = 40, kScale = 2;

    explicit RecentPreviews(QObject* parent = nullptr);
    ~RecentPreviews() override;

    // The preview of `video` (and `result`): from memory, else nullopt and a worker makes it — previewReady(video)
    // follows on this object's thread.
    std::optional<Preview> get(const QString& video, const QString& result = {});
    // TASK-0076: the previews without an image because NVDEC did not start (Preview::retry) are forgotten - the next get() makes them
    // again (StartPage::refresh: the page shown again or the recents changed, a project opened among them - not on every previewReady)
    void forgetRetries();
    // Makes one synchronously (the worker; tests): a probe of the shown file's colour (TC-3: the result if any, else the video), the
    // disk cache, then the decoder.
    static Preview Make(const QString& video, const QString& result = {});
    static QString CacheDir();
    static void SetCacheDir(const QString& dir);  // tests: away from the user's cache
    // Where Make() keeps the PNG. `token` (TASK-0083, TC-3): the shown file's colour reading - its guide token (g.pq.sdr1 ...), a stopped
    // one's "stop.<kind>"; none for an SDR video on the legacy path, whose key is the "v3" one as before
    static QString CacheFile(const QString& video, const QString& result, const QString& token = {});

signals:
    void previewReady(const QString& video);

private:
    QHash<QString, Preview> ready_;
    QSet<QString> pending_;
    QSet<QString> retry_;  // TASK-0076: keys of ready_ made without an image because NVDEC did not start
    QThreadPool pool_;
};

}  // namespace dlssvid
