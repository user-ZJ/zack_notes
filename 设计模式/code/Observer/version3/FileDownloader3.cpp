#include "FileDownloader3.h"

int main() {
    FileDownloader downloader("sample.bin", 2);
    auto log = std::make_shared<ConsoleNotifier>();
    std::weak_ptr<ConsoleNotifier> probe = log;
    downloader.addIProgress(log);
    log.reset(); // 下载器仍持有日志接收者
    downloader.download();

    auto surviving = probe.lock();
    if (!surviving || surviving->calls != 2) return 1;
    downloader.removeIProgress(surviving);
    surviving.reset();
    return probe.expired() ? 0 : 1;
}
