#include "FileDownloader4.h"

int main() {
    FileDownloader downloader("sample.bin", 2);
    auto log = std::make_shared<ConsoleNotifier>();
    std::weak_ptr<ConsoleNotifier> probe = log;
    downloader.addIProgress(log);
    log.reset(); // 与版本三对照，下载器不再拥有日志接收者
    if (!probe.expired()) return 1;

    auto active = std::make_shared<ConsoleNotifier>();
    downloader.addIProgress(active);
    downloader.download();
    return active->calls == 2 ? 0 : 1;
}
