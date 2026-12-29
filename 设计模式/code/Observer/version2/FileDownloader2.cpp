#include "FileDownloader2.h"

int main() {
    FileDownloader downloader("sample.bin", 2);
    downloader.download(); // 未设置观察者也可下载
    auto log = std::make_shared<ConsoleNotifier>();
    downloader.setProgress(log);
    downloader.download();
    return log->calls == 2 ? 0 : 1;
}
