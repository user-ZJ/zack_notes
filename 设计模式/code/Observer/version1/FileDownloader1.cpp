#include "FileDownloader1.h"

int main() {
    ProgressBar bar;
    FileDownloader downloader("sample.bin", 2, bar);
    downloader.download();
    return bar.values == std::vector<float>{0.5f, 1.0f} ? 0 : 1;
}
