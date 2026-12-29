#include "FileDownloader3.h"

class MainForm final : public IProgress, public std::enable_shared_from_this<MainForm> {
    ProgressBar bar_;

public:
    void DoProgress(float value) override { bar_.setValue(value); }

    bool Button1_Click() {
        FileDownloader downloader("photo.jpg", 2);
        auto log = std::make_shared<ConsoleNotifier>();
        downloader.addIProgress(log);
        downloader.addIProgress(shared_from_this());
        downloader.download();
        downloader.removeIProgress(log);
        downloader.download(); // 第二次下载只更新界面
        return log->calls == 2 && bar_.values == std::vector<float>{0.5f, 1.0f, 0.5f, 1.0f};
    }
};

int main() {
    auto form = std::make_shared<MainForm>();
    return form->Button1_Click() ? 0 : 1;
}
