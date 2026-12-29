#include "FileDownloader2.h"

class MainForm final : public IProgress, public std::enable_shared_from_this<MainForm> {
    ProgressBar bar_;

public:
    void DoProgress(float value) override { bar_.setValue(value); }

    bool Button1_Click() {
        FileDownloader downloader("photo.jpg", 4);
        auto log = std::make_shared<ConsoleNotifier>();
        downloader.setProgress(log);
        downloader.setProgress(shared_from_this()); // 第二次设置会替换日志接收者
        downloader.download();
        return log->calls == 0 && bar_.values == std::vector<float>{0.25f, 0.5f, 0.75f, 1.0f};
    }
};

int main() {
    auto form = std::make_shared<MainForm>();
    return form->Button1_Click() ? 0 : 1;
}
