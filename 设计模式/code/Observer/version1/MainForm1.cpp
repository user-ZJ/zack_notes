#include "FileDownloader1.h"

class MainForm {
public:
    ProgressBar bar;

    void Button1_Click() {
        FileDownloader downloader("photo.jpg", 4, bar);
        downloader.download();
    }
};

int main() {
    MainForm form;
    form.Button1_Click();
    return form.bar.values == std::vector<float>{0.25f, 0.5f, 0.75f, 1.0f} ? 0 : 1;
}
