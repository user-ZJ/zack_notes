#include "../DownloadDemo.h"
#include <concepts>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>

// 第五步：使用可调用对象，不要求每个观察者都继承 IProgress。
template<class Observer>
requires std::invocable<Observer&, float>
class Subject {
    std::map<std::size_t, std::shared_ptr<Observer>> observers_;
    std::size_t nextId_ = 0;

protected:
    void onProgress(float value) {
        const auto current = observers_;
        for (const auto& entry : current) std::invoke(*entry.second, value);
    }

public:
    // lambda 与 std::function 一般不能互相判等，使用订阅编号取消。
    std::size_t addIProgress(Observer observer) {
        const auto id = nextId_++;
        observers_.emplace(id, std::make_shared<Observer>(std::move(observer)));
        return id;
    }

    void removeIProgress(std::size_t id) { observers_.erase(id); }
};

template<class Observer>
class FileDownloader : public Subject<Observer> {
    DownloadDemo task_;

public:
    FileDownloader(const std::string& path, int chunks) : task_(path, chunks) {}

    void download() {
        task_.run([this](float value) { this->onProgress(value); });
    }
};

struct ProgressObserver {
    ProgressBar& bar;
    void operator()(float value) const { bar.setValue(value); }
};

int main() {
    ProgressBar bar;
    FileDownloader<ProgressObserver> single("single.bin", 2);
    single.addIProgress(ProgressObserver{bar});
    single.download();
    if (bar.values != std::vector<float>{0.5f, 1.0f}) return 1;

    // std::function 允许同一个容器保存函数对象和不同类型的 lambda。
    int calls = 0;
    FileDownloader<std::function<void(float)>> mixed("mixed.bin", 2);
    const auto barId = mixed.addIProgress(ProgressObserver{bar});
    mixed.addIProgress([&calls](float) { ++calls; });
    mixed.download();
    mixed.removeIProgress(barId);
    mixed.download();
    return calls == 4 && bar.values == std::vector<float>{0.5f, 1.0f, 0.5f, 1.0f} ? 0 : 1;
}
