#include <algorithm>
#include <iostream>
#include <memory>
#include <vector>

struct ProgressObserver {
    virtual ~ProgressObserver() = default;
    virtual void update(int percent) = 0;
};

class Subject {
    std::vector<std::weak_ptr<ProgressObserver>> observers_;

public:
    void subscribe(const std::shared_ptr<ProgressObserver>& observer) {
        observers_.push_back(observer);
    }

    void unsubscribe(const std::shared_ptr<ProgressObserver>& observer) {
        const auto first = std::remove_if(observers_.begin(), observers_.end(),
            [&](const auto& ref) { return ref.expired() || ref.lock() == observer; });
        observers_.erase(first, observers_.end());
    }

protected:
    ~Subject() = default;

    void notify(int percent) {
        // 先收集本轮通知对象，回调中增删订阅不会破坏正在进行的遍历。
        std::vector<std::shared_ptr<ProgressObserver>> current;
        for (const auto& ref : observers_) {
            if (auto observer = ref.lock()) current.push_back(observer);
        }
        for (const auto& observer : current) observer->update(percent);
    }
};

class FileDownloader : public Subject {
    int percent_ = 0;

public:
    // 模拟下载，共四个等大的分块。
    void downloadChunk() {
        if (percent_ == 100) return;
        percent_ += 25;
        notify(percent_);
    }
};

struct ProgressBar final : ProgressObserver {
    int value = 0;
    void update(int percent) override { value = percent; }
};

struct ProgressLog final : ProgressObserver {
    std::vector<int> values;
    void update(int percent) override { values.push_back(percent); }
};

int main() {
    FileDownloader file;
    auto bar = std::make_shared<ProgressBar>();
    auto log = std::make_shared<ProgressLog>();
    file.subscribe(bar);
    file.subscribe(log);
    file.downloadChunk();
    file.downloadChunk();
    file.unsubscribe(bar);
    file.downloadChunk();
    file.downloadChunk();

    std::cout << "bar=" << bar->value << "\nlog:";
    for (int value : log->values) std::cout << ' ' << value;
    std::cout << '\n';
    const std::vector<int> expected{25, 50, 75, 100};
    return bar->value == 50 && log->values == expected ? 0 : 1;
}
