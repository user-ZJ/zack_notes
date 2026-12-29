#pragma once

#include "../DownloadDemo.h"
#include "../IProgress.h"
#include <list>
#include <memory>

// 第四步：将订阅管理提取到 Subject，改用弱引用，不延长观察者的生命周期。
class Subject {
    std::list<std::weak_ptr<IProgress>> observers_;

protected:
    void onProgress(float value) {
        observers_.remove_if([](const auto& ref) { return ref.expired(); });
        std::vector<std::shared_ptr<IProgress>> current;
        for (const auto& ref : observers_) {
            if (auto observer = ref.lock()) current.push_back(observer);
        }
        for (const auto& observer : current) observer->DoProgress(value);
    }

public:
    void addIProgress(const std::shared_ptr<IProgress>& observer) {
        if (observer) observers_.push_back(observer);
    }

    void removeIProgress(const std::shared_ptr<IProgress>& observer) {
        observers_.remove_if([&](const auto& ref) {
            return ref.expired() || ref.lock() == observer;
        });
    }
};

class FileDownloader : public Subject {
    DownloadDemo task_;

public:
    FileDownloader(const std::string& path, int chunks) : task_(path, chunks) {}

    void download() {
        task_.run([this](float value) { onProgress(value); });
    }
};
