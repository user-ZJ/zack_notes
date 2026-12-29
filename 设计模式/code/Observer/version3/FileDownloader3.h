#pragma once

#include "../DownloadDemo.h"
#include "../IProgress.h"
#include <list>
#include <memory>

// 第三步：通过强引用同时保留多个观察者。
class FileDownloader {
    DownloadDemo task_;
    std::list<std::shared_ptr<IProgress>> observers_;

public:
    FileDownloader(const std::string& path, int chunks) : task_(path, chunks) {}

    void addIProgress(const std::shared_ptr<IProgress>& observer) {
        if (observer) observers_.push_back(observer);
    }

    void removeIProgress(const std::shared_ptr<IProgress>& observer) {
        observers_.remove(observer);
    }

    void download() {
        task_.run([this](float value) {
            const auto current = observers_; // 回调期间的增删在下次通知生效
            for (const auto& observer : current) observer->DoProgress(value);
        });
    }
};
