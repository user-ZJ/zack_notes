#pragma once

#include "../DownloadDemo.h"
#include "../IProgress.h"
#include <memory>

// 第二步：依赖通知接口，但同时只能设置一个接收者。
class FileDownloader {
    DownloadDemo task_;
    std::shared_ptr<IProgress> observer_;

public:
    FileDownloader(const std::string& path, int chunks) : task_(path, chunks) {}

    void setProgress(std::shared_ptr<IProgress> observer) {
        observer_ = std::move(observer);
    }

    void download() {
        task_.run([this](float value) {
            if (auto current = observer_) current->DoProgress(value);
        });
    }
};
