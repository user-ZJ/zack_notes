#pragma once

#include "../DownloadDemo.h"

// 第一步：下载器直接依赖界面中的进度条。
class FileDownloader {
    DownloadDemo task_;
    ProgressBar& bar_;

public:
    FileDownloader(const std::string& path, int chunks, ProgressBar& bar)
        : task_(path, chunks), bar_(bar) {}

    void download() {
        task_.run([this](float value) { bar_.setValue(value); });
    }
};
