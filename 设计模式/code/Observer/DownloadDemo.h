#pragma once

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// 五个版本使用相同的分块数据模拟下载，无需网络或图形界面。
class DownloadDemo {
    std::string filePath_;
    int chunks_;

public:
    DownloadDemo(std::string path, int chunks)
        : filePath_(std::move(path)), chunks_(chunks) {
        if (chunks <= 0) throw std::invalid_argument("chunk count must be positive");
    }

    template<class Notify>
    void run(Notify notify) const {
        std::cout << filePath_ << " (" << chunks_ << " chunks)\n";
        for (int i = 0; i < chunks_; ++i) {
            notify(static_cast<float>(i + 1) / chunks_);
        }
    }
};

struct ProgressBar {
    std::vector<float> values;

    void setValue(float value) {
        values.push_back(value);
        std::cout << "progress " << value * 100 << "%\n";
    }
};
