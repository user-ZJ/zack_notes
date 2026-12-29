#pragma once

#include <iostream>

struct IProgress {
    virtual ~IProgress() = default;
    virtual void DoProgress(float value) = 0;
};

struct ConsoleNotifier final : IProgress {
    int calls = 0;

    void DoProgress(float value) override {
        ++calls;
        std::cout << "log " << value << '\n';
    }
};
