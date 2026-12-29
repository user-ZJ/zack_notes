#include <atomic>
#include <iostream>
#include <mutex>
#include <thread>

class Singleton {
    Singleton() = default;
    ~Singleton() = default;

public:
    Singleton(const Singleton&) = delete;
    Singleton& operator=(const Singleton&) = delete;

    // 教学对照：两次检查都访问原子指针，发布时用 release，读取时用 acquire。
    // 函数内静态对象本身已支持安全初始化，实际项目直接使用 singleton.cpp 即可。
    static Singleton& getInstance() {
        static std::atomic<Singleton*> published{nullptr};
        static std::mutex mutex;
        Singleton* p = published.load(std::memory_order_acquire);
        if (!p) {
            std::lock_guard<std::mutex> lock(mutex);
            p = published.load(std::memory_order_acquire);
            if (!p) {
                static Singleton object;
                p = &object;
                published.store(p, std::memory_order_release);
            }
        }
        return *p;
    }
};

int main() {
    Singleton* a = nullptr;
    Singleton* b = nullptr;
    std::thread first([&] { a = &Singleton::getInstance(); });
    std::thread second([&] { b = &Singleton::getInstance(); });
    first.join();
    second.join();
    if (a != b || a != &Singleton::getInstance()) return 1;
    std::cout << "Both threads obtained the same instance\n";
}
