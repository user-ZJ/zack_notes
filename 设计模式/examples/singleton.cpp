#include <algorithm>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

class PrintQueue {
public:
    static PrintQueue& instance() {
        static PrintQueue queue;  // C++11 起，首次初始化由语言保证同步。
        return queue;
    }

    PrintQueue(const PrintQueue&) = delete;
    PrintQueue& operator=(const PrintQueue&) = delete;
    PrintQueue(PrintQueue&&) = delete;
    PrintQueue& operator=(PrintQueue&&) = delete;

    void submit(std::string job) {
        std::lock_guard<std::mutex> lock(mutex);
        jobs.push_back(std::move(job));
    }

    std::vector<std::string> snapshot() const {
        std::lock_guard<std::mutex> lock(mutex);
        return jobs;  // 在锁内复制，不向外暴露可变容器。
    }

private:
    PrintQueue() = default;
    ~PrintQueue() = default;

    mutable std::mutex mutex;
    std::vector<std::string> jobs;
};

int main() {
    PrintQueue* first = nullptr;
    PrintQueue* second = nullptr;
    std::thread a([&] {
        first = &PrintQueue::instance();
        first->submit("invoice");
    });
    std::thread b([&] {
        second = &PrintQueue::instance();
        second->submit("report");
    });
    a.join();
    b.join();

    if (first != second || first != &PrintQueue::instance()) return 1;
    auto jobs = first->snapshot();
    std::sort(jobs.begin(), jobs.end());  // 仅排序快照，使输出不依赖线程调度。
    if (jobs != std::vector<std::string>{"invoice", "report"}) return 1;
    std::cout << "same queue: yes\n";
    for (const auto& job : jobs) std::cout << job << '\n';
}
