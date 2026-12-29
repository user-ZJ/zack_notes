#include <concepts>
#include <deque>
#include <iostream>
#include <list>
#include <utility>

// 教学版队列适配器。要求底层容器支持头部删除，排除缺少 pop_front 的 vector。
template<class T, class Container = std::deque<T>>
requires std::same_as<T, typename Container::value_type> &&
         requires(Container& items) { items.pop_front(); }
class Queue {
    Container items_;

public:
    Queue() = default;
    explicit Queue(Container items) : items_(std::move(items)) {}

    bool empty() const { return items_.empty(); }
    auto size() const { return items_.size(); }
    // 与标准队列一样，调用 front、back、pop 前要求队列非空。
    decltype(auto) front() { return items_.front(); }
    decltype(auto) front() const { return items_.front(); }
    decltype(auto) back() { return items_.back(); }
    decltype(auto) back() const { return items_.back(); }

    void push(const T& value) { items_.push_back(value); }
    void push(T&& value) { items_.push_back(std::move(value)); }

    template<class... Args>
    decltype(auto) emplace(Args&&... args) {
        return items_.emplace_back(std::forward<Args>(args)...);
    }

    void pop() { items_.pop_front(); }
    void swap(Queue& other) { items_.swap(other.items_); }
    bool operator==(const Queue&) const = default;
};

template<class Container>
Queue(Container) -> Queue<typename Container::value_type, Container>;

int main() {
    Queue queue(std::list<int>{1, 2});
    queue.push(3);
    queue.emplace(4);
    const auto saved = queue;
    for (int expected : {1, 2, 3, 4}) {
        if (queue.empty() || queue.front() != expected) return 1;
        std::cout << queue.front() << '\n';
        queue.pop();
    }
    return queue.empty() && saved.size() == 4 && saved.back() == 4 ? 0 : 1;
}
