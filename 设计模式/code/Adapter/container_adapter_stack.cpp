#include <concepts>
#include <deque>
#include <iostream>
#include <utility>
#include <vector>

// 教学版栈适配器，展示标准容器的接口映射。调用 top、pop 前要求栈非空。
template<class T, class Container = std::deque<T>>
requires std::same_as<T, typename Container::value_type>
class Stack {
    Container items_;

public:
    Stack() = default;
    explicit Stack(Container items) : items_(std::move(items)) {}

    bool empty() const { return items_.empty(); }
    auto size() const { return items_.size(); }
    decltype(auto) top() { return items_.back(); }
    decltype(auto) top() const { return items_.back(); }

    void push(const T& value) { items_.push_back(value); }
    void push(T&& value) { items_.push_back(std::move(value)); }

    template<class... Args>
    decltype(auto) emplace(Args&&... args) {
        return items_.emplace_back(std::forward<Args>(args)...);
    }

    void pop() { items_.pop_back(); }
    void swap(Stack& other) { items_.swap(other.items_); }
    bool operator==(const Stack&) const = default;
};

template<class Container>
Stack(Container) -> Stack<typename Container::value_type, Container>;

int main() {
    Stack stack(std::vector<int>{1, 2});
    stack.push(3);
    stack.emplace(4);
    const auto saved = stack;
    for (int expected : {4, 3, 2, 1}) {
        if (stack.empty() || stack.top() != expected) return 1;
        std::cout << stack.top() << '\n';
        stack.pop();
    }
    return stack.empty() && saved.size() == 4 && saved.top() == 4 ? 0 : 1;
}
