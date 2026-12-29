#include <iostream>
#include <memory>
#include <string>
#include <utility>

// 教学用的独占所有权代理，仅管理单个 new 出来的对象。实际代码优先用 std::unique_ptr。
template <typename T>
class SmartPtr {
public:
    explicit SmartPtr(T* p = nullptr) noexcept : p_(p) {}
    SmartPtr(const SmartPtr&) = delete;
    SmartPtr& operator=(const SmartPtr&) = delete;

    SmartPtr(SmartPtr&& rhs) noexcept : p_(rhs.release()) {}

    SmartPtr& operator=(SmartPtr&& rhs) noexcept {
        if (this != &rhs) {
            delete p_;
            p_ = rhs.release();
        }
        return *this;
    }

    ~SmartPtr() { delete p_; }

    T* release() noexcept { return std::exchange(p_, nullptr); }
    T* get() const noexcept { return p_; }
    T* operator->() const noexcept { return p_; }
    T& operator*() const noexcept { return *p_; }

private:
    T* p_;
};

int main() {
    SmartPtr<std::string> first(new std::string("hello"));
    SmartPtr<std::string> second(std::move(first));
    if (first.get() || !second.get() || second->size() != 5) return 1;

    SmartPtr<std::string> third(new std::string("old"));
    third = std::move(second);
    if (second.get() || !third.get() || *third != "hello") return 1;
    std::cout << *third << '\n';

    std::unique_ptr<std::string> owner(third.release());
    if (third.get() || !owner || *owner != "hello") return 1;
}
