// 面向对象的外部迭代器。对比正文中与标准算法兼容的值类型迭代器。
#include <cstddef>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <vector>

template<class T>
struct Iterator {
    virtual ~Iterator() = default;
    virtual void first() = 0;
    virtual void next() = 0;
    virtual bool isDone() const = 0;
    virtual const T& current() const = 0;
};

template<class T>
class CollectionIterator final : public Iterator<T> {
    const std::vector<T>& items_;
    std::size_t index_ = 0;
public:
    explicit CollectionIterator(const std::vector<T>& items) : items_(items) {}
    void first() override { index_ = 0; }
    void next() override { if (!isDone()) ++index_; }
    bool isDone() const override { return index_ >= items_.size(); }
    const T& current() const override { return items_.at(index_); }
};

template<class T>
class MyCollection {
    std::vector<T> items_;
public:
    MyCollection(std::initializer_list<T> items) : items_(items) {}
    // 独占迭代器，但借用元素，不允许在临时集合上取迭代器。
    std::unique_ptr<Iterator<T>> GetIterator() const & {
        return std::make_unique<CollectionIterator<T>>(items_);
    }
    std::unique_ptr<Iterator<T>> GetIterator() const && = delete;
};

int sum(Iterator<int>& it) {
    int total = 0;
    for (it.first(); !it.isDone(); it.next()) total += it.current();
    return total;
}

int main() {
    const MyCollection<int> numbers{2, 3, 5}, empty{};
    auto it = numbers.GetIterator();
    auto other = numbers.GetIterator();
    const int result = sum(*it);
    std::cout << result << '\n';
    return result == 10 && it->isDone() && other->current() == 2 &&
           sum(*empty.GetIterator()) == 0 ? 0 : 1;
}
