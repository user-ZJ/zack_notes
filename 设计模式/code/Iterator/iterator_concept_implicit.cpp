// 泛型算法按所用操作隐式约束类型，与 iterator_concept_explicity.cpp 对照。
#include <algorithm>
#include <compare>
#include <cstddef>
#include <functional>
#include <iostream>
#include <iterator>
#include <vector>

// 包装连续数组中的位置。容器必须在整个遍历期间保持存储有效。
template<typename T>
class SampleIterator {
    T* current_ = nullptr;
public:
    using iterator_category = std::random_access_iterator_tag;
    using value_type = T;
    using difference_type = std::ptrdiff_t;
    using pointer = T*;
    using reference = T&;

    SampleIterator() = default;
    explicit SampleIterator(pointer p) : current_(p) {}
    reference operator*() const { return *current_; }
    pointer operator->() const { return current_; }
    reference operator[](difference_type n) const { return current_[n]; }
    SampleIterator& operator++() { ++current_; return *this; }
    SampleIterator& operator--() { --current_; return *this; }
    SampleIterator operator++(int) { auto old = *this; ++*this; return old; }
    SampleIterator operator--(int) { auto old = *this; --*this; return old; }
    SampleIterator& operator+=(difference_type n) { current_ += n; return *this; }
    SampleIterator& operator-=(difference_type n) { current_ -= n; return *this; }
    auto operator<=>(const SampleIterator&) const = default;

    friend SampleIterator operator+(SampleIterator it, difference_type n) { return it += n; }
    friend SampleIterator operator+(difference_type n, SampleIterator it) { return it += n; }
    friend SampleIterator operator-(SampleIterator it, difference_type n) { return it -= n; }
    friend difference_type operator-(SampleIterator a, SampleIterator b) {
        return a.current_ - b.current_;
    }
};

// 函数模板没有写 requires。这里只用到比较和前进，不要求随机访问。
template<typename Iter>
std::size_t distance_iter(Iter first, Iter last) {
    std::size_t result = 0;
    for (; first != last; ++first) ++result;
    return result;
}

int main() {
    std::vector<int> values{3, 8, 1, 4, 9};
    SampleIterator<int> first(values.data()), last(values.data() + values.size());
    static_assert(std::random_access_iterator<SampleIterator<int>>);
    if (distance_iter(first, last) != values.size()) return 1;

    // std::sort 对迭代器的要求更高。这里直接使用自定义迭代器完成排序。
    std::sort(first, last, std::greater<int>{});
    for (int value : values) std::cout << value << '\n';
    return values == std::vector<int>{9, 8, 4, 3, 1} ? 0 : 1;
}
