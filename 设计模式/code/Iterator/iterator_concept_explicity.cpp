// C++20 概念将算法依赖的迭代器能力写进接口。
#include <algorithm>
#include <concepts>
#include <forward_list>
#include <functional>
#include <iostream>
#include <iterator>
#include <list>
#include <vector>

template<std::forward_iterator I>
std::iter_difference_t<I> count_steps(I first, I last) {
    std::iter_difference_t<I> result = 0;
    for (; first != last; ++first) ++result;
    return result;
}

// 随机访问迭代器的约束更强，编译器会优先匹配这一版。
template<std::random_access_iterator I>
std::iter_difference_t<I> count_steps(I first, I last) {
    return last - first;
}

template<std::random_access_iterator I, typename Compare>
    requires std::sortable<I, Compare>
void sort_range(I first, I last, Compare compare) {
    std::sort(first, last, compare);
}

int main() {
    std::vector<int> v{4, 2, 7};
    std::list<int> list{1, 2, 3};
    std::forward_list<int> forward{1, 2, 3};
    static_assert(std::random_access_iterator<decltype(v.begin())>);
    static_assert(std::bidirectional_iterator<decltype(list.begin())>);
    static_assert(!std::random_access_iterator<decltype(list.begin())>);
    static_assert(std::forward_iterator<decltype(forward.begin())>);

    sort_range(v.begin(), v.end(), std::greater<int>{});
    for (int x : v) std::cout << x << '\n';
    return v == std::vector<int>{7, 4, 2} && count_steps(v.begin(), v.end()) == 3 &&
           count_steps(list.begin(), list.end()) == 3 &&
           count_steps(forward.begin(), forward.end()) == 3 ? 0 : 1;
}
