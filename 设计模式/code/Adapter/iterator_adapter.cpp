#include <algorithm>
#include <cstddef>
#include <deque>
#include <iostream>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

// 用一份教学实现对比三种输出迭代器：赋值触发插入，递增本身无需移动。
enum class Position { Back, Front, At };

template<class Container, Position where>
class InsertOutput {
    Container* items_;
    typename Container::iterator position_;

public:
    using iterator_category = std::output_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = void;
    using reference = void;
    using pointer = void;

    explicit InsertOutput(Container& items) requires (where != Position::At)
        : items_(std::addressof(items)), position_{} {}

    InsertOutput(Container& items, typename Container::iterator position)
        requires (where == Position::At)
        : items_(std::addressof(items)), position_(position) {}

    InsertOutput& operator*() { return *this; }
    InsertOutput& operator++() { return *this; }
    InsertOutput& operator++(int) { return *this; }

    InsertOutput& operator=(typename Container::value_type value) {
        if constexpr (where == Position::Back) {
            items_->push_back(std::move(value));
        } else if constexpr (where == Position::Front) {
            items_->push_front(std::move(value));
        } else {
            // 插入可能使原迭代器失效。用返回值重新定位，下一次插在新元素之后。
            position_ = items_->insert(position_, std::move(value));
            ++position_;
        }
        return *this;
    }
};

int main() {
    const std::vector<int> input{1, 2, 3};
    std::vector<int> tail;
    std::deque<int> head;
    std::vector<int> middle{0, 4};

    using Back = InsertOutput<std::vector<int>, Position::Back>;
    using Front = InsertOutput<std::deque<int>, Position::Front>;
    using At = InsertOutput<std::vector<int>, Position::At>;
    static_assert(std::output_iterator<Back, int>);
    static_assert(std::output_iterator<Front, int>);
    static_assert(std::output_iterator<At, int>);

    std::copy(input.begin(), input.end(), Back(tail));
    std::copy(input.begin(), input.end(), Front(head));
    std::copy(input.begin(), input.end(), At(middle, middle.begin() + 1));
    if (tail != input || head != std::deque<int>{3, 2, 1}) return 1;
    for (int value : middle) std::cout << value << '\n';
    return middle == std::vector<int>{0, 1, 2, 3, 4} ? 0 : 1;
}
