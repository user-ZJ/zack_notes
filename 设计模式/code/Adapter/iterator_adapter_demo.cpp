#include <algorithm>
#include <deque>
#include <iostream>
#include <iterator>
#include <list>
#include <set>
#include <vector>

void print(const auto& items) {
    for (auto item : items) std::cout << item << ' ';
    std::cout << '\n';
}

int main() {
    const std::list<int> input{3, 1, 2, 1};
    std::vector<int> tail;
    std::deque<int> head;
    std::set<int> unique;

    // 同一个算法，适配器把逐项赋值转成不同容器的插入操作。
    std::copy(input.begin(), input.end(), std::back_inserter(tail));
    std::copy(input.begin(), input.end(), std::front_inserter(head));
    std::copy(input.begin(), input.end(), std::inserter(unique, unique.begin()));

    print(tail);   // 尾插，保留顺序
    print(head);   // 头插，顺序反转
    print(unique); // set 按键排序并去重
    if (tail != std::vector<int>{3, 1, 2, 1}) return 1;
    if (head != std::deque<int>{1, 2, 1, 3}) return 1;
    return unique == std::set<int>{1, 2, 3} ? 0 : 1;
}
