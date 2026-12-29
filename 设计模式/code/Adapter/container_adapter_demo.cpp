#include <iostream>
#include <list>
#include <queue>
#include <stack>
#include <vector>

int main() {
    // 栈只从尾部移除元素，vector 提供 pop_back()。
    std::stack<int, std::vector<int>> stack;
    // 队列从头部移除元素，需要 pop_front()。可以用 list 或默认的 deque。
    std::queue<int, std::list<int>> queue;
    for (int value : {2, 4, 6, 8, 10}) {
        stack.push(value);
        queue.push(value);
    }

    stack.pop();
    queue.pop();
    std::cout << "stack: top=" << stack.top() << ", size=" << stack.size() << '\n';
    std::cout << "queue: front=" << queue.front() << ", back=" << queue.back() << '\n';
    if (stack.size() != 4 || stack.top() != 8) return 1;
    return queue.size() == 4 && queue.front() == 4 && queue.back() == 10 ? 0 : 1;
}
