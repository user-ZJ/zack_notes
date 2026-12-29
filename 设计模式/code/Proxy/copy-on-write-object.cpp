#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

struct Widget {
    int value;
};

class WidgetCOW {
    using BigObject = std::vector<Widget>;

public:
    explicit WidgetCOW(std::size_t count) : buffer_(std::make_shared<BigObject>(count)) {}
    WidgetCOW(const WidgetCOW&) = default;
    WidgetCOW& operator=(const WidgetCOW&) = default;

    std::size_t length() const { return buffer_->size(); }
    const Widget& operator[](std::size_t index) const { return buffer_->at(index); }

    // 所有修改都经过 set，避免可写引用在对象复制后绕过分离检查。
    void set(std::size_t index, Widget widget) {
        if (index >= length()) {
            throw std::out_of_range("widget index");
        }
        if (buffer_.use_count() > 1) {
            buffer_ = std::make_shared<BigObject>(*buffer_);
        }
        (*buffer_)[index] = widget;
    }

private:
    std::shared_ptr<BigObject> buffer_;
};

int main() {
    WidgetCOW first(2);
    first.set(0, Widget{7});
    WidgetCOW second = first;
    if (!(&first[0] == &second[0])) return 1;

    second.set(0, Widget{42});
    if (&first[0] == &second[0]) return 1;
    if (first[0].value != 7 || second[0].value != 42) return 1;
    std::cout << first[0].value << " / " << second[0].value << '\n';
}
