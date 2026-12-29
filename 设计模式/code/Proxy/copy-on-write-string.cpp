#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

class CowString {
public:
    explicit CowString(std::string value)
        : buffer_(std::make_shared<std::string>(std::move(value))) {}
    CowString(const CowString&) = default;
    CowString& operator=(const CowString&) = default;

    const char* c_str() const { return buffer_->c_str(); }
    std::size_t length() const { return buffer_->size(); }
    char operator[](std::size_t index) const { return buffer_->at(index); }

    // 只读下标操作无须复制。把写操作限制在成员函数中，避免泄露可写引用。
    void set(std::size_t index, char value) {
        if (index >= length()) {
            throw std::out_of_range("character index");
        }
        if (buffer_.use_count() > 1) {
            buffer_ = std::make_shared<std::string>(*buffer_);
        }
        (*buffer_)[index] = value;
    }

private:
    std::shared_ptr<std::string> buffer_;
};

int main() {
    CowString first("hello");
    CowString second = first;
    if (first.c_str() != second.c_str()) return 1;
    second.set(0, 'H');
    if (first[0] != 'h' || second[0] != 'H') return 1;
    if (first.length() != second.length()) return 1;
    std::cout << first.c_str() << " / " << second.c_str() << '\n';
}
