#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct Shape {
    virtual ~Shape() = default;
    virtual std::string draw() const = 0;
    virtual std::unique_ptr<Shape> clone() const = 0;
};

// 第二步，用 CRTP 将重复的克隆实现集中在一个模板里。
// 只允许指定的派生类构造模板基类，避免单独构造基类后向下转换。
template<class Derived>
class ShapePrototype : public Shape {
    friend Derived;
    ShapePrototype() = default;
    ShapePrototype(const ShapePrototype&) = default;

public:
    std::unique_ptr<Shape> clone() const final {
        return std::make_unique<Derived>(static_cast<const Derived&>(*this));
    }
};

struct Line final : ShapePrototype<Line> {
    int length = 10;
    std::string draw() const override { return "Line " + std::to_string(length); }
};

struct Rectangle final : ShapePrototype<Rectangle> {
    std::string draw() const override { return "Rectangle"; }
};

struct Circle final : ShapePrototype<Circle> {
    std::string draw() const override { return "Circle"; }
};

int main() {
    std::vector<std::unique_ptr<Shape>> shapes;
    auto line = std::make_unique<Line>();
    line->length = 25;
    shapes.push_back(std::move(line));
    shapes.push_back(std::make_unique<Rectangle>());
    shapes.push_back(std::make_unique<Circle>());
    for (const auto& shape : shapes) {
        auto copy = shape->clone();
        if (copy.get() == shape.get() || copy->draw() != shape->draw()) return 1;
        std::cout << "Cloned " << copy->draw() << '\n';
    }
}
