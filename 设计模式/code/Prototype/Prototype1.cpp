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

// 第一步，每种图形各自实现 clone，复制时保留具体类型和属性。
struct Line final : Shape {
    int length = 10;
    std::string draw() const override { return "Line " + std::to_string(length); }
    std::unique_ptr<Shape> clone() const override { return std::make_unique<Line>(*this); }
};

struct Rectangle final : Shape {
    std::string draw() const override { return "Rectangle"; }
    std::unique_ptr<Shape> clone() const override { return std::make_unique<Rectangle>(*this); }
};

struct Circle final : Shape {
    std::string draw() const override { return "Circle"; }
    std::unique_ptr<Shape> clone() const override { return std::make_unique<Circle>(*this); }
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
