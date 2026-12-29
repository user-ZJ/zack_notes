#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

struct Shape {
    virtual ~Shape() = default;
    virtual std::unique_ptr<Shape> clone() const = 0;
    virtual void shift(int dx) = 0;
    virtual std::string describe() const = 0;
};

class Line final : public Shape {
    int start;
    int end;

public:
    Line(int a, int b) : start(a), end(b) {}

    std::unique_ptr<Shape> clone() const override {
        return std::make_unique<Line>(*this);
    }

    void shift(int dx) override {
        start += dx;
        end += dx;
    }

    std::string describe() const override {
        return "Line(" + std::to_string(start) + ", " + std::to_string(end) + ")";
    }
};

class Circle final : public Shape {
    int center;
    int radius;

public:
    Circle(int x, int r) : center(x), radius(r) {}

    std::unique_ptr<Shape> clone() const override {
        return std::make_unique<Circle>(*this);
    }

    void shift(int dx) override { center += dx; }

    std::string describe() const override {
        return "Circle(" + std::to_string(center) + ", " + std::to_string(radius) + ")";
    }
};

std::unique_ptr<Shape> duplicate(const Shape& original, int dx) {
    auto copy = original.clone();
    copy->shift(dx);
    return copy;
}

int main() {
    std::vector<std::unique_ptr<Shape>> shapes;
    shapes.push_back(std::make_unique<Line>(1, 4));
    shapes.push_back(std::make_unique<Circle>(3, 2));

    const std::vector<std::string> expected{"Line(11, 14)", "Circle(13, 2)"};
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        const auto before = shapes[i]->describe();
        const auto copy = duplicate(*shapes[i], 10);
        if (shapes[i]->describe() != before || copy->describe() != expected.at(i)) return 1;
        std::cout << before << " -> " << copy->describe() << '\n';
    }
}
