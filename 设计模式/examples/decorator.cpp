#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

class Shape {
public:
    virtual ~Shape() = default;
    virtual std::string draw() const = 0;
};

class Circle final : public Shape {
public:
    std::string draw() const override { return "circle"; }
};

class Rectangle final : public Shape {
public:
    std::string draw() const override { return "rectangle"; }
};

class ShapeDecorator : public Shape {
public:
    explicit ShapeDecorator(std::unique_ptr<Shape> inner) : inner_(std::move(inner)) {
        if (!inner_) {
            throw std::invalid_argument("missing shape");
        }
    }

    std::string draw() const override { return inner_->draw(); }

private:
    std::unique_ptr<Shape> inner_;
};

class RedShapeDecorator final : public ShapeDecorator {
public:
    using ShapeDecorator::ShapeDecorator;
    std::string draw() const override {
        return ShapeDecorator::draw() + " + red border";
    }
};

class Shadow final : public ShapeDecorator {
public:
    using ShapeDecorator::ShapeDecorator;
    std::string draw() const override {
        return ShapeDecorator::draw() + " + shadow";
    }
};

int main() {
    Circle plain;
    RedShapeDecorator redCircle(std::make_unique<Circle>());
    auto redRectangle = std::make_unique<RedShapeDecorator>(std::make_unique<Rectangle>());
    Shadow shaded(std::move(redRectangle));

    if (plain.draw() != "circle") return 1;
    if (redCircle.draw() != "circle + red border") return 1;
    if (shaded.draw() != "rectangle + red border + shadow") return 1;
    std::cout << plain.draw() << '\n' << redCircle.draw() << '\n' << shaded.draw() << '\n';
}
