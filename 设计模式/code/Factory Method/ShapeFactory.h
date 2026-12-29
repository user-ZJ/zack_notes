#pragma once
#include "Shape.h"
#include <memory>

struct ShapeFactory {
    virtual ~ShapeFactory() = default;
    virtual std::unique_ptr<Shape> create() const = 0;
};

struct LineFactory final : ShapeFactory {
    std::unique_ptr<Shape> create() const override { return std::make_unique<Line>(); }
};

struct RectangleFactory final : ShapeFactory {
    std::unique_ptr<Shape> create() const override { return std::make_unique<Rectangle>(); }
};

struct CircleFactory final : ShapeFactory {
    std::unique_ptr<Shape> create() const override { return std::make_unique<Circle>(); }
};

class Client {
public:
    void process(const ShapeFactory& factory) const {
        auto shape = factory.create();
        shape->draw();
    }
};
