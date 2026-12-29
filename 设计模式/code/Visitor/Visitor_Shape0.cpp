// 起点：操作直接定义在图形上。每增加一种操作，所有图形类都需要考虑它。
#include <iostream>
#include <string>

class Shape {
public:
    virtual ~Shape() = default;
    explicit Shape(const std::string& color) : color_(color) {}
    const std::string& color() const { return color_; }
    virtual void move() const = 0;
    virtual void zoom() const = 0;
private:
    std::string color_;
};

struct Circle : Shape {
    using Shape::Shape;
    void move() const override { std::cout << "Move " << color() << " circle\n"; }
    void zoom() const override { std::cout << "Zoom " << color() << " circle\n"; }
};

struct Triangle : Shape {
    using Shape::Shape;
    void move() const override { std::cout << "Move " << color() << " triangle\n"; }
    void zoom() const override { std::cout << "Zoom " << color() << " triangle\n"; }
};

void transform(const Shape& shape) {
    shape.move();
    shape.zoom();
}

int main() {
    transform(Circle("red"));
    transform(Triangle("blue"));
}
