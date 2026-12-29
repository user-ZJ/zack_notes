#include <iostream>
#include <string>

class Renderer {
public:
    virtual ~Renderer() = default;
    virtual std::string paint(const std::string& shape) const = 0;
};

class White final : public Renderer {
public:
    std::string paint(const std::string& shape) const override {
        return "white " + shape;
    }
};

class Black final : public Renderer {
public:
    std::string paint(const std::string& shape) const override {
        return "black " + shape;
    }
};

class Shape {
public:
    explicit Shape(const Renderer& renderer) : renderer_(renderer) {}
    explicit Shape(const Renderer&&) = delete;
    virtual ~Shape() = default;
    virtual std::string draw() const = 0;

protected:
    const Renderer& renderer_;
};

class Square final : public Shape {
public:
    using Shape::Shape;
    std::string draw() const override { return renderer_.paint("square"); }
};

class Rectangle final : public Shape {
public:
    using Shape::Shape;
    std::string draw() const override { return renderer_.paint("rectangle"); }
};

int main() {
    White white;
    Black black;
    Square a(white);
    Rectangle b(white);
    Square c(black);
    Rectangle d(black);

    if (a.draw() != "white square" || b.draw() != "white rectangle") return 1;
    if (c.draw() != "black square" || d.draw() != "black rectangle") return 1;
    std::cout << a.draw() << ", " << b.draw() << '\n';
    std::cout << c.draw() << ", " << d.draw() << '\n';
}
