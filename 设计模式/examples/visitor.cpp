#include <iostream>
#include <memory>
#include <string>
#include <vector>

struct Circle;
struct Rectangle;

struct Visitor {
    virtual void visit(const Circle&) = 0;
    virtual void visit(const Rectangle&) = 0;
    virtual ~Visitor() = default;
};

struct Shape {
    virtual void accept(Visitor&) const = 0;
    virtual ~Shape() = default;
};

struct Circle final : Shape {
    explicit Circle(int r) : radius(r) {}
    void accept(Visitor& v) const override { v.visit(*this); }
    int radius;
};

struct Rectangle final : Shape {
    Rectangle(int w, int h) : width(w), height(h) {}
    void accept(Visitor& v) const override { v.visit(*this); }
    int width, height;
};

struct Labels final : Visitor {
    std::string result;
    void visit(const Circle&) override { result += "circle\n"; }
    void visit(const Rectangle&) override { result += "rectangle\n"; }
};

struct TotalArea final : Visitor {
    double result = 0;
    void visit(const Circle& c) override {
        result += 3.141592653589793 * c.radius * c.radius;
    }
    void visit(const Rectangle& r) override {
        result += static_cast<double>(r.width) * r.height;
    }
};

int main() {
    std::vector<std::unique_ptr<Shape>> shapes;
    shapes.push_back(std::make_unique<Circle>(2));
    shapes.push_back(std::make_unique<Rectangle>(3, 4));
    Labels labels;
    TotalArea area;
    for (const auto& shape : shapes) {
        shape->accept(labels);
        shape->accept(area);
    }
    std::cout << labels.result << "area = " << area.result << '\n';
    return labels.result == "circle\nrectangle\n" &&
           area.result > 24.5663 && area.result < 24.5664 ? 0 : 1;
}
