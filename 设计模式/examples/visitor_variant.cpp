#include <iostream>
#include <variant>
#include <vector>

struct Circle { int radius; };
struct Rectangle { int width, height; };
using Shape = std::variant<Circle, Rectangle>;

struct Area {
    double operator()(const Circle& c) const {
        return 3.141592653589793 * c.radius * c.radius;
    }
    double operator()(const Rectangle& r) const {
        return static_cast<double>(r.width) * r.height;
    }
};

int main() {
    const std::vector<Shape> shapes{Circle{2}, Rectangle{3, 4}};
    double total = 0;
    for (const auto& shape : shapes) total += std::visit(Area{}, shape);
    std::cout << "area = " << total << '\n';
    return total > 24.5663 && total < 24.5664 ? 0 : 1;
}
