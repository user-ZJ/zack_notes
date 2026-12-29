#include <cstddef>
#include <iostream>
#include <map>
#include <string>
#include <utility>

class Circle {
public:
    explicit Circle(std::string color) : color_(std::move(color)) {}

    // 坐标由每次绘制的调用方提供，不写回共享对象。
    std::string draw(int x, int y) const {
        return color_ + " (" + std::to_string(x) + "," + std::to_string(y) + ")";
    }

private:
    const std::string color_;
};

class ShapeFactory {
public:
    const Circle& getCircle(const std::string& color) {
        // 仅当颜色首次出现时，才用第二个参数构造 Circle。
        auto result = pool_.try_emplace(color, color);
        return result.first->second;
    }

    std::size_t size() const { return pool_.size(); }

private:
    std::map<std::string, Circle> pool_;
};

int main() {
    ShapeFactory factory;
    const auto& first = factory.getCircle("red");
    const auto& second = factory.getCircle("red");
    const auto& third = factory.getCircle("blue");

    if (&first != &second || &first == &third) return 1;
    if (factory.size() != 2) return 1;
    if (first.draw(3, 5) != "red (3,5)") return 1;
    if (second.draw(8, 2) != "red (8,2)") return 1;
    std::cout << first.draw(3, 5) << '\n' << second.draw(8, 2) << '\n';
    std::cout << third.draw(3, 5) << '\n' << "shared objects=" << factory.size() << '\n';
}
