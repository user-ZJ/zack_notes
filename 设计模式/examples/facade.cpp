#include <iostream>
#include <string>

struct Circle {
    std::string draw() const { return "circle"; }
};

struct Rectangle {
    std::string draw() const { return "rectangle"; }
};

struct Square {
    std::string draw() const { return "square"; }
};

// 调用方只需选择画什么。图层的绘制顺序由外观维护。
class ShapeMaker {
public:
    std::string drawHouse() const {
        const auto wall = square_.draw();
        const auto door = rectangle_.draw();
        const auto window = circle_.draw();
        return "wall=" + wall + ", door=" + door + ", window=" + window;
    }

private:
    Square square_;
    Rectangle rectangle_;
    Circle circle_;
};

int main() {
    ShapeMaker shapes;
    const auto house = shapes.drawHouse();
    if (house != "wall=square, door=rectangle, window=circle") return 1;
    std::cout << house << '\n';

    // 绘制单个图形仍然可以直接使用子系统。
    Circle icon;
    if (icon.draw() != "circle") return 1;
    std::cout << "icon=" << icon.draw() << '\n';
}
