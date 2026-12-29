#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

struct Button {
    virtual ~Button() = default;
    virtual std::string draw(const std::string& label) const = 0;
};

struct RoundButton final : Button {
    std::string draw(const std::string& label) const override {
        return "(" + label + ")";
    }
};

struct RectButton final : Button {
    std::string draw(const std::string& label) const override {
        return "[" + label + "]";
    }
};

// 配置中的名字只在这里映射到具体类型。
std::unique_ptr<Button> makeButton(std::string_view shape) {
    if (shape == "round") return std::make_unique<RoundButton>();
    if (shape == "rect") return std::make_unique<RectButton>();
    throw std::invalid_argument("unknown button shape");
}

int main() {
    const auto round = makeButton("round")->draw("Save");
    const auto rect = makeButton("rect")->draw("Save");
    if (round != "(Save)" || rect != "[Save]") return 1;
    std::cout << round << '\n' << rect << '\n';

    try {
        makeButton("triangle");
        return 1;  // 未知配置不应悄悄生成默认按钮。
    } catch (const std::invalid_argument& error) {
        std::cout << error.what() << '\n';
    }
}
