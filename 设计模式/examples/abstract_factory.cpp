#include <iostream>
#include <memory>
#include <string>

struct Button {
    virtual ~Button() = default;
    virtual std::string draw(const std::string& label) const = 0;
};

struct TextBox {
    virtual ~TextBox() = default;
    virtual std::string draw(const std::string& value) const = 0;
};

struct RoundButton final : Button {
    std::string draw(const std::string& label) const override {
        return "(" + label + ")";
    }
};

struct RoundTextBox final : TextBox {
    std::string draw(const std::string& value) const override {
        return "( " + value + " )";
    }
};

struct RectButton final : Button {
    std::string draw(const std::string& label) const override {
        return "[" + label + "]";
    }
};

struct RectTextBox final : TextBox {
    std::string draw(const std::string& value) const override {
        return "[ " + value + " ]";
    }
};

struct WidgetFactory {
    virtual ~WidgetFactory() = default;
    virtual std::unique_ptr<Button> createButton() const = 0;
    virtual std::unique_ptr<TextBox> createTextBox() const = 0;
};

struct RoundFactory final : WidgetFactory {
    std::unique_ptr<Button> createButton() const override {
        return std::make_unique<RoundButton>();
    }
    std::unique_ptr<TextBox> createTextBox() const override {
        return std::make_unique<RoundTextBox>();
    }
};

struct RectFactory final : WidgetFactory {
    std::unique_ptr<Button> createButton() const override {
        return std::make_unique<RectButton>();
    }
    std::unique_ptr<TextBox> createTextBox() const override {
        return std::make_unique<RectTextBox>();
    }
};

// 一次渲染只接收一个工厂，避免分别选择两种控件的风格。
std::string renderForm(const WidgetFactory& factory) {
    auto box = factory.createTextBox();
    auto button = factory.createButton();
    return box->draw("Alice") + " " + button->draw("Save");
}

int main() {
    const auto a = renderForm(RoundFactory{});
    const auto b = renderForm(RectFactory{});
    if (a != "( Alice ) (Save)" || b != "[ Alice ] [Save]") return 1;
    std::cout << a << '\n' << b << '\n';
}
