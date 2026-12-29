#include <iostream>
#include <memory>
#include <string>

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

class Dialog {
public:
    virtual ~Dialog() = default;

    // 所有对话框复用同一套渲染流程。
    std::string render(const std::string& question) const {
        auto button = createButton();
        return question + " " + button->draw("Save");
    }

protected:
    virtual std::unique_ptr<Button> createButton() const = 0;
};

class RoundDialog final : public Dialog {
protected:
    std::unique_ptr<Button> createButton() const override {
        return std::make_unique<RoundButton>();
    }
};

class RectDialog final : public Dialog {
protected:
    std::unique_ptr<Button> createButton() const override {
        return std::make_unique<RectButton>();
    }
};

int main() {
    const RoundDialog round;
    const RectDialog rect;
    const auto a = round.render("Keep changes?");
    const auto b = rect.render("Keep changes?");
    if (a != "Keep changes? (Save)" || b != "Keep changes? [Save]") return 1;
    std::cout << a << '\n' << b << '\n';
}
