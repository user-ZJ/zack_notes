#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class Control {
public:
    virtual ~Control() = default;
    virtual std::string render() const = 0;
};

class Label final : public Control {
public:
    explicit Label(std::string text) : text_(std::move(text)) {}
    std::string render() const override { return "Label(" + text_ + ")"; }

private:
    std::string text_;
};

class Button final : public Control {
public:
    std::string render() const override { return "Button"; }
};

class Panel final : public Control {
public:
    void add(std::unique_ptr<Control> child) {
        if (!child) {
            throw std::invalid_argument("missing child");
        }
        children_.push_back(std::move(child));
    }

    std::string render() const override {
        std::string result = "Panel[";
        const char* separator = "";
        for (const auto& child : children_) {
            result += separator;
            result += child->render();
            separator = ", ";
        }
        return result + "]";
    }

private:
    std::vector<std::unique_ptr<Control>> children_;
};

void preview(const Control& item) {
    std::cout << item.render() << '\n';
}

int main() {
    Label title("Settings");
    auto actions = std::make_unique<Panel>();
    if (actions->render() != "Panel[]") return 1;
    actions->add(std::make_unique<Button>());

    Panel page;
    page.add(std::make_unique<Label>(title));
    page.add(std::move(actions));
    if (page.render() != "Panel[Label(Settings), Panel[Button]]") return 1;

    preview(title);
    preview(page);
}
