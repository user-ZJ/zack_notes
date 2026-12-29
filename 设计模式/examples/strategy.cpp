#include <iostream>
#include <string>
#include <vector>

struct ListStrategy {
    virtual ~ListStrategy() = default;
    virtual std::string begin() const { return {}; }
    virtual std::string item(const std::string& text) const = 0;
    virtual std::string end() const { return {}; }
};

struct MarkdownList final : ListStrategy {
    std::string item(const std::string& text) const override {
        return "- " + text + "\n";
    }
};

struct HtmlList final : ListStrategy {
    std::string begin() const override { return "<ul>\n"; }
    std::string item(const std::string& text) const override {
        return "  <li>" + text + "</li>\n";
    }
    std::string end() const override { return "</ul>\n"; }
};

class TextProcessor {
public:
    std::string render(const std::vector<std::string>& items,
                       const ListStrategy& strategy) const {
        std::string output = strategy.begin();
        for (const auto& text : items) output += strategy.item(text);
        return output + strategy.end();
    }
};

int main() {
    const TextProcessor processor;
    const std::vector<std::string> words{"Design", "Patterns"};
    const auto markdown = processor.render(words, MarkdownList{});
    const auto html = processor.render(words, HtmlList{});
    std::cout << markdown << html;

    if (markdown != "- Design\n- Patterns\n") return 1;
    if (html != "<ul>\n  <li>Design</li>\n  <li>Patterns</li>\n</ul>\n") return 1;
    return 0;
}
