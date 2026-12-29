#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// 改造后：每种格式的规则集中到对应策略中。
struct ListStrategy {
    virtual ~ListStrategy() = default;
    virtual void add_list_item(std::ostringstream& oss, const std::string& item) const = 0;
    virtual void start(std::ostringstream&) const {}
    virtual void end(std::ostringstream&) const {}
};

struct MarkdownListStrategy final : ListStrategy {
    void add_list_item(std::ostringstream& oss, const std::string& item) const override {
        oss << "* " << item << '\n';
    }
};

struct HtmlListStrategy final : ListStrategy {
    void start(std::ostringstream& oss) const override { oss << "<ul>\n"; }
    void end(std::ostringstream& oss) const override { oss << "</ul>\n"; }

    void add_list_item(std::ostringstream& oss, const std::string& item) const override {
        oss << "<li>" << item << "</li>\n";
    }
};

struct XMLListStrategy final : ListStrategy {
    void start(std::ostringstream& oss) const override { oss << "<list>\n"; }
    void end(std::ostringstream& oss) const override { oss << "</list>\n"; }

    void add_list_item(std::ostringstream& oss, const std::string& item) const override {
        oss << "<item>" << item << "</item>\n";
    }
};

class TextProcessor {
    std::ostringstream oss;
    std::unique_ptr<ListStrategy> list_strategy;

public:
    explicit TextProcessor(std::unique_ptr<ListStrategy> strategy)
        : list_strategy(std::move(strategy)) {
        if (!list_strategy) throw std::invalid_argument("missing list strategy");
    }

    void clear() {
        oss.str("");
        oss.clear();
    }

    void append_list(const std::vector<std::string>& items) {
        list_strategy->start(oss);
        for (const auto& item : items) list_strategy->add_list_item(oss, item);
        list_strategy->end(oss);
    }

    std::string str() const { return oss.str(); }
};

int main() {
    const std::vector<std::string> items{"Software", "Design", "Pattern"};
    TextProcessor markdown(std::make_unique<MarkdownListStrategy>());
    TextProcessor html(std::make_unique<HtmlListStrategy>());
    TextProcessor xml(std::make_unique<XMLListStrategy>());
    for (auto processor : {&markdown, &html, &xml}) {
        processor->append_list(items);
        std::cout << processor->str();
    }
    return xml.str() == "<list>\n<item>Software</item>\n<item>Design</item>\n"
                        "<item>Pattern</item>\n</list>\n" ? 0 : 1;
}
