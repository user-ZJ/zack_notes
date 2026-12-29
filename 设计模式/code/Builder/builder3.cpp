#include "DocumentParts.h"

// 第三步，独立的建造者负责格式，指挥者负责步骤，产品只保存结果。
struct DocumentBuilder {
    virtual ~DocumentBuilder() = default;
    virtual std::string buildHeader() const = 0;
    virtual std::string buildPage(const std::string& item) const = 0;
    virtual std::string buildFooter() const = 0;
};

class Director {
public:
    DocumentParts buildDocument(const DocumentBuilder& builder,
                                const std::vector<std::string>& items) const {
        DocumentParts document;
        document.header = builder.buildHeader();
        for (const auto& item : items) document.pages.push_back(builder.buildPage(item));
        document.footer = builder.buildFooter();
        return document;
    }
};

struct HtmlBuilder final : DocumentBuilder {
    std::string buildHeader() const override { return "<article>"; }
    std::string buildPage(const std::string& item) const override {
        return "<p>" + item + "</p>";
    }
    std::string buildFooter() const override { return "</article>"; }
};

struct MarkdownBuilder final : DocumentBuilder {
    std::string buildHeader() const override { return "# Report\n\n"; }
    std::string buildPage(const std::string& item) const override {
        return "- " + item + "\n";
    }
    std::string buildFooter() const override { return "\n---"; }
};

int main() {
    Director director;
    const auto html = director.buildDocument(HtmlBuilder{}, topics);
    const auto markdown = director.buildDocument(MarkdownBuilder{}, topics);
    checkReport(html, expectedHtml);
    checkReport(markdown, expectedMarkdown);
}
