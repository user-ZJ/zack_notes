#include "DocumentParts.h"

// 第二步，构造完成后调用模板方法，统一构建顺序。产品子类仍负责格式化。
class Document : public DocumentParts {
protected:
    virtual std::string buildHeader() const = 0;
    virtual std::string buildPage(const std::string& item) const = 0;
    virtual std::string buildFooter() const = 0;

public:
    virtual ~Document() = default;

    void buildDocument(const std::vector<std::string>& items) {
        header = buildHeader();
        pages.clear();
        for (const auto& item : items) pages.push_back(buildPage(item));
        footer = buildFooter();
    }
};

struct HTMLDocument final : Document {
    std::string buildHeader() const override { return "<article>"; }
    std::string buildPage(const std::string& item) const override {
        return "<p>" + item + "</p>";
    }
    std::string buildFooter() const override { return "</article>"; }
};

struct MarkdownDocument final : Document {
    std::string buildHeader() const override { return "# Report\n\n"; }
    std::string buildPage(const std::string& item) const override {
        return "- " + item + "\n";
    }
    std::string buildFooter() const override { return "\n---"; }
};

int main() {
    HTMLDocument html;
    MarkdownDocument markdown;
    html.buildDocument(topics);
    markdown.buildDocument(topics);
    checkReport(html, expectedHtml);
    checkReport(markdown, expectedMarkdown);
}
