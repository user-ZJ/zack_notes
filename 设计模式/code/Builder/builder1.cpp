#include "DocumentParts.h"

// 第一步，在两个具体文档的构造函数里分别装配。不能直接在基类构造函数
// 里调用纯虚构建步骤，此时派生部分尚未构造，虚调用不会分派到派生类。
struct HTMLDocument : DocumentParts {
    explicit HTMLDocument(const std::vector<std::string>& items) {
        header = "<article>";
        for (const auto& item : items) pages.push_back("<p>" + item + "</p>");
        footer = "</article>";
    }
};

struct MarkdownDocument : DocumentParts {
    explicit MarkdownDocument(const std::vector<std::string>& items) {
        header = "# Report\n\n";
        for (const auto& item : items) pages.push_back("- " + item + "\n");
        footer = "\n---";
    }
};

int main() {
    checkReport(HTMLDocument(topics), expectedHtml);
    checkReport(MarkdownDocument(topics), expectedMarkdown);
}
