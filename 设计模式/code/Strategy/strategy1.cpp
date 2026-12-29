#include <iostream>
#include <sstream>
#include <string>
#include <vector>

enum class OutputFormat { Markdown, Html, Xml };

// 改造前：列表头、条目和列表尾都要判断一次格式。
class TextProcessor {
    std::ostringstream oss;
    OutputFormat format = OutputFormat::Markdown;

public:
    void clear() {
        oss.str("");
        oss.clear();
    }

    void append_list(const std::vector<std::string>& items) {
        if (format == OutputFormat::Html) oss << "<ul>\n";
        else if (format == OutputFormat::Xml) oss << "<list>\n";

        for (const auto& item : items) {
            if (format == OutputFormat::Html) oss << "<li>" << item << "</li>\n";
            else if (format == OutputFormat::Xml) oss << "<item>" << item << "</item>\n";
            else oss << "* " << item << '\n';
        }

        if (format == OutputFormat::Html) oss << "</ul>\n";
        else if (format == OutputFormat::Xml) oss << "</list>\n";
    }

    void set_output_format(OutputFormat value) { format = value; }
    std::string str() const { return oss.str(); }
};

int main() {
    TextProcessor tp;
    const std::vector<std::string> items{"Software", "Design", "Pattern"};
    for (auto format : {OutputFormat::Markdown, OutputFormat::Html, OutputFormat::Xml}) {
        tp.clear();
        tp.set_output_format(format);
        tp.append_list(items);
        std::cout << tp.str();
    }
    return tp.str() == "<list>\n<item>Software</item>\n<item>Design</item>\n"
                       "<item>Pattern</item>\n</list>\n" ? 0 : 1;
}
