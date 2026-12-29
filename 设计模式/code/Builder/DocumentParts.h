#pragma once

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct DocumentParts {
    std::string header;
    std::vector<std::string> pages;
    std::string footer;

    std::string render() const {
        std::string result = header;
        for (const auto& page : pages) result += page;
        return result + footer;
    }
};

inline void checkReport(const DocumentParts& document, const std::string& expected) {
    if (document.pages.size() != 2 || document.render() != expected) {
        throw std::logic_error("invalid document");
    }
    std::cout << document.render() << '\n';
}

inline const std::vector<std::string> topics{"Design", "Patterns"};
inline const std::string expectedHtml = "<article><p>Design</p><p>Patterns</p></article>";
inline const std::string expectedMarkdown = "# Report\n\n- Design\n- Patterns\n\n---";
