#include <cstddef>
#include <iostream>
#include <sstream>
#include <string>

class LineProcessor {
public:
    virtual ~LineProcessor() = default;

    // 模板方法固定读取、过滤、处理和收尾的顺序。
    void run(std::istream& input) {
        std::size_t count = 0;
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty()) continue;
            process(line);
            ++count;
        }
        finish(count);
    }

private:
    virtual void process(const std::string& line) = 0; // 子类必须实现
    virtual void finish(std::size_t) {}               // 可选钩子
};

class ErrorReport final : public LineProcessor {
    std::size_t errors_ = 0;
    std::string summary_;

    void process(const std::string& line) override {
        if (line.find("ERROR ") == 0) ++errors_;
    }

    void finish(std::size_t count) override {
        summary_ = "lines=" + std::to_string(count)
                 + ", errors=" + std::to_string(errors_);
        errors_ = 0;
    }

public:
    const std::string& summary() const { return summary_; }
};

int main() {
    ErrorReport report;
    std::istringstream input("INFO start\n\nERROR timeout\nINFO stop\n");
    report.run(input);
    std::cout << report.summary() << '\n';
    if (report.summary() != "lines=3, errors=1") return 1;

    std::istringstream empty("");
    report.run(empty);
    return report.summary() == "lines=0, errors=0" ? 0 : 1;
}
