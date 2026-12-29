#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

class Exporter {
public:
    virtual ~Exporter() = default;
    virtual std::string encode(int x, int y) const = 0;
};

class Csv final : public Exporter {
public:
    std::string encode(int x, int y) const override {
        return std::to_string(x) + "," + std::to_string(y);
    }
};

class Json final : public Exporter {
public:
    std::string encode(int x, int y) const override {
        return R"({"x":)" + std::to_string(x) + R"(,"y":)" + std::to_string(y) + "}";
    }
};

class Registry {
public:
    bool add(const std::string& key, std::unique_ptr<Exporter> exporter) {
        if (key.empty() || !exporter) {
            return false;
        }
        return entries_.try_emplace(key, std::move(exporter)).second;
    }

    const Exporter* find(const std::string& key) const {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : it->second.get();
    }

private:
    std::unordered_map<std::string, std::unique_ptr<Exporter>> entries_;
};

std::string exportPoint(const Registry& formats, const std::string& key) {
    const auto* exporter = formats.find(key);
    return exporter ? exporter->encode(3, 5) : "unknown format: " + key;
}

int main() {
    Registry formats;
    if (!formats.add("csv", std::make_unique<Csv>()) ||
        !formats.add("json", std::make_unique<Json>())) {
        return 1;
    }

    // 重名注册失败，原来的 CSV 导出器仍可用。
    if (formats.add("csv", std::make_unique<Json>())) {
        return 1;
    }
    if (exportPoint(formats, "csv") != "3,5") return 1;
    if (exportPoint(formats, "json") != R"({"x":3,"y":5})") return 1;
    if (formats.find("xml") != nullptr) return 1;
    for (const auto* key : {"csv", "json", "xml"}) {
        std::cout << exportPoint(formats, key) << '\n';
    }
}
