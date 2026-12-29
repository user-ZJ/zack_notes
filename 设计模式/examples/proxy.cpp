#include <iostream>
#include <memory>
#include <string>
#include <utility>

class Image {
public:
    virtual ~Image() = default;
    virtual void display() = 0;
};

struct Stats {
    int loads = 0;
    int displays = 0;
};

class RealImage final : public Image {
public:
    RealImage(std::string file, Stats& stats) : file_(std::move(file)), stats_(stats) {
        ++stats_.loads;  // 用计数与日志模拟读盘
        std::cout << "load " << file_ << '\n';
    }

    void display() override {
        ++stats_.displays;
        std::cout << "display " << file_ << '\n';
    }

private:
    std::string file_;
    Stats& stats_;
};

class ProxyImage final : public Image {
public:
    ProxyImage(std::string file, Stats& stats) : file_(std::move(file)), stats_(stats) {}

    void display() override {
        if (!real_) {
            real_ = std::make_unique<RealImage>(file_, stats_);
        }
        real_->display();
    }

private:
    std::string file_;
    Stats& stats_;
    std::unique_ptr<RealImage> real_;
};

int main() {
    Stats stats;
    std::unique_ptr<Image> image = std::make_unique<ProxyImage>("photo.jpg", stats);
    if (stats.loads != 0) return 1;
    image->display();
    if (stats.loads != 1 || stats.displays != 1) return 1;
    image->display();
    if (stats.loads != 1 || stats.displays != 2) return 1;
}
