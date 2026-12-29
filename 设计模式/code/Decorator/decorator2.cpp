#include "ExampleStreams.h"
#include <memory>
#include <stdexcept>

// 版本二：按接口组合。两种装饰器可以接收任何 Stream，仍有重复的持有与转发逻辑。
class CryptoStream : public Stream {
public:
    explicit CryptoStream(std::unique_ptr<Stream> inner) : inner_(std::move(inner)) {
        if (!inner_) {
            throw std::invalid_argument("missing stream");
        }
    }

    char Read(std::size_t index) override {
        std::cout << "crypto layer: read\n";
        return inner_->Read(index);
    }
    void Seek(std::size_t position) override { inner_->Seek(position); }
    void Write(char data) override {
        std::cout << "crypto layer: write\n";
        inner_->Write(data);
    }

private:
    std::unique_ptr<Stream> inner_;
};

class BufferedStream : public Stream {
public:
    explicit BufferedStream(std::unique_ptr<Stream> inner) : inner_(std::move(inner)) {
        if (!inner_) {
            throw std::invalid_argument("missing stream");
        }
    }

    char Read(std::size_t index) override {
        return cache_.get(index, [&] { return inner_->Read(index); });
    }
    void Seek(std::size_t position) override { inner_->Seek(position); }
    void Write(char data) override {
        cache_.clear();
        inner_->Write(data);
    }

private:
    std::unique_ptr<Stream> inner_;
    ReadCache cache_;
};

int main() {
    auto buffered = std::make_unique<BufferedStream>(std::make_unique<FileStream>());
    CryptoStream both(std::move(buffered));
    CryptoStream network(std::make_unique<NetworkStream>());
    return exercise(both) && network.Read(0) == 'n' ? 0 : 1;
}
