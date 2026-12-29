#include "ExampleStreams.h"
#include <memory>
#include <stdexcept>

// 版本三：把所有权和默认转发提取到共同基类，具体装饰器只重写要扩展的操作。
class DecoratorStream : public Stream {
public:
    explicit DecoratorStream(std::unique_ptr<Stream> inner) : inner_(std::move(inner)) {
        if (!inner_) {
            throw std::invalid_argument("missing stream");
        }
    }
    char Read(std::size_t index) override { return inner_->Read(index); }
    void Seek(std::size_t position) override { inner_->Seek(position); }
    void Write(char data) override { inner_->Write(data); }

private:
    std::unique_ptr<Stream> inner_;
};

class CryptoStream : public DecoratorStream {
public:
    using DecoratorStream::DecoratorStream;

    char Read(std::size_t index) override {
        std::cout << "crypto layer: read\n";
        return DecoratorStream::Read(index);
    }
    void Write(char data) override {
        std::cout << "crypto layer: write\n";
        DecoratorStream::Write(data);
    }
};

class BufferedStream : public DecoratorStream {
public:
    using DecoratorStream::DecoratorStream;

    char Read(std::size_t index) override {
        return cache_.get(index, [&] { return DecoratorStream::Read(index); });
    }
    void Write(char data) override {
        cache_.clear();
        DecoratorStream::Write(data);
    }

private:
    ReadCache cache_;
};

std::unique_ptr<Stream> makeStream(bool useBuffer) {
    std::unique_ptr<Stream> stream = std::make_unique<FileStream>();
    stream = std::make_unique<CryptoStream>(std::move(stream));
    if (useBuffer) {
        stream = std::make_unique<BufferedStream>(std::move(stream));
    }
    return stream;
}

int main() {
    // 缓冲在最外层时，命中缓存的请求不会进入内层。
    auto buffered = makeStream(true);
    auto unbuffered = makeStream(false);
    return exercise(*buffered) && exercise(*unbuffered) ? 0 : 1;
}
