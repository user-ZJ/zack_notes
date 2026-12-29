#include "ExampleStreams.h"

// 版本一：每个数据源都要派生专用的扩展类。
// 若 n 种源都支持 m 项独立开关，固定顺序下就有 n * 2^m 种组合（含基础类）。
class CryptoFileStream : public FileStream {
public:
    char Read(std::size_t index) override {
        std::cout << "crypto layer: read\n";
        return FileStream::Read(index);
    }
    void Write(char data) override {
        std::cout << "crypto layer: write\n";
        FileStream::Write(data);
    }
};

// 换成网络流时，只改变了转发目标，仍要重复同样的扩展。
class CryptoNetworkStream : public NetworkStream {
public:
    char Read(std::size_t index) override {
        std::cout << "crypto layer: read\n";
        return NetworkStream::Read(index);
    }
    void Write(char data) override {
        std::cout << "crypto layer: write\n";
        NetworkStream::Write(data);
    }
};

class BufferedFileStream : public FileStream {
public:
    char Read(std::size_t index) override {
        return cache_.get(index, [&] { return FileStream::Read(index); });
    }
    void Write(char data) override {
        cache_.clear();
        FileStream::Write(data);
    }

private:
    ReadCache cache_;
};

// 两项功能同时启用时又需要一个类型。
class CryptoBufferedFileStream : public BufferedFileStream {
public:
    char Read(std::size_t index) override {
        std::cout << "crypto layer: read\n";
        return BufferedFileStream::Read(index);
    }
    void Write(char data) override {
        std::cout << "crypto layer: write\n";
        BufferedFileStream::Write(data);
    }
};

int main() {
    FileStream file;
    CryptoFileStream crypto;
    BufferedFileStream buffered;
    CryptoBufferedFileStream both;
    CryptoNetworkStream network;
    return exercise(file) && exercise(crypto) && exercise(buffered) && exercise(both)
           && network.Read(0) == 'n' ? 0 : 1;
}
