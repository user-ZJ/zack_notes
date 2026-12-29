#pragma once

#include <cstddef>
#include <iostream>
#include <optional>
#include <string>
#include <utility>

class Stream {
public:
    virtual ~Stream() = default;
    virtual char Read(std::size_t index) = 0;
    virtual void Seek(std::size_t position) = 0;
    virtual void Write(char data) = 0;
};

// 用内存中的样本模拟三种数据源。Read 按下标读取，Seek 设置下次写入的位置。
class MemoryStream : public Stream {
public:
    explicit MemoryStream(std::string data = "memory") : data_(std::move(data)) {}

    char Read(std::size_t index) override {
        std::cout << "source read " << index << '\n';
        return data_.at(index);
    }
    void Seek(std::size_t position) override { position_ = position; }
    void Write(char data) override {
        data_.at(position_) = data;
        ++position_;
    }

private:
    std::string data_;
    std::size_t position_ = 0;
};

class FileStream : public MemoryStream {
public:
    FileStream() : MemoryStream("file") {}
};

class NetworkStream : public MemoryStream {
public:
    NetworkStream() : MemoryStream("network") {}
};

// 缓存最近一次读取，写入时由包装者清空缓存。
class ReadCache {
public:
    template <typename Fetch>
    char get(std::size_t index, Fetch fetch) {
        if (entry_ && entry_->first == index) {
            std::cout << "cache hit " << index << '\n';
        } else {
            entry_ = std::make_pair(index, fetch());
        }
        return entry_->second;
    }

    void clear() { entry_.reset(); }

private:
    std::optional<std::pair<std::size_t, char>> entry_;
};

// 三个版本执行相同测试。Crypto 层只记录调用顺序，不对数据做真实加密。
inline bool exercise(Stream& stream) {
    const char first = stream.Read(0);
    const char second = stream.Read(0);
    stream.Seek(0);
    stream.Write('F');
    const char after = stream.Read(0);
    std::cout << first << " -> " << after << '\n';
    return first == 'f' && second == first && after == 'F';
}
