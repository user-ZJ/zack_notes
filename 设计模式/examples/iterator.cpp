#include <algorithm>
#include <cstddef>
#include <iostream>
#include <iterator>
#include <initializer_list>
#include <vector>

class Playlist {
    std::vector<int> tracks_;  // 正数为可播放的曲目编号，0 表示已下架
public:
    Playlist(std::initializer_list<int> tracks) : tracks_(tracks) {}

    class Iterator {
        using Pos = std::vector<int>::const_iterator;
        Pos pos_{}, end_{};
        void skip_removed() {
            while (pos_ != end_ && *pos_ == 0) ++pos_;
        }
    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = int;
        using difference_type = std::ptrdiff_t;
        using pointer = const int*;
        using reference = const int&;

        Iterator() = default;
        Iterator(Pos pos, Pos end) : pos_(pos), end_(end) { skip_removed(); }
        reference operator*() const { return *pos_; }
        pointer operator->() const { return &*pos_; }
        Iterator& operator++() {
            ++pos_;
            skip_removed();
            return *this;
        }
        Iterator operator++(int) { auto old = *this; ++*this; return old; }
        bool operator==(const Iterator& other) const { return pos_ == other.pos_; }
        bool operator!=(const Iterator& other) const { return !(*this == other); }
    };

    Iterator begin() const { return {tracks_.begin(), tracks_.end()}; }
    Iterator end() const { return {tracks_.end(), tracks_.end()}; }
};

int main() {
    const Playlist playlist{0, 7, 0, 0, 12, 0};
    const Playlist empty{0, 0};
    if (empty.begin() != empty.end()) return 1;

    auto a = playlist.begin();
    auto b = a;
    if (*a++ != 7 || *b != 7 || *a != 12) return 1;
    for (int id : playlist) std::cout << "track " << id << '\n';

    const std::vector<int> expected{7, 12};
    return std::equal(playlist.begin(), playlist.end(),
                      expected.begin(), expected.end()) ? 0 : 1;
}
