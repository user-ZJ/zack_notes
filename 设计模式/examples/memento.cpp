#include <cstddef>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

class Editor {
    std::string text_;
    std::size_t cursor_ = 0;
public:
    // 历史记录能保存和移动快照，只有 Editor 能读写快照的内容。
    class Snapshot {
        friend class Editor;
        std::string text_;
        std::size_t cursor_;
        Snapshot(const std::string& text, std::size_t cursor)
            : text_(text), cursor_(cursor) {}
    };

    void insert(const std::string& s) {
        text_.insert(cursor_, s);
        cursor_ += s.size();
    }
    void home() { cursor_ = 0; }
    const std::string& text() const { return text_; }

    Snapshot save() const { return {text_, cursor_}; }
    void restore(Snapshot snapshot) {
        text_ = std::move(snapshot.text_);
        cursor_ = snapshot.cursor_;
    }
};

class History {
    Editor& editor_;
    std::vector<Editor::Snapshot> undo_;
public:
    explicit History(Editor& editor) : editor_(editor) {}
    void checkpoint() { undo_.push_back(editor_.save()); }
    bool undo() {
        if (undo_.empty()) return false;
        editor_.restore(std::move(undo_.back()));
        undo_.pop_back();
        return true;
    }
};

int main() {
    Editor editor;
    History history(editor);
    editor.insert("cat");
    history.checkpoint();
    editor.home();
    editor.insert("a ");
    history.checkpoint();
    editor.insert("black ");
    std::cout << editor.text() << '\n';
    if (!history.undo() || editor.text() != "a cat") return 1;
    std::cout << editor.text() << '\n';
    if (!history.undo() || history.undo()) return 1;
    editor.insert("!");  // 恢复后的光标应位于 cat 之后
    std::cout << editor.text() << '\n';
    return editor.text() == "cat!" ? 0 : 1;
}
