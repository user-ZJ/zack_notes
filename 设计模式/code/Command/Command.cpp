// 宏命令既能容纳其他命令，又能作为普通命令交给调用方。
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct Command {
    virtual void execute() = 0;
    virtual ~Command() = default;
};

struct Editor {
    std::string text;
    std::string clipboard;
};

class CopyCommand final : public Command {
    Editor& editor_;
public:
    explicit CopyCommand(Editor& editor) : editor_(editor) {}
    void execute() override { editor_.clipboard = editor_.text; }
};

class CutCommand final : public Command {
    Editor& editor_;
public:
    explicit CutCommand(Editor& editor) : editor_(editor) {}
    void execute() override {
        editor_.clipboard = std::exchange(editor_.text, "");
    }
};

class PasteCommand final : public Command {
    Editor& editor_;
public:
    explicit PasteCommand(Editor& editor) : editor_(editor) {}
    void execute() override { editor_.text += editor_.clipboard; }
};

class MacroCommand final : public Command {
    std::vector<std::unique_ptr<Command>> commands_;
public:
    void addCommand(std::unique_ptr<Command> command) {
        if (command) commands_.push_back(std::move(command));
    }
    void execute() override {
        for (auto& command : commands_) command->execute();
    }
};

void process(Command& command) { command.execute(); }

int main() {
    Editor editor{"test", ""};
    MacroCommand duplicate;
    duplicate.addCommand(std::make_unique<CopyCommand>(editor));
    duplicate.addCommand(std::make_unique<PasteCommand>(editor));
    process(duplicate);
    std::cout << editor.text << '\n';
    CutCommand cut(editor);
    process(cut);
    return editor.text.empty() && editor.clipboard == "testtest" ? 0 : 1;
}
