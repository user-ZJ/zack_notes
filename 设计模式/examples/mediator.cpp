#include <iostream>
#include <map>
#include <string>

class ChatRoom;

class User {
    ChatRoom& room_;
    std::string name_;
    std::string lastMessage_;

public:
    User(ChatRoom& room, const std::string& name) : room_(room), name_(name) {}

    bool send(const std::string& to, const std::string& text);

    void receive(const std::string& from, const std::string& text) {
        lastMessage_ = from + ": " + text;
        std::cout << name_ << " received " << lastMessage_ << '\n';
    }

    const std::string& lastMessage() const { return lastMessage_; }
};

class ChatRoom {
    std::map<std::string, User> users_;

public:
    ChatRoom() = default;
    ChatRoom(const ChatRoom&) = delete;
    ChatRoom& operator=(const ChatRoom&) = delete;

    User& join(const std::string& name) {
        return users_.try_emplace(name, *this, name).first->second;
    }

    bool deliver(const std::string& from, const std::string& to,
                 const std::string& text) {
        const auto it = users_.find(to);
        if (it == users_.end()) return false;
        it->second.receive(from, text);
        return true;
    }
};

bool User::send(const std::string& to, const std::string& text) {
    return room_.deliver(name_, to, text);
}

int main() {
    ChatRoom room;
    User& robert = room.join("Robert");
    User& john = room.join("John");
    if (!robert.send("John", "Hi!")) return 1;
    if (!john.send("Robert", "Hello!")) return 1;
    if (robert.send("Unknown", "Hi!")) return 1;

    return john.lastMessage() == "Robert: Hi!" &&
           robert.lastMessage() == "John: Hello!" ? 0 : 1;
}
