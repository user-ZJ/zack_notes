#include <iostream>
#include <string>

class ISubject {
public:
    virtual ~ISubject() = default;
    virtual std::string process(const std::string& request) = 0;
};

// 服务端业务对象
class RealSubject final : public ISubject {
public:
    std::string process(const std::string& request) override {
        ++calls;
        return "processed: " + request;
    }

    int calls = 0;
};

// 用进程内通道模拟请求与响应，无需启动网络服务。
class LocalChannel {
public:
    explicit LocalChannel(ISubject& server) : server_(server) {}

    std::string send(const std::string& request) {
        return server_.process(request);
    }

private:
    ISubject& server_;
};

// 客户端代理在发送请求前先做本地校验，服务端仍应自行验证请求。
class SubjectProxy final : public ISubject {
public:
    explicit SubjectProxy(LocalChannel& channel) : channel_(channel) {}

    std::string process(const std::string& request) override {
        return request.empty() ? "empty request" : channel_.send(request);
    }

private:
    LocalChannel& channel_;
};

class ClientApp {
public:
    explicit ClientApp(ISubject& subject) : subject_(subject) {}

    std::string doTask(const std::string& task) {
        return subject_.process(task);
    }

private:
    ISubject& subject_;
};

int main() {
    RealSubject server;
    LocalChannel channel(server);
    SubjectProxy proxy(channel);
    ClientApp client(proxy);
    const auto invalid = client.doTask("");
    if (invalid != "empty request" || server.calls != 0) return 1;
    const auto result = client.doTask("export");
    if (result != "processed: export" || server.calls != 1) return 1;
    std::cout << invalid << '\n' << result << '\n';
}
