#include "EmployeeDB.h"
#include <memory>

// 第三步，一次只选择一个驱动工厂，配套关系由该工厂维护。
struct IDBFactory {
    virtual ~IDBFactory() = default;
    virtual std::unique_ptr<IDBConnection> createConnection() const = 0;
    virtual std::unique_ptr<IDBCommand> createCommand() const = 0;
    virtual std::unique_ptr<IDataReader> createReader() const = 0;
};

struct SqlDBFactory final : IDBFactory {
    std::unique_ptr<IDBConnection> createConnection() const override {
        return std::make_unique<SqlConnection>();
    }
    std::unique_ptr<IDBCommand> createCommand() const override {
        return std::make_unique<SqlCommand>();
    }
    std::unique_ptr<IDataReader> createReader() const override {
        return std::make_unique<SqlDataReader>();
    }
};

struct OracleDBFactory final : IDBFactory {
    std::unique_ptr<IDBConnection> createConnection() const override {
        return std::make_unique<OracleConnection>();
    }
    std::unique_ptr<IDBCommand> createCommand() const override {
        return std::make_unique<OracleCommand>();
    }
    std::unique_ptr<IDataReader> createReader() const override {
        return std::make_unique<OracleDataReader>();
    }
};

class EmployeeDAO {
    const IDBFactory& factory;

public:
    explicit EmployeeDAO(const IDBFactory& f) : factory(f) {}

    std::vector<std::string> getActiveEmployees() const {
        auto connection = factory.createConnection();
        auto command = factory.createCommand();
        auto reader = factory.createReader();
        return reader->readNames(*connection, *command);
    }
};

int main() {
    SqlDBFactory sql;
    OracleDBFactory oracle;
    checkNames(EmployeeDAO(sql).getActiveEmployees(), "Alice");
    checkNames(EmployeeDAO(oracle).getActiveEmployees(), "David");
}
