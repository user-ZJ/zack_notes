#include "EmployeeDB.h"
#include <memory>

// 第二步，三种产品分别有自己的工厂，使用者必须自己保证它们配套。
template<class Product>
struct Factory {
    virtual ~Factory() = default;
    virtual std::unique_ptr<Product> create() const = 0;
};

template<class Product, class Concrete>
struct ConcreteFactory final : Factory<Product> {
    std::unique_ptr<Product> create() const override {
        return std::make_unique<Concrete>();
    }
};

class EmployeeDAO {
    const Factory<IDBConnection>& connections;
    const Factory<IDBCommand>& commands;
    const Factory<IDataReader>& readers;

public:
    EmployeeDAO(const Factory<IDBConnection>& c, const Factory<IDBCommand>& q,
                const Factory<IDataReader>& r)
        : connections(c), commands(q), readers(r) {}

    std::vector<std::string> getActiveEmployees() const {
        auto connection = connections.create();
        auto command = commands.create();
        auto reader = readers.create();
        return reader->readNames(*connection, *command);
    }
};

int main() {
    ConcreteFactory<IDBConnection, SqlConnection> sqlConnections;
    ConcreteFactory<IDBCommand, SqlCommand> sqlCommands;
    ConcreteFactory<IDataReader, SqlDataReader> sqlReaders;
    EmployeeDAO sql(sqlConnections, sqlCommands, sqlReaders);
    checkNames(sql.getActiveEmployees(), "Alice");

    // 配错工厂仍能编译，只有执行查询时才发现读取器不匹配。
    ConcreteFactory<IDataReader, OracleDataReader> oracleReaders;
    EmployeeDAO mixed(sqlConnections, sqlCommands, oracleReaders);
    try {
        mixed.getActiveEmployees();
        return 1;
    } catch (const std::invalid_argument& error) {
        std::cout << "Rejected mixed drivers: " << error.what() << '\n';
    }
}
