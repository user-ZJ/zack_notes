#include "EmployeeDB.h"

// 第一步，数据访问层直接构造 MySQL 的连接、命令和读取器。
class EmployeeDAO {
public:
    std::vector<std::string> getActiveEmployees() const {
        SqlConnection connection;
        SqlCommand command;
        SqlDataReader reader;
        return reader.readNames(connection, command);
    }
};

int main() {
    EmployeeDAO dao;
    checkNames(dao.getActiveEmployees(), "Alice");
}
