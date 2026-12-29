// 用日志演示各层的调用顺序，示例不进行实际加密或网络通信。
#include <iostream>
using namespace std;

class Stream  {
 public:
    virtual ~Stream() = default;
    virtual void Read(int)
    {
          cout<<"Stream.Read()"<<endl;
    }

    virtual void Seek(int)
    {
          cout<<"Stream.Seek()"<<endl;
    }
    virtual void Write(char)
    {
        cout<<"Stream.Write()"<<endl;
    }
};

//1+m+n

class FileStream: public Stream{
public:

    void Read(int) override
    {
          cout<<"FileStream.Read()"<<endl;
    }

    void Seek(int) override
    {
          cout<<"FileStream.Seek()"<<endl;
    }
    void Write(char) override
    {
        cout<<"FileStream.Write()"<<endl;
    }

    void close()
    {

    }

};

class NetworkStream :public Stream{
public:

     void Read(int) override
    {
          cout<<"NetworkStream.Read()"<<endl;
    }

    void Seek(int) override
    {
          cout<<"NetworkStream.Seek()"<<endl;
    }
    void Write(char) override
    {
        cout<<"NetworkStream.Write()"<<endl;
    }

};

class MemoryStream :public Stream{
public:

    void Read(int) override
    {
          cout<<"MemoryStream.Read()"<<endl;
    }

    void Seek(int) override
    {
          cout<<"MemoryStream.Seek()"<<endl;
    }
    void Write(char) override
    {
        cout<<"MemoryStream.Write()"<<endl;
    }

};

template<typename StreamType>
class CryptoStream : public StreamType{
public:

     void Read(int number) override  {

        cout<<"Read 加密..."<<endl;

        StreamType::Read(number);
    }
     void Seek(int position)  override  {

        cout<<"Seek 加密..."<<endl;

        StreamType::Seek(position);

    }
     void Write(char data)  override {

        cout<<"Write 加密..."<<endl;

        StreamType::Write(data);

    }
};

template<typename StreamType>
class BufferedStream :public StreamType{
public:
     void Read(int number) override  {

        cout<<"Read 缓存..."<<endl;

        StreamType::Read(number);
    }
     void Seek(int position) override  {

        cout<<"Seek 缓存..."<<endl;

        StreamType::Seek(position);

    }
     void Write(char data) override  {

        cout<<"Write 缓存..."<<endl;

        StreamType::Write(data);

    }
};

int main()
{
    CryptoStream<BufferedStream<NetworkStream>> stream;

    stream.Read(300);
    stream.Seek(100);
    stream.Write('a');

}
