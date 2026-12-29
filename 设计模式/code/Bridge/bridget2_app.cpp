#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

using namespace std;

//实现
class MessagerImp {
public:
    virtual void PlaySound()=0;
    virtual void DrawShape()=0;
    virtual void WriteText()=0;
    virtual void Connect()=0;

    virtual ~MessagerImp(){}
};

//抽象
class Messager{
protected:
    unique_ptr<MessagerImp> pmb;  // 持有运行时传入的平台实现
public:

    explicit Messager(unique_ptr<MessagerImp> platform) : pmb(std::move(platform)) {
        if (!pmb) {
            throw invalid_argument("missing platform");
        }
    }

    virtual void Login(const string& username)=0;
    virtual void SendMessage(const string& message)=0;
    virtual void SendPicture(const string& path)=0;

    virtual ~Messager(){}
};

// 两个接口加 n 个平台实现和 m 个业务版本，本例共 2+2+2=6 个类。

//平台实现: n
class PCMessager : public MessagerImp{
public:

    void PlaySound() override{

       cout<<"PC Play Sound"<<endl;
    }
    void DrawShape() override{
        cout<<"PC Draw Shape"<<endl;
    }
    void WriteText() override{
        cout<<"PC Write Text"<<endl;
    }
    void Connect() override{
        cout<<"PC Connect"<<endl;
    }
};

class MobileMessager : public MessagerImp{
public:

     void PlaySound() override{

       cout<<"Mobile Play Sound"<<endl;
    }
    void DrawShape() override{
        cout<<"Mobile Draw Shape"<<endl;
    }
    void WriteText() override{
        cout<<"Mobile Write Text"<<endl;
    }
    void Connect() override{
        cout<<"Mobile Connect"<<endl;
    }
};

//业务抽象:m
class MessagerLite : public  Messager{

public:

    MessagerLite(unique_ptr<MessagerImp> _pmb):Messager(std::move(_pmb))
    {

    }

    void Login(const string& username) override{

        cout << "Lite Login: " << username << endl;
        pmb->Connect();

    }
    void SendMessage(const string& message) override{

        cout << "Lite Send Message: " << message << endl;
        pmb->WriteText();

    }
    void SendPicture(const string& path) override{

        cout << "Lite Send Picture: " << path << endl;
        pmb->DrawShape();

    }
};

class MessagerPerfect :public  Messager {

public:

    MessagerPerfect(unique_ptr<MessagerImp> _pmb):Messager(std::move(_pmb))
    {

    }

    void Login(const string& username) override{

        pmb->Connect();
        pmb->PlaySound();
        cout << "Perfect Login: " << username << endl;
    }
    void SendMessage(const string& message) override{

        pmb->WriteText();
        pmb->PlaySound();
        cout << "Perfect Send Message: " << message << endl;
    }
    void SendPicture(const string& path) override{

        pmb->DrawShape();
        pmb->PlaySound();
        cout << "Perfect Send Picture: " << path << endl;
    }
};

int main(){
        //运行时装配

        unique_ptr<Messager> pMsg=
            std::make_unique<MessagerPerfect>(make_unique<MobileMessager>());

        pMsg->Login("jason"s);
        cout<<"---"<<endl;
        pMsg->SendMessage("hello"s);
        cout<<"---"<<endl;
        pMsg->SendPicture("/smile.jpg");

}
