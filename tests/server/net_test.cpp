// Who may reach the server (src/server/net.hpp): the name in a Host header, the names it answers to, web pages'
// origins, API keys, and the config's lists of them (CPU only; no connection is made).
#include "check.hpp"
#include "net.hpp"

#include <cstdio>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using lamina::json;
using Names = std::vector<std::string>;

namespace {

/// `call` refuses its value (std::invalid_argument)
bool refused(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void hosts() {
    using lamina::host_name;
    CHECK(host_name("Example.com:8080") == "example.com" && host_name(" pc.local. ") == "pc.local");
    CHECK(host_name("[::1]:8095") == "::1" && host_name("[FE80::1]") == "fe80::1" && host_name("fe80::1") == "fe80::1");
    for (const char* bad : {"", "a:b", "a:", "a b", "a/b", "[::1", "[::1]x", "[::1]:x", "user@host", "..."})
        CHECK(host_name(bad).empty());

    CHECK(lamina::name_in("a.example.com", {".example.com"}) && lamina::name_in("example.com", {".example.com"}));
    CHECK(!lamina::name_in("badexample.com", {".example.com"}) && !lamina::name_in("a.example.com", {"example.com"}));

    // a URL that opens on this computer: every address by the loopback one, an IPv6 address in brackets
    using lamina::local_url_host;
    for (const char* every : {"", "0.0.0.0", "::", "[::]"}) CHECK(local_url_host(every) == "127.0.0.1");
    CHECK(local_url_host("::1") == "[::1]" && local_url_host("[::1]") == "[::1]");
    CHECK(local_url_host("192.168.1.5") == "192.168.1.5" && local_url_host("localhost") == "localhost");

    // DNS rebinding: an address, this computer's names and the configured ones pass, another name does not
    const std::set<std::string> names =
        lamina::host_names_for("127.0.0.1", {"lamina.example.com", ".lab"}, {"https://chat.example.com:8443"});
    for (const char* ok : {"", "127.0.0.1:8080", "192.168.1.7", "[::1]:80", "LOCALHOST:8080", "app.localhost",
                           "lamina.example.com", "x.lab", "lab:80", "chat.example.com"})
        CHECK(lamina::host_allowed(ok, names, false));
    for (const char* no :
         {"evil.example.com", "example.com", "localhost.evil.com", "lamina.example.com.evil.com", "a b"}) {
        CHECK(!lamina::host_allowed(no, names, false));
        CHECK(lamina::host_allowed(no, names, true));   // allowed_hosts "*"
    }
    CHECK(names.count("host.docker.internal") == 0);   // (a server for this computer alone)
    CHECK(lamina::host_names_for("0.0.0.0", {}, {}).count("host.docker.internal") == 1);

    using lamina::allowed_hosts_of;
    CHECK((allowed_hosts_of("https://Lamina.example.com:81/x", " b.lan , ,*") ==
           Names{"lamina.example.com", "b.lan", "*"}));
    CHECK((allowed_hosts_of(json{".Example.com", "b", "B"}, "") == Names{".example.com", "b"}));
    CHECK(allowed_hosts_of(nullptr, "").empty() && allowed_hosts_of("", "").empty());
    for (const json& bad : {json(5), json{"a", 5}, json("a b"), json("https://")})
        CHECK(refused([&] { allowed_hosts_of(bad, ""); }));
}

void origins() {
    const std::set<std::string> names = {"lamina.lan", ".example.com"};
    const auto allowed = [&](const char* origin, const std::vector<std::string>& listed = {}) {
        return lamina::origin_allowed(origin, "192.168.1.7:8080", names, listed);
    };
    for (const char* ok : {"http://192.168.1.7:8080", "http://localhost:3000", "https://127.0.0.1", "http://[::1]:5173",
                           "http://app.localhost", "http://lamina.lan", "https://chat.example.com",
                           "chrome-extension://abcdef", "app://obsidian.md"})   // (no web site sends an app's origin)
        CHECK(allowed(ok));
    for (const char* no : {"null", "", "http://192.168.1.8:8080", "http://192.168.1.7:81", "https://evil.com",
                           "https://badexample.com", "://x", "http://"})
        CHECK(!allowed(no));
    CHECK(allowed("https://evil.com/", {"https://evil.com"}) && allowed("null", {"*"}));

    using lamina::origins_of;
    CHECK((origins_of("https://a.example.com/", "cors_origins", true) == Names{"https://a.example.com"}));
    CHECK((origins_of(json{"*", "http://b:81"}, "cors_origins", true) == Names{"*", "http://b:81"}));
    CHECK(origins_of(nullptr, "k", true).empty() && origins_of("", "k", true).empty() &&
          origins_of(json::array(), "k", true).empty());
    CHECK(refused([] { origins_of("*", "trusted_origins", false); }));
    for (const json& bad :
         {json("a.example.com"), json("ftp://a"), json("https://a/b"), json("https://*.a"), json(1), json{1}})
        CHECK(refused([&] { origins_of(bad, "cors_origins", true); }));
}

void keys() {
    using lamina::key_matches;
    CHECK((lamina::key_list(" a , b,,") == Names{"a", "b"}) && (lamina::key_list(json{"a,b", 5}) == Names{"a,b", "5"}));
    CHECK(lamina::key_list(nullptr).empty() && lamina::key_list("").empty());
    CHECK(key_matches("b", "a,b") && !key_matches("a,b", "a,b") && key_matches("a,b", json{"a,b"}));
    for (const char* wrong : {"", "A", "a ", "ab", "aa"}) CHECK(!key_matches(wrong, "a"));
    CHECK(!key_matches("", "") && !key_matches("", nullptr));
    CHECK(key_matches("cl\xC3\xA9", "cl\xC3\xA9") && key_matches("cl\xE9", "cl\xC3\xA9"));   // UTF-8, Latin-1
    CHECK(!key_matches("cl?", "cl\xE2\x82\xAC"));   // (a key Latin-1 does not hold)

    CHECK(lamina::api_key_of(" k\n") == "k" && lamina::api_key_of(nullptr) == "" && lamina::api_key_of(5) == "5");
    CHECK((lamina::api_key_of(json{" a ", "b"}) == json{"a", "b"}));
    for (const json& bad : {json(" , "), json(" "), json::array(), json{"a", " "}})
        CHECK(refused([&] { lamina::api_key_of(bad); }));
}

}   // namespace

int main() {
    hosts();
    origins();
    keys();
    if (fails) return 1;
    std::printf("net_test: ok\n");
    return 0;
}
