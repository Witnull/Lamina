// HTTP dates and a stored reply's freshness (src/server/http_client.hpp: http_date, http_fresh_seconds): the three
// date forms, RFC 9111's max-age, Expires less Date, Age, no-cache and no-store, invalid and missing values; which
// addresses are public (ip_is_public), a request for public addresses alone refused for a local host before it
// connects, a URL's parts, where a redirect points, and what a URL asks its server for (a server of the test's own: no
// request leaves this computer; CPU);
// which hosts to listen on are this computer's alone (net.hpp, loopback_host).
#include <httplib.h>

#include "check.hpp"
#include "http_client.hpp"
#include "net.hpp"

#include <cstdio>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

/// a server on this computer that notes what it is asked for
struct Asked {
    httplib::Server server;
    std::thread thread;
    int port;
    std::mutex mu;
    std::vector<std::string> targets;
    explicit Asked(const std::string& host) {
        server.Get(".*", [this](const httplib::Request& req, httplib::Response& res) {
            std::lock_guard<std::mutex> lk(mu);
            targets.push_back(req.target);
            res.set_content("ok", "text/plain");
        });
        port = server.bind_to_any_port(host);
        if (port > 0) thread = std::thread([this] { server.listen_after_bind(); });
    }
    ~Asked() {
        server.stop();
        if (thread.joinable()) thread.join();
    }
    /// what a GET of `url` asked for ("": no request came)
    std::string get(const std::string& url, bool public_only = false) {
        {
            std::lock_guard<std::mutex> lk(mu);
            targets.clear();
        }
        try {
            lamina::http_request("GET", url, {}, "", 5, 0, nullptr, true, public_only);
        } catch (const lamina::HttpError&) {}
        std::lock_guard<std::mutex> lk(mu);
        return targets.empty() ? "" : targets.back();
    }
};

void requests() {
    Asked here("127.0.0.1");
    const std::string at = "http://127.0.0.1:" + std::to_string(here.port);
    CHECK(here.get(at) == "/");
    CHECK(here.get(at + "/a.png?x=1&y=/z") == "/a.png?x=1&y=/z");
    CHECK(here.get(at + "/a.png#t=10") == "/a.png");   // a fragment is the client's
    CHECK(here.get(at + "/a.png?x=1#t=10") == "/a.png?x=1");
    CHECK(here.get(at + "?id=5") == "/?id=5");   // a query without a path
    CHECK(here.get(at + "?u=a/b") == "/?u=a/b");
    CHECK(here.get(at + "#top") == "/");
    // a NUL ends no host: the address checked is the one the request goes to
    CHECK(here.get(at + std::string(1, '\0') + "@8.8.8.8/x.png", true).empty());
    CHECK(here.get(at + std::string(1, '\0') + "/x.png").empty());
    CHECK(here.get(at + "/a.png\r\nX-More: 1").empty());

    Asked v6("::1");
    if (v6.port > 0) CHECK(v6.get("http://[::1]:" + std::to_string(v6.port) + "/a?b") == "/a?b");
}

/// a URL's parts in one text, "-" for no http(s) URL
std::string parts(const std::string& url) {
    const std::optional<lamina::UrlParts> u = lamina::split_url(url);
    return u ? u->scheme + "|" + u->host + "|" + std::to_string(u->port) + "|" + u->path + "|" + u->query : "-";
}

void urls() {
    CHECK(parts("HTTPS://User:pw@Example.COM/A/b.PNG?q=/x#f") == "https|example.com|443|/A/b.PNG|?q=/x");
    CHECK(parts("http://a@b@host:8080") == "http|host|8080|/|");
    CHECK(parts("http://host:/x") == "http|host|80|/x|");
    CHECK(parts("http://[2001:DB8::1]:81/x") == "http|2001:db8::1|81|/x|");
    for (const char* no :
         {"host/x", "ftp://host/x", "file:///x", "http://", "http://:80/x", "http://u@/x", "http://[::1/x",
          "http://[::1]x/", "http://host:0/", "http://host:65536/", "http://host:8x/", "http://ho\tst/"})
        CHECK(parts(no) == "-");
    CHECK(lamina::split_url("http://[::1]:80/x")->origin() == "http://[::1]");
    CHECK(lamina::split_url("https://u@Host:80/x")->origin() == "https://host:80");
    const std::string from = "https://host:81/a/b.png?x#y";
    CHECK(lamina::resolve_location(from, "http://other/c") == "http://other/c");
    CHECK(lamina::resolve_location(from, "//other/c") == "https://other/c");
    CHECK(lamina::resolve_location(from, "/c") == "https://host:81/c");
    CHECK(lamina::resolve_location(from, "c:1") == "c:1");   // (a scheme)
    CHECK(lamina::resolve_location(from, "c.png") == "https://host:81/a/c.png");
    CHECK(lamina::resolve_location(from, "?z") == "https://host:81/a/b.png?z");
    CHECK(lamina::resolve_location("https://host", "c") == "https://host/c");
}

}   // namespace

int main() {
    urls();
    requests();
    using lamina::http_date;
    using lamina::http_fresh_seconds;
    using lamina::HttpHeaders;

    // RFC 9110's example date in its three forms: 784111777
    CHECK(http_date("Sun, 06 Nov 1994 08:49:37 GMT") == 784111777);
    CHECK(http_date("Sunday, 06-Nov-94 08:49:37 GMT") == 784111777);
    CHECK(http_date("Sun Nov  6 08:49:37 1994") == 784111777);
    CHECK(http_date("Thu, 26 Feb 2015 14:33:21 GMT") == 1424961201);
    CHECK(http_date("Thu, 29 Feb 2024 00:00:00 GMT") == 1709164800);   // a leap day
    CHECK(http_date("Thu, 01 Jan 1970 00:00:00 GMT") == 0);
    CHECK(!http_date("0"));
    CHECK(!http_date("-1"));
    CHECK(!http_date("Sun, 06 Foo 1994 08:49:37 GMT"));
    CHECK(!http_date("Sun, 32 Nov 1994 08:49:37 GMT"));
    CHECK(!http_date(""));

    const double now = 1.0e9;
    const auto fresh = [&](const HttpHeaders& h) { return http_fresh_seconds(h, now); };
    CHECK(fresh({}) == 0);   // nothing given: ask every time
    CHECK(fresh({{"cache-control", "max-age=3600"}}) == 3600);
    CHECK(fresh({{"cache-control", "public, Max-Age=\"60\""}}) == 60);
    CHECK(fresh({{"cache-control", "max-age=3600"}, {"age", "100"}}) == 3500);
    CHECK(fresh({{"cache-control", "max-age=60"}, {"age", "100"}}) == 0);   // older than its life
    CHECK(fresh({{"cache-control", "no-cache, max-age=3600"}}) == 0);
    CHECK(fresh({{"cache-control", "max-age=3600"}, {"cache-control", "no-store"}}) == 0);
    CHECK(fresh({{"cache-control", "max-age=abc"}}) == 0);
    CHECK(fresh({{"cache-control", "s-maxage=3600"}}) == 0);   // a shared cache's
    CHECK(fresh({{"cache-control", "max-age=31536000, immutable"}}) == 31536000);
    // Expires: less Date, else less now; max-age over it; an invalid or past one is expired
    CHECK(fresh({{"date", "Sun, 06 Nov 1994 08:49:37 GMT"}, {"expires", "Sun, 06 Nov 1994 09:49:37 GMT"}}) == 3600);
    CHECK(http_date("Sun, 09 Sep 2001 01:46:40 GMT") == 1000000000);   // `now`
    CHECK(fresh({{"expires", "Sun, 09 Sep 2001 01:46:40 GMT"}}) == 0);
    CHECK(fresh({{"expires", "Sun, 09 Sep 2001 02:46:40 GMT"}}) == 3600);
    CHECK(fresh({{"expires", "0"}}) == 0);
    CHECK(fresh({{"date", "Sun, 06 Nov 1994 09:49:37 GMT"}, {"expires", "Sun, 06 Nov 1994 08:49:37 GMT"}}) == 0);
    CHECK(fresh({{"cache-control", "max-age=10"}, {"expires", "Sun, 09 Sep 2001 02:46:40 GMT"}}) == 10);
    CHECK(fresh({{"date", "Sun, 06 Nov 1994 08:49:37 GMT"},
                 {"expires", "Sun, 06 Nov 1994 09:49:37 GMT"},
                 {"age", "600"}}) == 3000);

    using lamina::ip_is_public;
    for (const char* pub : {"8.8.8.8", "1.1.1.1", "172.32.0.1", "100.128.0.1", "192.169.0.1", "2001:4860:4860::8888",
                            "::ffff:8.8.8.8", "64:ff9b::808:808"})
        CHECK(ip_is_public(pub));
    for (const char* own : {"127.0.0.1",
                            "127.1.2.3",
                            "0.0.0.0",
                            "10.1.2.3",
                            "172.16.0.1",
                            "172.31.255.255",
                            "192.168.1.20",
                            "169.254.169.254",
                            "100.64.0.1",
                            "192.0.0.8",
                            "198.18.0.1",
                            "224.0.0.1",
                            "255.255.255.255",
                            "::",
                            "::1",
                            "fe80::1",
                            "fec0::1",
                            "fc00::1",
                            "fd12:3456::1",
                            "ff02::1",
                            "::ffff:127.0.0.1",
                            "::ffff:192.168.0.1",
                            "64:ff9b::a00:1",
                            "::127.0.0.1",
                            "fe80::1%eth0",
                            "localhost",
                            "",
                            "not an address"})
        CHECK(!ip_is_public(own));
    // refused before a connection is made (nothing listens on port 9 here, and nothing is asked)
    for (const char* url : {"http://127.0.0.1:9/x.png", "http://[::1]:9/x.png", "http://localhost:9/x.png",
                            "https://user@10.0.0.1:9/x.png", "http://169.254.169.254/latest/meta-data/"}) {
        bool refused = false;
        try {
            lamina::http_request("GET", url, {}, "", 1, 0, nullptr, true, true);
        } catch (const lamina::HttpNotPublic&) {
            refused = true;
        } catch (const lamina::HttpError&) {}
        CHECK(refused);
    }
    bool bad = false;   // a URL that is no http(s) one stays HttpError
    try {
        lamina::http_request("GET", "ftp://example.com/x", {}, "", 1, 0, nullptr, true, true);
    } catch (const lamina::HttpNotPublic&) {
    } catch (const lamina::HttpError&) {
        bad = true;
    }
    CHECK(bad);

    for (const char* own : {"127.0.0.1", "127.0.0.2", "127.255.255.254", "localhost", "LocalHost", "::1", "[::1]",
                            "0:0:0:0:0:0:0:1", "::ffff:127.0.0.1"})
        CHECK(lamina::loopback_host(own));
    for (const char* beyond : {"0.0.0.0", "::", "[::]", "192.168.1.20", "10.0.0.1", "128.0.0.1", "::2", "fe80::1",
                               "::ffff:10.0.0.1", "my-pc", "my-pc.local", "localhost.example.com", ""})
        CHECK(!lamina::loopback_host(beyond));
    if (fails) return 1;
    std::printf("http_fresh_test: ok\n");
    return 0;
}
