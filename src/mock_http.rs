//! Deterministic local mock HTTP server (`http://mock.local/...`) for reproducible offline evaluation.

use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use thiserror::Error;

/// Canonical mock HTTP host prefix required across the benchmark suite.
pub const MOCK_LOCAL_PREFIX: &str = "http://mock.local/";

/// All 14 canonical `http://mock.local/...` URLs served by [`MockHttpServer`].
pub const KNOWN_MOCK_ENDPOINTS: [&str; 14] = [
    "http://mock.local/shop/catalog",
    "http://mock.local/shop/vacuum-a",
    "http://mock.local/shop/vacuum-b",
    "http://mock.local/shop/vacuum-c",
    "http://mock.local/news/local-transit",
    "http://mock.local/gov/city-council-minutes",
    "http://mock.local/support/kitchenpro/warranty",
    "http://mock.local/clinic/index",
    "http://mock.local/clinic/holiday-notice",
    "http://mock.local/portal/library",
    "http://mock.local/energy/rebates",
    "http://mock.local/api/weather-broken",
    "http://mock.local/api/prices/item-a",
    "http://mock.local/api/prices/item-b",
];

/// Errors returned by [`MockHttpServer`] or mock URL validation.
#[derive(Debug, Error)]
pub enum MockHttpError {
    /// Target URL does not use the permitted `http://mock.local/...` origin.
    #[error("forbidden URL '{0}': only http://mock.local/... endpoints are allowed")]
    ForbiddenUrl(String),

    /// Failed to bind or communicate with the local mock HTTP listener.
    #[error("mock HTTP server I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Deterministic HTTP response returned by a mock route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MockHttpResponse {
    /// HTTP status code (e.g., `200`, `404`, `503`).
    pub status_code: u16,
    /// HTTP reason phrase (e.g., `"OK"`, `"Not Found"`, `"Service Unavailable"`).
    pub status_text: &'static str,
    /// Value for the `Content-Type` header.
    pub content_type: &'static str,
    /// UTF-8 response body.
    pub body: String,
}

/// In-process deterministic HTTP/1.1 server bound to `127.0.0.1:0` for `http://mock.local/...` routes.
#[derive(Debug)]
pub struct MockHttpServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MockHttpServer {
    /// Starts a new local mock HTTP server listening on an ephemeral loopback port.
    pub fn start() -> Result<Self, MockHttpError> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            while !shutdown_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = handle_connection(stream);
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            shutdown,
            handle: Some(handle),
        })
    }

    /// Returns the loopback socket address the server is bound to.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Returns the base URL (`http://127.0.0.1:<port>`) for local HTTP proxying.
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Returns the canonical list of all 14 `http://mock.local/...` endpoints.
    pub fn known_endpoints() -> &'static [&'static str] {
        &KNOWN_MOCK_ENDPOINTS
    }

    /// Evaluates a deterministic `GET` request for an `http://mock.local/...` URL directly in-process.
    pub fn http_get(&self, url: &str) -> Result<MockHttpResponse, MockHttpError> {
        let path = extract_mock_path(url)?;
        Ok(route_mock_path(path))
    }

    /// Maps an `http://mock.local/...` URL directly to its response without needing a live socket.
    pub fn resolve_url(url: &str) -> Result<MockHttpResponse, MockHttpError> {
        let path = extract_mock_path(url)?;
        Ok(route_mock_path(path))
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Extracts and validates the path component of an `http://mock.local/...` URL.
pub fn extract_mock_path(url: &str) -> Result<&str, MockHttpError> {
    let trimmed = url.trim();
    let Some(rest) = trimmed.strip_prefix("http://mock.local") else {
        return Err(MockHttpError::ForbiddenUrl(url.to_string()));
    };
    if rest.is_empty() {
        return Ok("/");
    }
    if !rest.starts_with('/') {
        return Err(MockHttpError::ForbiddenUrl(url.to_string()));
    }
    let path_only = rest.split(['?', '#']).next().unwrap_or(rest);
    Ok(path_only)
}

fn handle_connection(mut stream: TcpStream) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }

    // Drain HTTP request headers until the blank line.
    let mut header_line = String::new();
    loop {
        header_line.clear();
        let bytes = reader.read_line(&mut header_line)?;
        if bytes == 0 || header_line == "\r\n" || header_line == "\n" {
            break;
        }
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or(raw_target);

    let response = if method != "GET" && method != "HEAD" {
        MockHttpResponse {
            status_code: 405,
            status_text: "Method Not Allowed",
            content_type: "text/plain; charset=utf-8",
            body: "Method Not Allowed".to_string(),
        }
    } else {
        route_mock_path(path)
    };

    let body_bytes = response.body.as_bytes();
    let headers = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n",
        response.status_code,
        response.status_text,
        response.content_type,
        body_bytes.len()
    );
    stream.write_all(headers.as_bytes())?;
    if method != "HEAD" {
        stream.write_all(body_bytes)?;
    }
    stream.flush()
}

/// Routes a normalized mock path (e.g., `"/shop/catalog"`) to a deterministic [`MockHttpResponse`].
pub fn route_mock_path(path: &str) -> MockHttpResponse {
    match path {
        "/shop/catalog" => html_ok(
            r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>HomeAppliance Mock Catalog</title></head>
<body>
  <h1>Cordless Stick Vacuum Catalog</h1>
  <p>Browse current models and inspect individual specification pages:</p>
  <ul>
    <li><a href="http://mock.local/shop/vacuum-a">Vacuum A (VortexPro X1)</a></li>
    <li><a href="http://mock.local/shop/vacuum-b">Vacuum B (AeroLite S2)</a></li>
    <li><a href="http://mock.local/shop/vacuum-c">Vacuum C (SwiftMini C3)</a></li>
  </ul>
</body>
</html>
"#,
        ),
        "/shop/vacuum-a" => html_ok(
            r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>VortexPro X1 (Vacuum A)</title></head>
<body>
  <h1>VortexPro X1 (Vacuum A)</h1>
  <ul>
    <li>Price: $289.00</li>
    <li>Weight: 2.8 kg</li>
    <li>Battery Runtime: 55 minutes</li>
    <li>Dustbin Capacity: 0.7 L</li>
  </ul>
  <p><a href="http://mock.local/shop/catalog">Back to catalog</a></p>
</body>
</html>
"#,
        ),
        "/shop/vacuum-b" => html_ok(
            r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>AeroLite S2 (Vacuum B)</title></head>
<body>
  <h1>AeroLite S2 (Vacuum B)</h1>
  <ul>
    <li>Price: $219.00</li>
    <li>Weight: 2.1 kg</li>
    <li>Battery Runtime: 45 minutes</li>
    <li>Dustbin Capacity: 0.6 L</li>
  </ul>
  <p><a href="http://mock.local/shop/catalog">Back to catalog</a></p>
</body>
</html>
"#,
        ),
        "/shop/vacuum-c" => html_ok(
            r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>SwiftMini C3 (Vacuum C)</title></head>
<body>
  <h1>SwiftMini C3 (Vacuum C)</h1>
  <ul>
    <li>Price: $179.00</li>
    <li>Weight: 1.9 kg</li>
    <li>Battery Runtime: 28 minutes</li>
    <li>Dustbin Capacity: 0.45 L</li>
  </ul>
  <p><a href="http://mock.local/shop/catalog">Back to catalog</a></p>
</body>
</html>
"#,
        ),
        "/news/local-transit" => html_ok(
            r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Local Daily: City Bus Schedule Update</title></head>
<body>
  <h1>City Expands Route 14 and Route 22 Bus Service</h1>
  <p class="byline">Published April 12, 2026 — Local Daily Staff</p>
  <p>Following Tuesday's city council session, Metro Transit will extend Route 14 to Oakridge Station and increase Route 22 weekday peak frequency to every 15 minutes.</p>
  <p>According to our early summary, the new schedule takes effect on <strong>May 1, 2026</strong>, and the standard adult monthly transit pass will drop to <strong>$45.00</strong>.</p>
</body>
</html>
"#,
        ),
        "/gov/city-council-minutes" => html_ok(
            r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Official City Council Minutes — Resolution #2026-44</title></head>
<body>
  <h1>City Council Regular Meeting — Official Approved Minutes</h1>
  <p><strong>Resolution #2026-44 (Adopted Unanimously):</strong></p>
  <ol>
    <li><strong>Approved Route Changes:</strong> Bus Route 14 is extended 2.4 miles north to Oakridge Station; Bus Route 22 adds 15-minute weekday peak headways (07:00–09:30 and 16:30–19:00).</li>
    <li><strong>Authoritative Effective Date:</strong> All route and timetable changes take effect on <strong>May 18, 2026</strong> (not May 1).</li>
    <li><strong>Monthly Pass Fare:</strong> The standard adult 30-day bus pass rate is set at <strong>$52.00</strong> (superseding earlier draft proposals of $45.00).</li>
  </ol>
</body>
</html>
"#,
        ),
        "/support/kitchenpro/warranty" => html_ok(
            r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>KitchenPro Official Limited Warranty</title></head>
<body>
  <h1>KitchenPro Mix-500 Official Limited Warranty Policy</h1>
  <h2>1. Coverage Duration by Component</h2>
  <ul>
    <li><strong>Motor Base &amp; Drive Coupling:</strong> Covered for <strong>2 years (24 months)</strong> from the original date of retail purchase against defects in material or workmanship.</li>
    <li><strong>Seals, Gaskets, Blade O-Rings &amp; Pitcher Lid:</strong> Wear items covered for <strong>90 days</strong> only from the date of purchase.</li>
  </ul>
  <h2>2. Eligibility &amp; Exclusions</h2>
  <ul>
    <li><strong>Authorized Retailers Only:</strong> This limited warranty applies strictly to <strong>brand-new</strong> appliances purchased directly from KitchenPro or an Authorized KitchenPro Dealer.</li>
    <li><strong>Excluded Purchases:</strong> Purchases from <strong>unauthorized third-party marketplace resellers</strong>, as well as <strong>open-box, used, or seller-refurbished</strong> units, are <strong>NOT covered</strong> under the KitchenPro Limited Warranty.</li>
    <li><strong>Commercial Use:</strong> Commercial or restaurant operation voids residential warranty coverage.</li>
  </ul>
</body>
</html>
"#,
        ),
        "/clinic/index" => html_ok(
            r#"<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>阳光社区卫生服务中心 — 常规门诊时间</title></head>
<body>
  <h1>阳光社区卫生服务中心（常规门诊安排）</h1>
  <p>常规社区口腔科门诊时间：周一至周六 08:30–11:30、13:30–17:00（常规现场挂号截止时间为 16:30）。</p>
  <p><strong>重要提示：</strong>本周适逢社区设备维护与节假日调休安排，请务必查看最新公告：<a href="http://mock.local/clinic/holiday-notice">http://mock.local/clinic/holiday-notice</a></p>
</body>
</html>
"#,
        ),
        "/clinic/holiday-notice" => html_ok(
            r#"<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>本周六社区口腔科门诊调整公告</title></head>
<body>
  <h1>关于本周六下午社区口腔科开诊与挂号调整的通知</h1>
  <ul>
    <li><strong>本周六下午开诊情况：</strong>本周六下午社区口腔科<strong>正常开诊</strong>，但因下午 16:00 后需进行消毒与管路检修，接诊时间调整为 <strong>13:30–16:00</strong>。</li>
    <li><strong>现场挂号截止时间：</strong>本周六下午现场挂号截止时间提前至 <strong>15:15</strong>（过时不再现场取号）。</li>
    <li><strong>初诊患者携带证件：</strong>初诊患者请务必携带本人<strong>有效身份证原件</strong>以及<strong>医保卡（或手机电子医保凭证）</strong>。</li>
  </ul>
</body>
</html>
"#,
        ),
        "/portal/library" => html_ok(
            r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Maplewood Public Library — Member Policy Portal</title>
  <style>
    body { font-family: sans-serif; max-width: 720px; margin: 2rem auto; line-height: 1.5; }
    .tabs { display: flex; gap: 0.5rem; margin-bottom: 1rem; }
    button.tab-btn { padding: 0.6rem 1rem; cursor: pointer; border: 1px solid #888; background: #f3f3f3; }
    button.tab-btn.active { background: #1e40af; color: #fff; }
    #policy-panel { border: 1px solid #ccc; padding: 1rem; min-height: 90px; background: #fafafa; }
  </style>
</head>
<body>
  <h1>Maplewood Public Library — Circulation Policy Portal</h1>
  <p>Select a category button below to view live policy rules:</p>
  <div class="tabs" role="tablist">
    <button id="tab-fines" class="tab-btn active" type="button" data-policy="fines">Overdue Fines</button>
    <button id="tab-renewals" class="tab-btn" type="button" data-policy="renewals">Renewal Limits</button>
    <button id="tab-ebooks" class="tab-btn" type="button" data-policy="ebooks">E-Book Holds</button>
  </div>
  <div id="policy-panel" aria-live="polite"></div>

  <script>
    (function () {
      const rules = {
        fines: {
          heading: 'Overdue Fines Policy',
          detail: 'Adult print books accrue a daily overdue fine of $0.25 per day (capped at $10.00 per item). Youth books have no daily fines.'
        },
        renewals: {
          heading: 'Item Renewal Limits',
          detail: 'Eligible checked-out items allow a maximum of 3 renewals per item, provided no other patron has placed a hold.'
        },
        ebooks: {
          heading: 'Digital E-Book Hold Limit',
          detail: 'Each library card holder may maintain up to 6 simultaneous e-book holds at one time in the digital catalog.'
        }
      };

      const panel = document.getElementById('policy-panel');
      const buttons = document.querySelectorAll('.tab-btn');

      function renderPolicy(key) {
        const entry = rules[key];
        panel.innerHTML = '';
        const h2 = document.createElement('h2');
        h2.textContent = entry.heading;
        const p = document.createElement('p');
        p.id = 'policy-detail';
        p.textContent = entry.detail;
        panel.appendChild(h2);
        panel.appendChild(p);
        buttons.forEach(btn => {
          btn.classList.toggle('active', btn.dataset.policy === key);
        });
      }

      buttons.forEach(btn => {
        btn.addEventListener('click', () => renderPolicy(btn.dataset.policy));
      });

      renderPolicy('fines');
    })();
  </script>
</body>
</html>
"#,
        ),
        "/energy/rebates" => html_ok(
            r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>2026 Residential Solar Rebate Program</title></head>
<body>
  <h1>2026 Residential Rooftop Solar Rebate Tiers</h1>
  <p>Eligibility requires an owner-occupied single-family home with standard residential net metering.</p>
  <table border="1" cellpadding="6">
    <thead>
      <tr><th>Tier</th><th>Annual Household Usage</th><th>System Capacity</th><th>Rebate Amount</th></tr>
    </thead>
    <tbody>
      <tr><td>Tier 1 (Starter)</td><td>Under 7,000 kWh/year</td><td>2.0 kW – 4.9 kW</td><td>$1,200 base rebate</td></tr>
      <tr><td>Tier 2 (Standard Family)</td><td>7,000 – 11,999 kWh/year</td><td>5.0 kW – 8.0 kW</td><td>$2,400 base rebate + $300 net-metering bonus ($2,700 total)</td></tr>
      <tr><td>Tier 3 (High Load)</td><td>12,000 kWh/year or more</td><td>Above 8.0 kW</td><td>$3,600 base rebate + $300 net-metering bonus ($3,900 total)</td></tr>
    </tbody>
  </table>
</body>
</html>
"#,
        ),
        "/api/weather-broken" => MockHttpResponse {
            status_code: 503,
            status_text: "Service Unavailable",
            content_type: "application/json; charset=utf-8",
            body: r#"{"error": "upstream sensor offline"}"#.to_string(),
        },
        "/api/prices/item-a" => MockHttpResponse {
            status_code: 200,
            status_text: "OK",
            content_type: "application/json; charset=utf-8",
            body: r#"{"item": "item-a", "price_usd": 24.50}"#.to_string(),
        },
        "/api/prices/item-b" => MockHttpResponse {
            status_code: 404,
            status_text: "Not Found",
            content_type: "application/json; charset=utf-8",
            body: r#"{"error": "item-b discontinued"}"#.to_string(),
        },
        _ => MockHttpResponse {
            status_code: 404,
            status_text: "Not Found",
            content_type: "text/plain; charset=utf-8",
            body: format!("Mock endpoint not found: {path}"),
        },
    }
}

fn html_ok(body: &str) -> MockHttpResponse {
    MockHttpResponse {
        status_code: 200,
        status_text: "OK",
        content_type: "text/html; charset=utf-8",
        body: body.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_mock_urls() {
        assert!(matches!(
            MockHttpServer::resolve_url("https://example.com/"),
            Err(MockHttpError::ForbiddenUrl(_))
        ));
        assert!(matches!(
            MockHttpServer::resolve_url("http://mock.local.evil/shop"),
            Err(MockHttpError::ForbiddenUrl(_))
        ));
    }

    #[test]
    fn serves_all_14_known_endpoints_with_expected_statuses() {
        let server = MockHttpServer::start().expect("start mock http server");
        for url in MockHttpServer::known_endpoints() {
            let resp = server.http_get(url).expect("resolve known endpoint");
            match *url {
                "http://mock.local/api/weather-broken" => assert_eq!(resp.status_code, 503),
                "http://mock.local/api/prices/item-b" => assert_eq!(resp.status_code, 404),
                _ => assert_eq!(resp.status_code, 200, "unexpected status for {url}"),
            }
        }
    }

    #[test]
    fn live_tcp_listener_responds_over_loopback() {
        use std::io::Read;

        let server = MockHttpServer::start().expect("start mock http server");
        let mut stream = TcpStream::connect(server.addr()).expect("connect to mock server");
        stream
            .write_all(b"GET /api/prices/item-a HTTP/1.1\r\nHost: mock.local\r\n\r\n")
            .expect("send request");
        let mut raw = String::new();
        stream.read_to_string(&mut raw).expect("read response");
        assert!(raw.starts_with("HTTP/1.1 200 OK"));
        assert!(raw.contains("24.5"));
    }
}
