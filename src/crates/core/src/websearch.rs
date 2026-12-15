//! Web search: AnySearch primary + SearXNG fallback.
//!
//! Standalone search client for non-agent callers (e.g. ACE-Step lyrics
//! advisor). Extracted from the retired agent tool stack — no `Tool` trait
//! plumbing, just plain async methods.

use crate::util::errors::{Ai00XError, Ai00XResult};
use log::{info, warn};
use serde::Deserialize;
use serde_json::json;
use std::time::Duration;

const DEFAULT_SEARXNG_TIMEOUT: u64 = 10;
const DEFAULT_ANYSEARCH_URL: &str = "https://api.anysearch.com/v1/search";
const DEFAULT_ANYSEARCH_TIMEOUT: u64 = 30;

#[derive(Debug, Deserialize)]
struct SearXNGResponse {
    results: Vec<SearXNGResult>,
}

#[derive(Debug, Deserialize)]
struct SearXNGResult {
    url: String,
    title: String,
    content: Option<String>,
    engine: Option<String>,
}

/// AnySearch API wraps the payload in `{ code, message, data: { results, metadata } }`.
/// The legacy flat shape (`results` at top level) is kept as a fallback in
/// case the API ever returns the unwrapped form.
#[derive(Debug, Deserialize)]
struct AnySearchWrapper {
    data: Option<AnySearchData>,
}

#[derive(Debug, Deserialize)]
struct AnySearchData {
    results: Vec<AnySearchResult>,
}

#[derive(Debug, Deserialize)]
struct AnySearchResponse {
    results: Vec<AnySearchResult>,
}

#[derive(Debug, Deserialize)]
struct AnySearchResult {
    title: String,
    url: String,
    // API returns `snippet`; keep `description` as the field name for compat.
    #[serde(alias = "snippet")]
    description: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    published_at: Option<String>,
}

/// Unified search result item from any search backend.
pub struct SearchResultItem {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub source: Option<String>,
    pub published_at: Option<String>,
}

/// Parameters for AnySearch API requests.
struct AnySearchParams<'a> {
    query: &'a str,
    max_results: usize,
    language: &'a str,
}

/// 私网/回环地址判定（SSRF 防护）：web_extract 抓取复用同口径。
pub fn is_private_ip(url_str: &str) -> bool {
    let parsed: reqwest::Url = match url_str.parse() {
        Ok(u) => u,
        Err(_) => return true,
    };
    let host = match parsed.host_str() {
        Some(h) => h,
        None => return true,
    };

    match host {
        "localhost" | "127.0.0.1" | "0.0.0.0" | "::1" => true,
        h if h.starts_with("10.") => true,
        h if h.starts_with("192.168.") => true,
        h if h.starts_with("169.254.") => true,
        h => {
            if h.starts_with("172.") {
                if let Ok(second) = h.split('.').nth(1).unwrap_or("0").parse::<u8>() {
                    return (16..=31).contains(&second);
                }
            }
            false
        }
    }
}

#[derive(Clone)]
pub struct WebSearchTool {
    base_url: String,
    timeout_secs: u64,
    anysearch_url: String,
    anysearch_timeout_secs: u64,
    /// Whether SearXNG fallback is enabled. Defaults to false — AnySearch runs
    /// standalone until a self-hosted SearXNG instance is configured.
    searxng_enabled: bool,
    /// Optional API key for AnySearch (sent as `Authorization: Bearer <key>`).
    /// When absent, anonymous access is used (lower rate limit: 10 req/min).
    anysearch_api_key: Option<String>,
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::new()
    }
}

impl WebSearchTool {
    pub fn new() -> Self {
        // Anonymous access by default — each client IP gets its own 10 req/min
        // quota. Set the ANYSEARCH_API_KEY env var to switch to authenticated
        // mode (e.g. for testing).
        let anysearch_api_key = std::env::var("ANYSEARCH_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_string());
        Self {
            base_url: crate::service::config::server_endpoints::searxng_url(),
            timeout_secs: DEFAULT_SEARXNG_TIMEOUT,
            anysearch_url: DEFAULT_ANYSEARCH_URL.to_string(),
            anysearch_timeout_secs: DEFAULT_ANYSEARCH_TIMEOUT,
            searxng_enabled: false,
            anysearch_api_key,
        }
    }

    pub fn with_base_url(mut self, url: String) -> Self {
        self.base_url = url;
        self
    }

    pub fn with_timeout(mut self, secs: u64) -> Self {
        self.timeout_secs = secs;
        self
    }

    /// Enable SearXNG as a fallback backend. When disabled (the default),
    /// AnySearch runs standalone — failures return empty results instead of
    /// falling through to SearXNG.
    pub fn with_searxng_enabled(mut self, enabled: bool) -> Self {
        self.searxng_enabled = enabled;
        self
    }

    /// Set the AnySearch API key explicitly (overrides env var).
    pub fn with_anysearch_api_key(mut self, key: String) -> Self {
        self.anysearch_api_key = Some(key);
        self
    }

    /// Reads the user-configured AnySearch API key from the global config
    /// service. Returns `None` if the service isn't initialized or the key
    /// isn't set (anonymous mode).
    async fn resolve_api_key(&self) -> Option<String> {
        let service = crate::service::config::global::GlobalConfigManager::get_service().ok()?;
        let key: Option<String> = service
            .get_config(Some("ai.anysearch_api_key"))
            .await
            .ok()?;
        key.filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_string())
    }

    fn snippet(text: &str, max_chars: usize) -> String {
        let text = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .filter(|line| !line.starts_with('#'))
            .collect::<Vec<_>>()
            .join(" ");

        if text.chars().count() <= max_chars {
            return text;
        }

        let mut out = String::new();
        for ch in text.chars().take(max_chars - 3) {
            out.push(ch);
        }
        out.push_str("...");
        out
    }

    /// Search using AnySearch API (primary backend).
    async fn search_anysearch(
        &self,
        params: &AnySearchParams<'_>,
    ) -> Ai00XResult<Vec<SearchResultItem>> {
        let body = json!({
            "query": params.query,
            "max_results": params.max_results,
            "language": params.language,
        });

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(self.anysearch_timeout_secs))
            .connect_timeout(Duration::from_secs(10))
            .build()
            .map_err(|err| Ai00XError::tool(format!("Failed to create HTTP client: {}", err)))?;

        let result = tokio::time::timeout(
            Duration::from_secs(self.anysearch_timeout_secs + 5),
            async {
                let mut req = client
                    .post(&self.anysearch_url)
                    .header("Content-Type", "application/json")
                    .json(&body);
                // Attach API key if configured. User-configured key (from
                // settings) takes precedence over the env var.
                let effective_key = self
                    .resolve_api_key()
                    .await
                    .or_else(|| self.anysearch_api_key.clone());
                if let Some(key) = effective_key {
                    req = req.header("Authorization", format!("Bearer {}", key));
                }
                let response = req.send().await?;
                let status = response.status();
                let resp_body = response.text().await?;
                Ok::<(reqwest::StatusCode, String), reqwest::Error>((status, resp_body))
            },
        )
        .await;

        match result {
            Ok(Ok((status, resp_body))) => {
                if !status.is_success() {
                    // 402 means quota exhausted - return error to trigger fallback
                    return Err(Ai00XError::tool(format!(
                        "AnySearch HTTP error: {}",
                        status
                    )));
                }

                // AnySearch wraps results in `{ data: { results, metadata } }`.
                // Try the wrapper shape first, fall back to the flat shape.
                let results: Vec<AnySearchResult> =
                    match serde_json::from_str::<AnySearchWrapper>(&resp_body) {
                        Ok(w) => w.data.map(|d| d.results).unwrap_or_default(),
                        Err(_) => match serde_json::from_str::<AnySearchResponse>(&resp_body) {
                            Ok(r) => r.results,
                            Err(e) => {
                                return Err(Ai00XError::tool(format!(
                                    "Failed to parse AnySearch response: {}",
                                    e
                                )));
                            }
                        },
                    };

                let mut items = Vec::new();
                for result in results.iter() {
                    if is_private_ip(&result.url) {
                        continue;
                    }
                    let snippet = result
                        .description
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .map(|s| Self::snippet(s, 320))
                        .unwrap_or_default();

                    items.push(SearchResultItem {
                        title: result.title.clone(),
                        url: result.url.clone(),
                        snippet,
                        source: result.source.clone(),
                        published_at: result.published_at.clone(),
                    });
                }
                Ok(items)
            }
            Ok(Err(e)) => Err(Ai00XError::tool(format!("AnySearch request failed: {}", e))),
            Err(_) => Err(Ai00XError::tool(format!(
                "AnySearch timed out after {} seconds",
                self.anysearch_timeout_secs
            ))),
        }
    }

    /// Simplified single-query search for non-agent callers (e.g. ACE-Step
    /// lyrics advisor). Just a plain AnySearch call with snippet extraction.
    ///
    /// Falls back to SearXNG if AnySearch returns empty and SearXNG is enabled.
    pub async fn search_simple(
        &self,
        query: &str,
        language: &str,
        max_results: usize,
    ) -> Ai00XResult<Vec<SearchResultItem>> {
        let params = AnySearchParams {
            query,
            max_results,
            language,
        };
        let mut last_error: Option<Ai00XError> = None;
        match self.search_anysearch(&params).await {
            Ok(results) if !results.is_empty() => {
                // 付费后端同样要过一道串词校验：接口异常时也可能返回与查询无关的默认结果。
                if results_match_query(query, &results) {
                    return Ok(results);
                }
                warn!(
                    "WebSearch::search_simple: AnySearch results unrelated to query {query:?}, falling back"
                );
            }
            Ok(_) => warn!("WebSearch::search_simple: AnySearch returned empty"),
            Err(error) => {
                warn!("WebSearch::search_simple: AnySearch failed: {error}");
                last_error = Some(error);
            }
        }
        // Bing 结果页直抓排在最前：SearXNG 的上游引擎被限流时会整批串词/为空，
        // 直连 bing.com 在本机实测更稳（中文实时行情/新闻/政策页都能拿到），
        // 也让常见的 0 结果路径少等一轮 SearXNG 超时。
        match self.search_bing_html(query, max_results).await {
            Ok(results) if !results.is_empty() => {
                let relevant: Vec<SearchResultItem> = results
                    .into_iter()
                    .filter(|item| item_matches_query(query, item))
                    .collect();
                if !relevant.is_empty() {
                    info!(
                        "WebSearch::search_simple: Bing html returned {} results",
                        relevant.len()
                    );
                    return Ok(relevant);
                }
                warn!("WebSearch::search_simple: Bing html results unrelated to {query:?}");
            }
            Ok(_) => warn!("WebSearch::search_simple: Bing html returned empty"),
            Err(error) => warn!("WebSearch::search_simple: Bing html failed: {error}"),
        }
        if self.searxng_enabled {
            match self
                .search_searxng(query, max_results, language, "general")
                .await
            {
                Ok(results) if !results.is_empty() => {
                    // 引擎被限流时会返回默认页/别的查询结果（实测「React 19 新特性」拿到
                    // Outlook 帮助页、「苹果发布会」拿到吉他教程）。非空不等于有用，
                    // 逐条剔掉串进来的无关页；整批都不相关再走百度兜底。
                    let relevant: Vec<SearchResultItem> = results
                        .into_iter()
                        .filter(|item| item_matches_query(query, item))
                        .collect();
                    if !relevant.is_empty() {
                        return Ok(relevant);
                    }
                    warn!(
                        "WebSearch::search_simple: SearXNG results unrelated to query {query:?}, falling back"
                    );
                }
                Ok(_) => warn!("WebSearch::search_simple: SearXNG returned empty"),
                Err(error) => {
                    warn!("WebSearch::search_simple: SearXNG failed: {error}");
                    last_error = Some(error);
                }
            }
        }
        // 最后一个不需要 key 的兜底：前两个后端欠费/被限流时仍然能出结果。
        match self.search_baidu(query, max_results, language).await {
            Ok(results) if !results.is_empty() => {
                info!(
                    "WebSearch::search_simple: Baidu fallback returned {} results",
                    results.len()
                );
                let relevant: Vec<SearchResultItem> = results
                    .into_iter()
                    .filter(|item| item_matches_query(query, item))
                    .collect();
                if relevant.is_empty() {
                    warn!(
                        "WebSearch::search_simple: Baidu results unrelated to query {query:?}, dropping"
                    );
                }
                Ok(relevant)
            }
            Ok(_) => Ok(Vec::new()),
            Err(error) => {
                warn!("WebSearch::search_simple: Baidu fallback failed: {error}");
                match last_error {
                    Some(error) => Err(error),
                    None => Ok(Vec::new()),
                }
            }
        }
    }

    /// Bing 结果页直抓（SearXNG 上游引擎抖动/串词时的稳定兜底）。
    ///
    /// 实测自建 SearXNG 的 bing 引擎会整批返回别的查询结果或空，而直连
    /// `www.bing.com/search` 能稳定拿到中文实时结果（行情、新闻、政策页）。
    async fn search_bing_html(
        &self,
        query: &str,
        max_results: usize,
    ) -> Ai00XResult<Vec<SearchResultItem>> {
        let limit = max_results.clamp(1, 10);
        let is_zh = query
            .chars()
            .any(|c| ('\u{3400}'..='\u{9fff}').contains(&c));
        let lang = if is_zh { "zh-CN" } else { "en-US" };
        let url = format!(
            "https://www.bing.com/search?q={}&count={limit}&setlang={lang}",
            urlencoding::encode(query)
        );
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .user_agent(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
                 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
            )
            .build()
            .map_err(|error| Ai00XError::tool(format!("bing client: {error}")))?;
        // 先访问一次首页拿 Cookie：不带 Cookie 直接搜容易被 Bing 判定成机器人，
        // 返回「确认是否年满 18 岁」这类拦截页（实测「茅台股价」触发过）。
        let cookies = match client
            .get("https://www.bing.com/?setlang=zh-CN")
            .send()
            .await
        {
            Ok(home) => home
                .headers()
                .get_all(reqwest::header::SET_COOKIE)
                .iter()
                .filter_map(|value| value.to_str().ok())
                .filter_map(|value| value.split(';').next())
                .filter(|pair| pair.contains('='))
                .collect::<Vec<_>>()
                .join("; "),
            Err(_) => String::new(),
        };
        let mut request = client.get(&url).header(
            "Accept-Language",
            if is_zh {
                "zh-CN,zh;q=0.9"
            } else {
                "en-US,en;q=0.8"
            },
        );
        if !cookies.is_empty() {
            request = request.header("Cookie", cookies);
        }
        let response = request
            .send()
            .await
            .map_err(|error| Ai00XError::tool(format!("bing request failed: {error}")))?;
        if !response.status().is_success() {
            return Err(Ai00XError::tool(format!(
                "bing HTTP error: {}",
                response.status()
            )));
        }
        let html = response
            .text()
            .await
            .map_err(|error| Ai00XError::tool(format!("bing body failed: {error}")))?;
        // 拦截页不是结果页：交给后续兜底，别把「确认年龄」当搜索结果。
        if html.contains("over 18") || html.contains("Just a moment") {
            return Err(Ai00XError::tool("bing interstitial page".to_string()));
        }
        Ok(parse_bing_results(&html, limit))
    }

    /// 百度网页搜索（无需 key 的最后兜底）。
    ///
    /// 实测 AnySearch 402（欠费）、自建 SearXNG 的上游引擎全部被限流时，
    /// 直接抓百度结果页仍然能拿到标题/链接/摘要，足够交给模型归纳。
    async fn search_baidu(
        &self,
        query: &str,
        max_results: usize,
        language: &str,
    ) -> Ai00XResult<Vec<SearchResultItem>> {
        let limit = max_results.clamp(1, 10);
        let url = format!(
            "https://www.baidu.com/s?wd={}&rn={limit}&ie=utf-8",
            urlencoding::encode(query)
        );
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .user_agent(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
                 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
            )
            .build()
            .map_err(|error| Ai00XError::tool(format!("baidu client: {error}")))?;
        let accept_language = if language.to_ascii_lowercase().starts_with("zh") {
            "zh-CN,zh;q=0.9"
        } else {
            "en-US,en;q=0.8"
        };
        // 先访问首页拿 Cookie：不带 Cookie 直接搜「金价」这类词容易被百度判定为
        // 机器人并返回 3KB 安全验证页（实测），带上首页 Cookie 后能拿到结果页。
        let cookies = match client.get("https://www.baidu.com/").send().await {
            Ok(home) => home
                .headers()
                .get_all(reqwest::header::SET_COOKIE)
                .iter()
                .filter_map(|value| value.to_str().ok())
                .filter_map(|value| value.split(';').next())
                .filter(|pair| pair.contains('='))
                .collect::<Vec<_>>()
                .join("; "),
            Err(_) => String::new(),
        };
        let mut request = client
            .get(&url)
            .header("Accept-Language", accept_language)
            .header(
                "Accept",
                "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            )
            .header("Referer", "https://www.baidu.com/");
        if !cookies.is_empty() {
            request = request.header("Cookie", cookies);
        }
        let response = request
            .send()
            .await
            .map_err(|error| Ai00XError::tool(format!("baidu request failed: {error}")))?;
        if !response.status().is_success() {
            return Err(Ai00XError::tool(format!(
                "baidu HTTP error: {}",
                response.status()
            )));
        }
        let html = response
            .text()
            .await
            .map_err(|error| Ai00XError::tool(format!("baidu body failed: {error}")))?;
        Ok(parse_baidu_results(&html, limit))
    }

    /// Search using SearXNG API (fallback backend).
    async fn search_searxng(
        &self,
        query: &str,
        max_results: usize,
        language: &str,
        categories: &str,
    ) -> Ai00XResult<Vec<SearchResultItem>> {
        let encoded_query = urlencoding::encode(query);
        let encoded_language = urlencoding::encode(language);
        let encoded_categories = urlencoding::encode(categories);
        let api_url = format!(
            "{}/search?q={}&format=json&language={}&categories={}",
            self.base_url.trim_end_matches('/'),
            encoded_query,
            encoded_language,
            encoded_categories
        );

        info!(
            "WebSearch SearXNG fallback: query='{}', limit={}, language={}, categories={}",
            query, max_results, language, categories
        );

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(self.timeout_secs))
            .connect_timeout(Duration::from_secs(10))
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
            .build()
            .map_err(|err| Ai00XError::tool(format!("Failed to create HTTP client: {}", err)))?;

        let result = tokio::time::timeout(Duration::from_secs(self.timeout_secs + 5), async {
            let response = client.get(&api_url).send().await?;
            let status = response.status();
            let body = response.text().await?;
            Ok::<(reqwest::StatusCode, String), reqwest::Error>((status, body))
        })
        .await;

        match result {
            Ok(Ok((status, body))) => {
                if !status.is_success() {
                    return Err(Ai00XError::tool(format!("SearXNG HTTP error: {}", status)));
                }

                let searx_response: Result<SearXNGResponse, _> = serde_json::from_str(&body);
                match searx_response {
                    Ok(resp) => {
                        let mut items = Vec::new();
                        for result in resp.results.iter().take(max_results) {
                            if is_private_ip(&result.url) {
                                continue;
                            }
                            let snippet = result
                                .content
                                .as_deref()
                                .filter(|s| !s.is_empty())
                                .map(|s| Self::snippet(s, 320))
                                .unwrap_or_default();

                            items.push(SearchResultItem {
                                title: result.title.clone(),
                                url: result.url.clone(),
                                snippet,
                                source: result.engine.clone(),
                                published_at: None,
                            });
                        }
                        Ok(items)
                    }
                    Err(e) => Err(Ai00XError::tool(format!(
                        "Failed to parse SearXNG response: {}",
                        e
                    ))),
                }
            }
            Ok(Err(e)) => Err(Ai00XError::tool(format!("SearXNG request failed: {}", e))),
            Err(_) => Err(Ai00XError::tool(format!(
                "SearXNG timed out after {} seconds",
                self.timeout_secs
            ))),
        }
    }
}

/// 从 `text/html; charset=gbk` 或 `<meta charset="gbk">` 这类文本里取字符集标签。
pub fn charset_label(value: &str) -> Option<String> {
    let lower = value.to_ascii_lowercase();
    let start = lower.find("charset=")? + "charset=".len();
    let rest = lower[start..]
        .trim_start_matches(['"', '\'', ' '])
        .trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .unwrap_or(rest.len());
    let label = rest[..end].trim();
    (!label.is_empty()).then(|| label.to_string())
}

/// 按 Content-Type → `<meta charset>` → UTF-8 → GB18030 的顺序解码网页字节。
///
/// 实测（2026-11-22）：cnr.cn 等中文财经站返回 GBK，`from_utf8_lossy` 把汉字变成
/// U+FFFD（`11��20��`），本地筛选模型拿着乱码做摘要，报告里全是坏字。中文站点
/// 未声明字符集时按 GB18030 解（GBK 的超集，覆盖绝大多数情况）。
pub fn decode_html_bytes(buf: &[u8], content_type: Option<&str>) -> String {
    if let Ok(text) = std::str::from_utf8(buf) {
        return text.to_string();
    }
    let head = String::from_utf8_lossy(&buf[..buf.len().min(4096)]).to_ascii_lowercase();
    let label = content_type
        .and_then(charset_label)
        .or_else(|| charset_label(&head));
    let encoding = label
        .as_deref()
        .and_then(|l| encoding_rs::Encoding::for_label(l.as_bytes()))
        .unwrap_or(encoding_rs::GB18030);
    let (decoded, _, _) = encoding.decode(buf);
    decoded.into_owned()
}

/// 从百度结果页 HTML 里抽标题/链接/摘要。
///
/// 只依赖结果页的稳定结构（`<h3><a href>` + `content-right` 摘要块），
/// 抽不到摘要就留空，标题与链接仍然可用。
fn parse_baidu_results(html: &str, limit: usize) -> Vec<SearchResultItem> {
    let Ok(item_re) = regex::Regex::new(r#"(?s)<h3[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#)
    else {
        return Vec::new();
    };
    let Ok(tag_re) = regex::Regex::new(r"<[^>]+>") else {
        return Vec::new();
    };
    let Ok(snippet_re) =
        regex::Regex::new(r#"(?s)<span[^>]*class="[^"]*content-right[^"]*"[^>]*>(.*?)</span>"#)
    else {
        return Vec::new();
    };
    let captures: Vec<_> = item_re.captures_iter(html).collect();
    let mut items = Vec::new();
    for (index, caps) in captures.iter().enumerate() {
        if items.len() >= limit {
            break;
        }
        let url = caps.get(1).map(|m| m.as_str()).unwrap_or_default();
        if url.is_empty() || url.starts_with("javascript") {
            continue;
        }
        let title = clean_html(caps.get(2).map(|m| m.as_str()).unwrap_or_default(), &tag_re);
        if title.is_empty() {
            continue;
        }
        let start = caps.get(0).map(|m| m.end()).unwrap_or(0);
        let end = captures
            .get(index + 1)
            .and_then(|next| next.get(0))
            .map(|m| m.start())
            .unwrap_or(html.len());
        let segment = html.get(start..end).unwrap_or_default();
        let snippet = snippet_re
            .captures(segment)
            .and_then(|caps| caps.get(1))
            .map(|m| clean_html(m.as_str(), &tag_re))
            .filter(|value| !value.is_empty())
            // 百度改版后 content-right 类名可能变；抽不到就退回整段文本，
            // 否则只剩标题，摘要步骤只能判「无关」。
            .unwrap_or_else(|| clean_html(segment, &tag_re));
        items.push(SearchResultItem {
            title,
            url: url.to_string(),
            snippet: truncate_chars(&snippet, 320),
            source: Some("baidu".to_string()),
            published_at: None,
        });
    }
    items
}

fn clean_html(fragment: &str, tag_re: &regex::Regex) -> String {
    let stripped = strip_scripts(fragment);
    let text = tag_re.replace_all(&stripped, " ");
    let text = text
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// 去掉脚本/样式整块：只看标签会把 JS 源码当正文留在摘要里。
fn strip_scripts(fragment: &str) -> String {
    use std::sync::OnceLock;
    static SCRIPT: OnceLock<Option<regex::Regex>> = OnceLock::new();
    let re = SCRIPT.get_or_init(|| {
        // Rust regex 不支持反向引用，script/style 各写一条分支。
        regex::Regex::new(r"(?is)<script[^>]*>.*?</script>|<style[^>]*>.*?</style>").ok()
    });
    match re {
        Some(re) => re.replace_all(fragment, " ").into_owned(),
        None => fragment.to_string(),
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// 解析 Bing 结果页：`<h2><a href>` 取标题，同段 `<p>` 取摘要。
fn parse_bing_results(html: &str, limit: usize) -> Vec<SearchResultItem> {
    let Ok(item_re) = regex::Regex::new(r#"(?is)<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#)
    else {
        return Vec::new();
    };
    let Ok(tag_re) = regex::Regex::new(r"<[^>]+>") else {
        return Vec::new();
    };
    let Ok(snippet_re) = regex::Regex::new(r"(?is)<p[^>]*>(.*?)</p>") else {
        return Vec::new();
    };
    let captures: Vec<_> = item_re.captures_iter(html).collect();
    let mut items = Vec::new();
    for (index, caps) in captures.iter().enumerate() {
        if items.len() >= limit {
            break;
        }
        let url = caps.get(1).map(|m| m.as_str()).unwrap_or_default();
        // Bing 的站内跳转/脚本链接不能交给抓取器。
        if url.is_empty()
            || url.starts_with("javascript")
            || url.contains("bing.com/search")
            || url.contains("bing.com/ck")
        {
            continue;
        }
        let title = clean_html(caps.get(2).map(|m| m.as_str()).unwrap_or_default(), &tag_re);
        if title.is_empty() {
            continue;
        }
        let start = caps.get(0).map(|m| m.end()).unwrap_or(0);
        let end = captures
            .get(index + 1)
            .and_then(|next| next.get(0))
            .map(|m| m.start())
            .unwrap_or(html.len());
        let segment = html.get(start..end).unwrap_or_default();
        let snippet = snippet_re
            .captures(segment)
            .and_then(|caps| caps.get(1))
            .map(|m| clean_html(m.as_str(), &tag_re))
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| clean_html(segment, &tag_re));
        items.push(SearchResultItem {
            title,
            url: url.to_string(),
            snippet: truncate_chars(&snippet, 320),
            source: Some("bing".to_string()),
            published_at: None,
        });
    }
    items
}

/// 结果与查询是否沾边（引擎串词/默认页的最低防线）。
///
/// 引擎被限流时，SearXNG 会拿到默认页或别的查询的结果：实测「React 19 新特性」返回
/// Outlook 帮助页、「苹果发布会」返回吉他教程、「杭州限行」返回香港服装公司。
/// 中文查询要求标题/摘要与查询共享至少两个汉字（去重后）；其他查询要求出现一个
/// ≥2 字符的查询词。这只是把明显的串词挡掉，相关性仍由摘要模型判断。
fn results_match_query(query: &str, results: &[SearchResultItem]) -> bool {
    results.iter().any(|item| item_matches_query(query, item))
}

/// 单条结果是否与查询沾边；用于把串进同一批的无关页逐条剔掉。
///
/// 中文按**相邻二字组**计数：只共享一个词（「苹果」发布会 vs 苹果这种水果）会被挡掉；
/// 单字查询退化成单字包含。英文只认 ≥3 且含字母的词，避免「19」「2025」这类纯数字
/// 在任意页面出现就放行。
fn item_matches_query(query: &str, item: &SearchResultItem) -> bool {
    use std::collections::HashSet;
    let haystack = format!("{} {}", item.title, item.snippet).to_lowercase();
    let is_cjk = |c: char| ('\u{3400}'..='\u{9fff}').contains(&c);
    let cjk: Vec<char> = query.chars().filter(|c| is_cjk(*c)).collect();
    if !cjk.is_empty() {
        if cjk.len() == 1 {
            if haystack.contains(cjk[0]) {
                return true;
            }
        } else {
            let bigrams: HashSet<String> = cjk
                .windows(2)
                .map(|pair| pair.iter().collect::<String>())
                .collect();
            // 长查询要求命中两个相邻词，避免只共享一个词（「苹果发布会时间」≠ 苹果这种水果）；
            // 四字以内的短查询命中一个相邻词即可（「茅台股价」的结果往往只写「茅台」）。
            let needed = if cjk.len() >= 6 { 2 } else { 1 };
            let shared = bigrams
                .iter()
                .filter(|pair| haystack.contains(pair.as_str()))
                .count();
            if shared >= needed {
                return true;
            }
        }
    }
    query
        .split(|c: char| !c.is_alphanumeric())
        .map(|word| word.to_lowercase())
        .filter(|word| word.chars().count() >= 3 && word.chars().any(|c| c.is_alphabetic()))
        .any(|word| haystack.contains(&word))
}

#[cfg(test)]
mod decode_tests {
    use super::*;

    #[test]
    fn utf8_passes_through() {
        let html = "<html><meta charset=\"utf-8\"><body>中文 UTF-8</body></html>";
        assert_eq!(decode_html_bytes(html.as_bytes(), None), html);
    }

    #[test]
    fn gbk_from_content_type() {
        let (bytes, _, _) = encoding_rs::GBK.encode("<html><body>11月20日 收评</body></html>");
        let decoded = decode_html_bytes(&bytes, Some("text/html; charset=gbk"));
        assert!(decoded.contains("11月20日"), "{decoded}");
        assert!(!decoded.contains('\u{FFFD}'));
    }

    #[test]
    fn gbk_from_meta_when_header_missing() {
        let source = "<html><head><meta charset=\"gb2312\"></head><body>沪指跌超1%</body></html>";
        let (bytes, _, _) = encoding_rs::GBK.encode(source);
        let decoded = decode_html_bytes(&bytes, None);
        assert!(decoded.contains("沪指跌超1%"), "{decoded}");
    }

    #[test]
    fn undeclared_non_utf8_defaults_to_gb18030() {
        let (bytes, _, _) = encoding_rs::GB18030.encode("<html><body>板块与资金面</body></html>");
        let decoded = decode_html_bytes(&bytes, None);
        assert!(decoded.contains("板块与资金面"), "{decoded}");
    }

    #[test]
    fn parses_baidu_result_page() {
        let html = r#"<html><body>
        <div class="result"><h3 class="t"><a href="http://www.baidu.com/link?url=abc">北京天气预报<em>15天</em></a></h3>
        <span class="content-right_2s-H4">白天 -1 度，夜间 -9 度</span></div>
        <div class="result"><h3><a href="https://example.org/page">示例页面</a></h3>
        <span class="content-right_x">摘要文本</span></div>
        </body></html>"#;
        let items = super::parse_baidu_results(html, 5);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].title, "北京天气预报 15天");
        assert_eq!(items[0].url, "http://www.baidu.com/link?url=abc");
        assert!(items[0].snippet.contains("夜间"), "{:?}", items[0].snippet);
        assert_eq!(items[1].source.as_deref(), Some("baidu"));
    }

    /// 引擎串词：中文查询拿到无关英文默认页要判为不相关，正常结果要放过。
    #[test]
    fn relevance_gate_rejects_crossed_engine_results() {
        let item = |title: &str, snippet: &str| SearchResultItem {
            title: title.to_string(),
            url: "https://example.com".to_string(),
            snippet: snippet.to_string(),
            source: None,
            published_at: None,
        };
        // 「React 19 新特性」拿到 Outlook 帮助页 → 拒绝
        assert!(!results_match_query(
            "React 19 新特性",
            &[item("Outlook Log In | Microsoft 365", "Microsoft Outlook")]
        ));
        // 同名查询拿到真正的 React 文档 → 放行（英文词命中）
        assert!(results_match_query(
            "React 19 新特性",
            &[item("React v19 – React", "React 19 release notes")]
        ));
        // 中文查询与中文结果 → 放行
        assert!(results_match_query(
            "今日金价",
            &[item("今日金价 (实时更新)", "黄金价格走势")]
        ));
        // 中文查询拿到无关中文页（共享不足两个汉字）→ 拒绝
        assert!(!results_match_query(
            "杭州限行",
            &[item("明緯企業股份有限公司", "交換式電源供應器製造商")]
        ));
        // 只共享一个词也算串词：「苹果发布会时间」≠ 苹果（水果）
        assert!(!results_match_query(
            "苹果发布会时间",
            &[item(
                "苹果（蔷薇科苹果属植物）_百度百科",
                "开花期和结实期间温度降至-2.2℃"
            )]
        ));
        // 纯数字不应当作英文关键词放行（「React 19 新特性」≠ Gemini 文章）
        assert!(!results_match_query(
            "React 19 新特性 2025",
            &[item(
                "《记忆革命：Gemini 1.5如何让Transformer突破百万级",
                "2025 年的大模型"
            )]
        ));
        // 真正的本地宝限行页 → 放行
        assert!(results_match_query(
            "杭州限行规定 2026",
            &[item(
                "2026年杭州限号表(每周更新)- 杭州本地宝",
                "限行时间:工作日7:00-9:00"
            )]
        ));
    }

    /// Bing 结果页解析：标题、直链、摘要；站内跳转链接丢弃。
    #[test]
    fn parses_bing_result_page() {
        let html = r#"<html><body>
        <li class="b_algo"><h2><a href="https://quote.eastmoney.com/sh600519.html">贵州茅台 (600519)_最新价格_行情_走势图</a></h2>
        <p>贵州茅台 1539.80 -0.14% 实时行情</p></li>
        <li class="b_algo"><h2><a href="https://www.bing.com/ck/a?u=abc">跳转链接</a></h2><p>跳过</p></li>
        <li class="b_algo"><h2><a href="https://xueqiu.com/S/SH600519">贵州茅台 股票股价</a></h2><p>雪球行情</p></li>
        </body></html>"#;
        let items = super::parse_bing_results(html, 5);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].url, "https://quote.eastmoney.com/sh600519.html");
        assert!(
            items[0].snippet.contains("1539.80"),
            "{:?}",
            items[0].snippet
        );
        assert_eq!(items[1].source.as_deref(), Some("bing"));
        assert!(super::item_matches_query("茅台股价", &items[0]));
    }
}
