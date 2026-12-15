//! 行情查询：东方财富搜索 + 实时报价（无需 key，A 股/指数/基金/港美股通用）。
//!
//! 网页检索对股价这类实时数值不可靠：不同站点快照日期混杂，摘要常在
//! 「1525.00(-0.96%)」和「1548.79(0.58%)」之间选错（实测把旧收盘当最新）。
//! 股价是桌面助手的高频问题，直接查行情源比碰搜索引擎可靠。

use std::time::Duration;

use serde_json::{json, Value};

const QUOTE_TIMEOUT_SECS: u64 = 8;

struct Target {
    quote_id: String,
    name: String,
    code: String,
}

fn text_of<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or_default()
}

/// 名称 → 东方财富证券 ID（如「贵州茅台」→ `1.600519`）。
async fn resolve(client: &reqwest::Client, name: &str) -> Result<Target, String> {
    let url = format!(
        "https://searchapi.eastmoney.com/api/suggest/get?input={}&type=14&count=5",
        urlencoding::encode(name)
    );
    let response: Value = client
        .get(&url)
        .send()
        .await
        .map_err(|error| format!("quote suggest request: {error}"))?
        .json()
        .await
        .map_err(|error| format!("quote suggest body: {error}"))?;
    let items = response
        .get("QuotationCodeTable")
        .and_then(|table| table.get("Data"))
        .and_then(Value::as_array)
        .ok_or_else(|| format!("行情搜索无结果：{name}"))?;
    let first = items
        .iter()
        .find(|item| {
            let id = text_of(item, "QuoteID");
            !id.is_empty() && id.contains('.') && !text_of(item, "Code").is_empty()
        })
        .ok_or_else(|| format!("行情搜索无结果：{name}"))?;
    Ok(Target {
        quote_id: text_of(first, "QuoteID").to_string(),
        name: {
            let value = text_of(first, "Name");
            if value.is_empty() { name } else { value }.to_string()
        },
        code: text_of(first, "Code").to_string(),
    })
}

/// f86 是 Unix 秒；行情按北京时间展示（UTC+8），这里手算 HH:MM，避免引入时区依赖。
fn clock_label(timestamp: i64) -> String {
    let local = timestamp.rem_euclid(86_400) + 8 * 3_600;
    let minutes = (local / 60) % 1_440;
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}

/// 查询一只股票/指数/基金的最新行情；返回 `{place, code, text}` 供宿主直接回灌。
pub async fn lookup(name: &str) -> Result<Value, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(QUOTE_TIMEOUT_SECS))
        .user_agent("Ai00-X/1.0")
        .build()
        .map_err(|error| format!("quote client: {error}"))?;
    let target = resolve(&client, name).await?;
    let url = format!(
        "https://push2.eastmoney.com/api/qt/stock/get?secid={}&fields=f43,f44,f45,f46,f47,f48,f57,f58,f59,f60,f169,f170,f86",
        urlencoding::encode(&target.quote_id)
    );
    let response: Value = client
        .get(&url)
        .send()
        .await
        .map_err(|error| format!("quote request: {error}"))?
        .json()
        .await
        .map_err(|error| format!("quote body: {error}"))?;
    let data = response
        .get("data")
        .filter(|value| !value.is_null())
        .ok_or_else(|| format!("行情接口没有返回数据：{name}"))?;
    // 价格类字段统一按 f59 的小数位缩放（A 股 f59=2，即 152500 → 1525.00）。
    let scale = 10f64.powi(data.get("f59").and_then(Value::as_i64).unwrap_or(2) as i32);
    let price = |key: &str| -> Option<f64> {
        data.get(key)
            .and_then(Value::as_f64)
            .map(|value| value / scale)
            .filter(|value| value.is_finite())
    };
    let Some(latest) = price("f43").filter(|value| *value > 0.0) else {
        return Err(format!("没有最新价（可能停牌）：{name}"));
    };
    let code = {
        let value = text_of(data, "f57");
        if value.is_empty() {
            target.code.as_str()
        } else {
            value
        }
    };
    let display = {
        let value = text_of(data, "f58");
        if value.is_empty() {
            target.name.as_str()
        } else {
            value
        }
    };

    let mut text = format!("{display}（{code}）最新 {latest:.2}");
    if let Some(change) = price("f169") {
        text.push_str(&format!("，涨跌 {change:+.2}"));
        if let Some(pct) = data.get("f170").and_then(Value::as_f64) {
            text.push_str(&format!("（{:+.2}%）", pct / 100.0));
        }
    } else if let Some(pct) = data.get("f170").and_then(Value::as_f64) {
        text.push_str(&format!("，涨跌幅 {:+.2}%", pct / 100.0));
    }
    if let Some(open) = price("f46") {
        text.push_str(&format!("，今开 {open:.2}"));
    }
    if let Some(high) = price("f44") {
        text.push_str(&format!("，最高 {high:.2}"));
    }
    if let Some(low) = price("f45") {
        text.push_str(&format!("，最低 {low:.2}"));
    }
    if let Some(amount) = data
        .get("f48")
        .and_then(Value::as_f64)
        .filter(|value| *value > 0.0)
    {
        // 成交额按市场标币种：105=美股（美元）、116=港股（港元），其余按 A 股人民币。
        let market = target.quote_id.split('.').next().unwrap_or_default();
        let unit = match market {
            "105" => "亿美元",
            "116" => "亿港元",
            _ => "亿元",
        };
        text.push_str(&format!("，成交额 {:.2} {unit}", amount / 1e8));
    }
    if let Some(timestamp) = data
        .get("f86")
        .and_then(Value::as_i64)
        .filter(|value| *value > 0)
    {
        text.push_str(&format!("，更新时间 {}", clock_label(timestamp)));
    }
    text.push('。');

    Ok(json!({
        "place": display,
        "code": code,
        "text": text,
    }))
}
