//! 天气查询：Open-Meteo 地理编码 + 实时/未来 3 天预报（无需 key，国内外城市都覆盖）。
//!
//! 网页检索对海外与小城市天气几乎拿不到当天数值：实测「墨尔本今天天气」只得到
//! 15 天预报介绍页、和风天气的旧月份数据与百度快照，摘要只能回答「不确定」。
//! 天气是桌面助手最高频的问题类别，直接查数据源比碰搜索引擎可靠。

use std::time::Duration;

use serde_json::{json, Value};

const WEATHER_TIMEOUT_SECS: u64 = 12;

/// WMO 天气代码 → 中文描述（Open-Meteo 的 weather_code 口径）。
fn describe(code: i64) -> &'static str {
    match code {
        0 => "晴",
        1 => "大部晴朗",
        2 => "多云",
        3 => "阴",
        45 | 48 => "雾",
        51 | 53 | 55 => "毛毛雨",
        56 | 57 => "冻毛毛雨",
        61 | 63 | 65 => "雨",
        66 | 67 => "冻雨",
        71 | 73 | 75 => "雪",
        77 => "米雪",
        80..=82 => "阵雨",
        85 | 86 => "阵雪",
        95 => "雷阵雨",
        96 | 99 => "雷暴伴冰雹",
        _ => "未知",
    }
}

/// 地理编码：先按完整输入查，查不到时按「最后一个词 → 末尾 4/3/2 个字」逐级退化。
///
/// 模型常把国家/州一起带上（「澳大利亚墨尔本」），而 Open-Meteo 的地理编码只认
/// 城市名（「墨尔本」）。逐级剥离比维护国家词表稳，也不依赖语言。
async fn geocode(client: &reqwest::Client, city: &str) -> Option<Value> {
    let url = format!(
        "https://geocoding-api.open-meteo.com/v1/search?name={}&count=1&language=zh&format=json",
        urlencoding::encode(city)
    );
    let response: Value = client.get(&url).send().await.ok()?.json().await.ok()?;
    response
        .get("results")
        .and_then(Value::as_array)
        .and_then(|items| items.first())
        .cloned()
}

/// 查询某城市的当前天气与未来 3 天预报；返回结构化字段 + 一段中文摘要文本。
pub async fn lookup(city: &str) -> Result<Value, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(WEATHER_TIMEOUT_SECS))
        .user_agent("Ai00-X/1.0")
        .build()
        .map_err(|error| format!("weather client: {error}"))?;

    let mut place = geocode(&client, city).await;
    if place.is_none() {
        let mut candidates: Vec<String> = Vec::new();
        if let Some(last) = city.split_whitespace().last() {
            if last != city {
                candidates.push(last.to_string());
            }
        }
        let chars: Vec<char> = city.chars().filter(|c| !c.is_whitespace()).collect();
        for take in [4usize, 3, 2] {
            if chars.len() > take {
                candidates.push(chars[chars.len() - take..].iter().collect());
            }
        }
        for candidate in candidates {
            if candidate.trim().is_empty() || candidate == city {
                continue;
            }
            place = geocode(&client, &candidate).await;
            if place.is_some() {
                break;
            }
        }
    }
    let Some(place) = place else {
        return Err(format!("找不到地点：{city}"));
    };
    let latitude = place
        .get("latitude")
        .and_then(Value::as_f64)
        .ok_or_else(|| "geocode missing latitude".to_string())?;
    let longitude = place
        .get("longitude")
        .and_then(Value::as_f64)
        .ok_or_else(|| "geocode missing longitude".to_string())?;
    let name = place
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or(city)
        .to_string();
    let country = place
        .get("country")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let admin = place
        .get("admin1")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();

    let forecast_url = format!(
        "https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}\
         &current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code\
         &daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max\
         &timezone=auto&forecast_days=3"
    );
    let forecast: Value = client
        .get(&forecast_url)
        .send()
        .await
        .map_err(|error| format!("forecast request: {error}"))?
        .json()
        .await
        .map_err(|error| format!("forecast body: {error}"))?;

    let current = forecast.get("current").cloned().unwrap_or(Value::Null);
    let temperature = current.get("temperature_2m").and_then(Value::as_f64);
    let apparent = current.get("apparent_temperature").and_then(Value::as_f64);
    let humidity = current.get("relative_humidity_2m").and_then(Value::as_f64);
    let wind = current.get("wind_speed_10m").and_then(Value::as_f64);
    let code = current.get("weather_code").and_then(Value::as_i64);

    let daily = forecast.get("daily").cloned().unwrap_or(Value::Null);
    let dates = daily
        .get("time")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut days: Vec<Value> = Vec::new();
    for (index, date) in dates.iter().enumerate() {
        let day_code = daily
            .get("weather_code")
            .and_then(Value::as_array)
            .and_then(|items| items.get(index))
            .and_then(Value::as_i64);
        days.push(json!({
            "date": date.as_str().unwrap_or_default(),
            "description": day_code.map(describe).unwrap_or("未知"),
            "max": daily.get("temperature_2m_max").and_then(Value::as_array).and_then(|items| items.get(index)).and_then(Value::as_f64),
            "min": daily.get("temperature_2m_min").and_then(Value::as_array).and_then(|items| items.get(index)).and_then(Value::as_f64),
            "precip": daily.get("precipitation_probability_max").and_then(Value::as_array).and_then(|items| items.get(index)).and_then(Value::as_i64),
        }));
    }

    let place_label = [country.as_str(), admin.as_str()]
        .iter()
        .filter(|part| !part.is_empty())
        .copied()
        .collect::<Vec<_>>()
        .join(" ");
    let mut text = format!(
        "{name}（{place_label}）现在 {:.1}℃，体感 {:.1}℃，{}",
        temperature.unwrap_or_default(),
        apparent.unwrap_or_default(),
        code.map(describe).unwrap_or("未知")
    );
    if let Some(humidity) = humidity {
        text.push_str(&format!("，湿度 {humidity:.0}%"));
    }
    if let Some(wind) = wind {
        text.push_str(&format!("，风速 {wind:.0} km/h"));
    }
    text.push('。');
    for (index, day) in days.iter().enumerate() {
        let label = match index {
            0 => "今天",
            1 => "明天",
            _ => "后天",
        };
        let max = day.get("max").and_then(Value::as_f64).unwrap_or_default();
        let min = day.get("min").and_then(Value::as_f64).unwrap_or_default();
        let date = day.get("date").and_then(Value::as_str).unwrap_or_default();
        let description = day
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("未知");
        text.push_str(&format!(
            "{label}（{date}）：{description}，{min:.1}~{max:.1}℃"
        ));
        if let Some(precip) = day.get("precip").and_then(Value::as_i64) {
            text.push_str(&format!("，降水概率 {precip}%"));
        }
        text.push('。');
    }

    Ok(json!({
        "place": format!("{name} {place_label}").trim().to_string(),
        "latitude": latitude,
        "longitude": longitude,
        "current": {
            "temperature": temperature,
            "apparent": apparent,
            "humidity": humidity,
            "wind": wind,
            "code": code,
            "description": code.map(describe),
        },
        "daily": days,
        "text": text,
        "source": "Open-Meteo",
    }))
}

#[cfg(test)]
mod tests {
    use super::describe;

    #[test]
    fn maps_wmo_weather_codes() {
        assert_eq!(describe(0), "晴");
        assert_eq!(describe(3), "阴");
        assert_eq!(describe(61), "雨");
        assert_eq!(describe(71), "雪");
        assert_eq!(describe(95), "雷阵雨");
        assert_eq!(describe(999), "未知");
    }
}
