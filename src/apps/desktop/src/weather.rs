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

/// 地理编码结果（统一 Open-Meteo 与 OpenStreetMap 两路来源）。
struct Place {
    name: String,
    country: String,
    admin: String,
    latitude: f64,
    longitude: f64,
}

fn has_cjk(text: &str) -> bool {
    text.chars().any(|c| matches!(c as u32, 0x3400..=0x9fff))
}

/// Open-Meteo 地理编码：取人口最多的同名地点。
///
/// 该接口按 `language=zh` 返回本地化名称，查询简体「东京」「伦敦」会只命中
/// 国内小镇/加拿大同名城市；英文常用名（Tokyo/London）或繁体名能正确命中。
/// 因此这里的名字选择交给调用方（天气提示词要求国外城市给英文常用名）。
async fn geocode_open_meteo(
    client: &reqwest::Client,
    query: &str,
    language: &str,
) -> Option<Place> {
    let url = format!(
        "https://geocoding-api.open-meteo.com/v1/search?name={}&count=10&language={language}&format=json",
        urlencoding::encode(query)
    );
    let response: Value = client.get(&url).send().await.ok()?.json().await.ok()?;
    let items = response.get("results").and_then(Value::as_array)?;
    let best = items
        .iter()
        .max_by_key(|place| place.get("population").and_then(Value::as_u64).unwrap_or(0))?;
    Some(Place {
        name: best
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or(query)
            .to_string(),
        country: best
            .get("country")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        admin: best
            .get("admin1")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        latitude: best.get("latitude").and_then(Value::as_f64)?,
        longitude: best.get("longitude").and_then(Value::as_f64)?,
    })
}

/// OpenStreetMap Nominatim：补 Open-Meteo 在中文小地名（旗/县/镇）上的缺失，
/// 以及简体大城市名（「东京」「伦敦」）被本地化名称带偏的问题。尽力而为，
/// 失败（含限流/502）返回 None，由调用方回落到 Open-Meteo。
async fn geocode_nominatim(client: &reqwest::Client, query: &str) -> Option<Place> {
    let url = format!(
        "https://nominatim.openstreetmap.org/search?q={}&format=jsonv2&limit=5&accept-language=zh-CN",
        urlencoding::encode(query)
    );
    let items: Vec<Value> = client
        .get(&url)
        .header("User-Agent", "Ai00-X/1.0 (desktop weather lookup)")
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()?;
    let score = |item: &Value| -> f64 {
        let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
        let display = item
            .get("display_name")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let mut value: f64 = 0.0;
        if name == query {
            value += 4.0;
        } else if !name.is_empty() && (query.contains(name) || name.contains(query)) {
            value += 2.0;
        }
        if display.contains(query) {
            value += 1.0;
        }
        value += item
            .get("importance")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if let Some(rank) = item.get("place_rank").and_then(Value::as_u64) {
            // 行政区划比道路/兴趣点更适合作天气定位。
            if rank <= 16 {
                value += 0.5;
            }
        }
        value
    };
    let first = items
        .iter()
        .max_by(|left, right| score(left).total_cmp(&score(right)))?;
    let clean_name = |raw: &str| {
        raw.split(';')
            .map(str::trim)
            .find(|part| !part.is_empty())
            .unwrap_or_default()
            .to_string()
    };
    let display = first
        .get("display_name")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let parts: Vec<String> = display
        .split(',')
        .map(&clean_name)
        .filter(|part| !part.is_empty() && !part.chars().all(|c| c.is_ascii_digit()))
        .collect();
    Some(Place {
        name: clean_name(first.get("name").and_then(Value::as_str).unwrap_or(query)),
        country: parts.last().cloned().unwrap_or_default(),
        admin: parts
            .get(parts.len().saturating_sub(2))
            .cloned()
            .unwrap_or_default(),
        latitude: first.get("lat").and_then(Value::as_str)?.parse().ok()?,
        longitude: first.get("lon").and_then(Value::as_str)?.parse().ok()?,
    })
}

/// 地理编码：查不到时按「最后一个词 → 末尾 4/3/2 个字」逐级退化。
///
/// 模型常把国家/州一起带上（「澳大利亚墨尔本」），而 Open-Meteo 的地理编码只认
/// 城市名（「墨尔本」）。逐级剥离比维护国家词表稳，也不依赖语言。
/// 中文输入先试 Nominatim（能直接解析「内蒙古杭锦旗」「东京」），失败再走
/// Open-Meteo 并按人口选同名地点（避免把「东京」解析成江苏小镇）。
async fn geocode(client: &reqwest::Client, city: &str) -> Option<Place> {
    let mut place = if has_cjk(city) {
        match geocode_nominatim(client, city).await {
            Some(found) => Some(found),
            None => geocode_open_meteo(client, city, "zh").await,
        }
    } else {
        match geocode_open_meteo(client, city, "zh").await {
            Some(found) => Some(found),
            None => geocode_nominatim(client, city).await,
        }
    };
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
            place = if has_cjk(&candidate) {
                match geocode_nominatim(client, &candidate).await {
                    Some(found) => Some(found),
                    None => geocode_open_meteo(client, &candidate, "zh").await,
                }
            } else {
                geocode_open_meteo(client, &candidate, "zh").await
            };
            if place.is_some() {
                break;
            }
        }
    }
    place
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
    let latitude = place.latitude;
    let longitude = place.longitude;
    let name = place.name;
    let country = place.country;
    let admin = place.admin;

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
