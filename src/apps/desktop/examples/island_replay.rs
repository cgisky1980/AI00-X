//! 灵动岛桌面启动意图回放与 A/B 基线。
//!
//! 场景样本 → 规则判定（A）→ 同批场景叠加 JEV 预测（B），输出 JSON + Markdown。
//!
//! ```text
//! island_replay --scenarios scripts/jev/launch_scenarios.json
//! island_replay --scenarios scripts/jev/launch_scenarios.json \
//!   --predictions .ai00-x-dev/jev/launch/predictions.json \
//!   --out .ai00-x-dev/jev/launch/report.json \
//!   --markdown .ai00-x-dev/jev/launch/report.md
//! island_replay --scenarios scripts/jev/launch_scenarios.json --resolve
//! ```

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use ai00_x_desktop_lib::island_launch::catalog;
use ai00_x_desktop_lib::island_launch::launch;
use ai00_x_desktop_lib::island_launch::rules::{self, ActionDecision};
use ai00_x_desktop_lib::island_launch::{
    aliases, learning, target_available, IslandRoute, LaunchRequest, LaunchTarget,
};
use serde::Deserialize;
use serde_json::json;

fn classify(text: &str, jev_label: Option<&str>) -> ActionDecision {
    let app_names = catalog::installed_app_names();
    rules::classify_action_with_apps(text, jev_label, &app_names)
}

#[derive(Debug, Deserialize)]
struct Scenario {
    id: String,
    text: String,
    expect: String,
    #[serde(default)]
    target: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    phrase: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Prediction {
    id: String,
    #[serde(default)]
    voice: String,
    prediction: String,
    #[serde(default)]
    latency_ms: f64,
}

#[derive(Debug, Default, Clone)]
struct Metrics {
    total: usize,
    correct: usize,
    false_launch: usize,
    missed_launch: usize,
}

impl Metrics {
    fn record(&mut self, expected: &str, decision: &ActionDecision, matched: bool) -> bool {
        self.total += 1;
        let predicted = predicted_kind(decision);
        if matched {
            self.correct += 1;
        }
        if predicted == "launch" && expected != "launch" {
            self.false_launch += 1;
        }
        if expected == "launch" && predicted != "launch" {
            self.missed_launch += 1;
        }
        matched
    }

    fn accuracy(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.correct as f64 / self.total as f64
        }
    }
}

fn predicted_kind(decision: &ActionDecision) -> &'static str {
    match decision {
        ActionDecision::Launch { .. } => "launch",
        ActionDecision::Alias { .. } => "alias",
        ActionDecision::NoLaunch { .. } => "no_launch",
        ActionDecision::UiTask { .. } => "ui_task",
        ActionDecision::UiStop => "ui_stop",
        ActionDecision::None => "none",
    }
}

fn target_matches(expected: Option<&str>, actual: &str) -> bool {
    match expected {
        None => true,
        Some(expected) => {
            let expected = rules::normalize_phrase(expected);
            let actual = rules::normalize_phrase(actual);
            expected == actual || actual.contains(&expected) || expected.contains(&actual)
        }
    }
}

fn scenario_matches(scenario: &Scenario, decision: &ActionDecision) -> bool {
    match scenario.expect.as_str() {
        "launch" => match decision {
            ActionDecision::Launch { query, .. } => {
                target_matches(scenario.target.as_deref(), query)
            }
            _ => false,
        },
        "alias" => match decision {
            ActionDecision::Alias {
                phrase,
                target_query,
            } => {
                let phrase_ok = scenario
                    .phrase
                    .as_deref()
                    .map(|expected| rules::normalize_phrase(expected) == *phrase)
                    .unwrap_or(true);
                phrase_ok && target_matches(scenario.target.as_deref(), target_query)
            }
            _ => false,
        },
        "no_launch" => match decision {
            ActionDecision::NoLaunch { reason } => scenario
                .reason
                .as_deref()
                .map(|expected| expected == reason.as_str())
                .unwrap_or(true),
            _ => false,
        },
        "ui_task" => match decision {
            ActionDecision::UiTask { launch_query } => {
                match (scenario.target.as_deref(), launch_query.as_deref()) {
                    (None, _) => true,
                    (Some(expected), Some(actual)) => target_matches(Some(expected), actual),
                    (Some(_), None) => false,
                }
            }
            _ => false,
        },
        "ui_stop" => matches!(decision, ActionDecision::UiStop),
        "none" => matches!(decision, ActionDecision::None),
        _ => false,
    }
}

fn base_id(id: &str) -> String {
    let mut value = id.to_string();
    for suffix in ["-huihui", "-kangkang", "-yaoyao"] {
        if value.ends_with(suffix) {
            value.truncate(value.len() - suffix.len());
            break;
        }
    }
    for suffix in ["-n10", "-n5"] {
        if value.ends_with(suffix) {
            value.truncate(value.len() - suffix.len());
            break;
        }
    }
    value
}

fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let index = ((values.len() - 1) as f64 * p).round() as usize;
    values[index.min(values.len() - 1)]
}

fn main() {
    let mut scenarios_path = PathBuf::from("scripts/jev/launch_scenarios.json");
    let mut predictions_path = None;
    let mut out_path = PathBuf::from(".ai00-x-dev/jev/launch/report.json");
    let mut markdown_path = PathBuf::from(".ai00-x-dev/jev/launch/report.md");
    let mut resolve = false;
    let mut launch_id = None;
    let mut query = None;
    let mut alias_selftest = false;
    let mut route_json = false;
    let mut shortcut_selftest = false;
    let mut learning_selftest = false;
    let mut capture_selftest = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--scenarios" => {
                scenarios_path = args.next().map(PathBuf::from).expect("--scenarios path")
            }
            "--predictions" => {
                predictions_path = args.next().map(PathBuf::from);
            }
            "--out" => out_path = args.next().map(PathBuf::from).expect("--out path"),
            "--markdown" => {
                markdown_path = args.next().map(PathBuf::from).expect("--markdown path")
            }
            "--resolve" => resolve = true,
            "--launch" => launch_id = args.next(),
            "--query" => query = args.next(),
            "--alias-selftest" => alias_selftest = true,
            "--route-json" => route_json = true,
            "--shortcut-selftest" => shortcut_selftest = true,
            "--learning-selftest" => learning_selftest = true,
            "--capture-selftest" => capture_selftest = true,
            other => panic!("unknown argument: {other}"),
        }
    }

    let scenarios: Vec<Scenario> =
        serde_json::from_str(&std::fs::read_to_string(&scenarios_path).expect("read scenarios"))
            .expect("parse scenarios");
    println!("scenarios: {}", scenarios.len());

    if resolve {
        run_resolve(&scenarios);
        return;
    }
    if let Some(id) = launch_id {
        run_launch(&scenarios, &id);
        return;
    }
    if let Some(text) = query {
        run_query(&text);
        return;
    }
    if alias_selftest {
        run_alias_selftest();
        return;
    }
    if route_json {
        run_route_json();
        return;
    }
    if shortcut_selftest {
        run_shortcut_selftest();
        return;
    }
    if learning_selftest {
        run_learning_selftest();
        return;
    }
    if capture_selftest {
        run_capture_selftest();
        return;
    }

    let mut rules_metrics = Metrics::default();
    let mut rule_latencies = Vec::new();
    let mut mismatches = Vec::new();
    let mut per_tag: BTreeMap<String, Metrics> = BTreeMap::new();
    for scenario in &scenarios {
        let started = Instant::now();
        let decision = classify(&scenario.text, None);
        let elapsed_us = started.elapsed().as_secs_f64() * 1_000_000.0;
        rule_latencies.push(elapsed_us);
        let matched = scenario_matches(scenario, &decision);
        rules_metrics.record(&scenario.expect, &decision, matched);
        if !matched {
            mismatches.push(json!({
                "id": scenario.id,
                "text": scenario.text,
                "expect": scenario.expect,
                "actual": format!("{decision:?}"),
            }));
        }
        for tag in &scenario.tags {
            per_tag
                .entry(tag.clone())
                .or_default()
                .record(&scenario.expect, &decision, matched);
        }
    }

    let predictions: Vec<Prediction> = predictions_path
        .as_deref()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .map(|raw| serde_json::from_str(&raw).expect("parse predictions"))
        .unwrap_or_default();
    let scenario_by_id: HashMap<&str, &Scenario> = scenarios
        .iter()
        .map(|scenario| (scenario.id.as_str(), scenario))
        .collect();

    let mut combined_metrics = Metrics::default();
    let mut per_voice: BTreeMap<String, Metrics> = BTreeMap::new();
    let mut jev_latencies = Vec::new();
    let mut combined_latencies = Vec::new();
    let mut combined_mismatches = Vec::new();
    let mut jev_labels: BTreeMap<String, usize> = BTreeMap::new();
    let mut jev_desktop_launch = (0usize, 0usize);
    let mut jev_desktop_no_launch = (0usize, 0usize);
    for prediction in &predictions {
        let Some(scenario) = scenario_by_id.get(base_id(&prediction.id).as_str()) else {
            continue;
        };
        let started = Instant::now();
        let decision = classify(&scenario.text, Some(prediction.prediction.as_str()));
        let rule_us = started.elapsed().as_secs_f64() * 1_000_000.0;
        rule_latencies.push(rule_us);
        combined_latencies.push(prediction.latency_ms + rule_us / 1000.0);
        jev_latencies.push(prediction.latency_ms);
        let matched = scenario_matches(scenario, &decision);
        combined_metrics.record(&scenario.expect, &decision, matched);
        let voice = if prediction.voice.is_empty() {
            "unknown".to_string()
        } else {
            prediction.voice.clone()
        };
        per_voice
            .entry(voice)
            .or_default()
            .record(&scenario.expect, &decision, matched);
        *jev_labels.entry(prediction.prediction.clone()).or_default() += 1;
        if prediction.prediction == "桌面操作" {
            if scenario.expect == "launch" {
                jev_desktop_launch.0 += 1;
                jev_desktop_launch.1 += 1;
            } else if scenario.expect == "no_launch" || scenario.expect == "none" {
                jev_desktop_no_launch.0 += 1;
                jev_desktop_no_launch.1 += 1;
            }
        } else {
            if scenario.expect == "launch" {
                jev_desktop_launch.0 += 1;
            } else if scenario.expect == "no_launch" || scenario.expect == "none" {
                jev_desktop_no_launch.0 += 1;
            }
        }
        if !matched {
            combined_mismatches.push(json!({
                "id": prediction.id,
                "text": scenario.text,
                "jev": prediction.prediction,
                "expect": scenario.expect,
                "actual": format!("{decision:?}"),
            }));
        }
    }

    let p50_rules = percentile(&mut rule_latencies, 0.50);
    let p95_rules = percentile(&mut rule_latencies, 0.95);
    let p50_jev = percentile(&mut jev_latencies, 0.50);
    let p95_jev = percentile(&mut jev_latencies, 0.95);
    let p50_combined = percentile(&mut combined_latencies, 0.50);
    let p95_combined = percentile(&mut combined_latencies, 0.95);

    let report = json!({
        "scenarios": scenarios_path,
        "predictions": predictions_path,
        "rules": {
            "total": rules_metrics.total,
            "accuracy": rules_metrics.accuracy(),
            "false_launch": rules_metrics.false_launch,
            "missed_launch": rules_metrics.missed_launch,
            "latency_us_p50": p50_rules,
            "latency_us_p95": p95_rules,
            "mismatches": mismatches,
            "per_tag": per_tag.iter().map(|(tag, metrics)| json!({
                "tag": tag,
                "total": metrics.total,
                "accuracy": metrics.accuracy(),
                "false_launch": metrics.false_launch,
                "missed_launch": metrics.missed_launch,
            })).collect::<Vec<_>>(),
        },
        "rules_plus_jev": {
            "total": combined_metrics.total,
            "accuracy": combined_metrics.accuracy(),
            "false_launch": combined_metrics.false_launch,
            "missed_launch": combined_metrics.missed_launch,
            "latency_ms_p50": p50_combined,
            "latency_ms_p95": p95_combined,
            "jev_latency_ms_p50": p50_jev,
            "jev_latency_ms_p95": p95_jev,
            "mismatches": combined_mismatches,
            "per_voice": per_voice.iter().map(|(voice, metrics)| json!({
                "voice": voice,
                "total": metrics.total,
                "accuracy": metrics.accuracy(),
                "false_launch": metrics.false_launch,
                "missed_launch": metrics.missed_launch,
            })).collect::<Vec<_>>(),
        },
        "jev_alone": {
            "labels": jev_labels,
            "launch_total": jev_desktop_launch.0,
            "launch_as_desktop": jev_desktop_launch.1,
            "non_launch_total": jev_desktop_no_launch.0,
            "non_launch_as_desktop": jev_desktop_no_launch.1,
        },
    });

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).expect("create report dir");
    }
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&report).expect("serialize report"),
    )
    .expect("write report");
    if let Some(parent) = markdown_path.parent() {
        std::fs::create_dir_all(parent).expect("create markdown dir");
    }
    std::fs::write(&markdown_path, markdown(&report)).expect("write markdown");

    println!(
        "A rules: {}/{} accuracy={:.4} false_launch={} missed_launch={} p95={:.0}us",
        rules_metrics.correct,
        rules_metrics.total,
        rules_metrics.accuracy(),
        rules_metrics.false_launch,
        rules_metrics.missed_launch,
        p95_rules
    );
    if !predictions.is_empty() {
        println!(
            "B rules+jev: {}/{} accuracy={:.4} false_launch={} missed_launch={} p95={:.0}ms",
            combined_metrics.correct,
            combined_metrics.total,
            combined_metrics.accuracy(),
            combined_metrics.false_launch,
            combined_metrics.missed_launch,
            p95_combined
        );
    }
    println!(
        "wrote {} and {}",
        out_path.display(),
        markdown_path.display()
    );
    if !mismatches.is_empty() {
        for mismatch in &mismatches {
            println!("A mismatch: {mismatch}");
        }
        std::process::exit(1);
    }
}

fn markdown(report: &serde_json::Value) -> String {
    let rules = &report["rules"];
    let mut out = String::new();
    out.push_str("# 灵动岛桌面启动意图 A/B 基线\n\n");
    out.push_str(&format!(
        "- 场景数：{}\n- 规则判定准确率：{:.2}%\n- 误启动：{}\n- 漏启动：{}\n- 规则延迟 P50/P95：{:.0} / {:.0} µs\n\n",
        rules["total"],
        rules["accuracy"].as_f64().unwrap_or(0.0) * 100.0,
        rules["false_launch"],
        rules["missed_launch"],
        rules["latency_us_p50"].as_f64().unwrap_or(0.0),
        rules["latency_us_p95"].as_f64().unwrap_or(0.0),
    ));
    let combined = &report["rules_plus_jev"];
    out.push_str("## A：仅本地规则\n\n");
    out.push_str(
        "| 标签 | 样本 | 准确率 | 误启动 | 漏启动 |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    if let Some(tags) = rules["per_tag"].as_array() {
        for tag in tags {
            out.push_str(&format!(
                "| {} | {} | {:.0}% | {} | {} |\n",
                tag["tag"].as_str().unwrap_or(""),
                tag["total"],
                tag["accuracy"].as_f64().unwrap_or(0.0) * 100.0,
                tag["false_launch"],
                tag["missed_launch"],
            ));
        }
    }
    if combined["total"].as_u64().unwrap_or(0) > 0 {
        out.push_str("\n## B：规则 + JEV\n\n");
        out.push_str(&format!(
            "- 样本数：{}\n- 准确率：{:.2}%\n- 误启动：{}\n- 漏启动：{}\n- 端到端延迟 P50/P95：{:.0} / {:.0} ms（其中 JEV P50/P95 {:.0} / {:.0} ms）\n\n",
            combined["total"],
            combined["accuracy"].as_f64().unwrap_or(0.0) * 100.0,
            combined["false_launch"],
            combined["missed_launch"],
            combined["latency_ms_p50"].as_f64().unwrap_or(0.0),
            combined["latency_ms_p95"].as_f64().unwrap_or(0.0),
            combined["jev_latency_ms_p50"].as_f64().unwrap_or(0.0),
            combined["jev_latency_ms_p95"].as_f64().unwrap_or(0.0),
        ));
        out.push_str(
            "| 音色 | 样本 | 准确率 | 误启动 | 漏启动 |\n| --- | ---: | ---: | ---: | ---: |\n",
        );
        if let Some(voices) = combined["per_voice"].as_array() {
            for voice in voices {
                out.push_str(&format!(
                    "| {} | {} | {:.0}% | {} | {} |\n",
                    voice["voice"].as_str().unwrap_or(""),
                    voice["total"],
                    voice["accuracy"].as_f64().unwrap_or(0.0) * 100.0,
                    voice["false_launch"],
                    voice["missed_launch"],
                ));
            }
        }
    }
    let jev = &report["jev_alone"];
    if jev["launch_total"].as_u64().unwrap_or(0) > 0 {
        out.push_str("\n## JEV 单独作动作路由的偏差\n\n");
        out.push_str(&format!(
            "- 应启动样本中 JEV 判为桌面操作：{}/{}\n- 不应启动样本中 JEV 判为桌面操作：{}/{}\n\n",
            jev["launch_as_desktop"],
            jev["launch_total"],
            jev["non_launch_as_desktop"],
            jev["non_launch_total"],
        ));
        out.push_str(
            "JEV 是五类意图信号，不是启动开关；否定/问句/引用/故障描述必须由本地规则兜底。\n",
        );
    }
    out.push_str("\n## 结论口径\n\n");
    out.push_str("- 规则误启动必须为 0；问句、否定、引用、故障描述与改口都不执行启动。\n");
    out.push_str(
        "- JEV 只辅助动作判定，不能越过本地守卫；若加入 JEV 后误启动增加，保留规则优先。\n",
    );
    out.push_str("- 引用/委托类句子应回落到原分发器（`none`），不得被启动路由截走。\n");
    out.push_str("\n## 限制\n\n");
    out.push_str(
        "- 场景集是手写覆盖集，规则开发时已对照，100% 只说明覆盖了这些句式；不是盲测精度。\n",
    );
    out.push_str(
        "- 语音样本来自 3 个 SAPI 音色，真实口音、远场、回声与打断仍需独立真人录音复测。\n",
    );
    out.push_str("- 目标解析依赖本机安装；未安装的品牌会如实报不可用，不回退到猜测。\n");
    out
}

fn usage_store() -> Option<ai00_x_desktop_lib::usage_stats::storage::UsageStatsStore> {
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Some(path) = std::env::var_os("AI00_X_USAGE_DB") {
        paths.push(PathBuf::from(path));
    }
    paths.push(
        ai00_x_core::infrastructure::get_path_manager_arc()
            .user_data_dir()
            .join("usage_stats.db"),
    );
    // 示例二进制在 target/release/examples/，而正式客户端的库在
    // target/release/data/data/；向上找几层，便于开发机复现。
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(Path::to_path_buf);
        for _ in 0..4 {
            let Some(current) = dir else {
                break;
            };
            paths.push(current.join("data").join("data").join("usage_stats.db"));
            paths.push(current.join("data").join("usage_stats.db"));
            dir = current.parent().map(Path::to_path_buf);
        }
    }
    paths.push(PathBuf::from("target/release/data/data/usage_stats.db"));
    for path in paths {
        if path.exists() {
            match ai00_x_desktop_lib::usage_stats::storage::UsageStatsStore::open(&path) {
                Ok(store) => {
                    println!("usage db: {}", path.display());
                    return Some(store);
                }
                Err(error) => println!("usage db open failed at {}: {error}", path.display()),
            }
        }
    }
    None
}

fn run_learning_selftest() {
    let dir = PathBuf::from(".ai00-x-dev").join("jev");
    std::fs::create_dir_all(&dir).expect("create learning selftest dir");
    let path = dir.join("learning-selftest.json");
    let _ = std::fs::remove_file(&path);
    std::env::set_var("AI00_X_ISLAND_LEARNING_PATH", &path);

    learning::clear().expect("clear learning");
    learning::record("notFound", "工作浏览器", None, Vec::new(), None).expect("record");
    learning::record("notFound", "工作浏览器", None, Vec::new(), None).expect("record");
    let events = learning::list().expect("list learning");
    assert_eq!(events.len(), 1, "same signal should aggregate");
    assert_eq!(events[0].count, 2);
    learning::record(
        "ambiguous",
        "工作浏览器",
        None,
        vec!["Edge".to_string(), "Chrome".to_string()],
        None,
    )
    .expect("record ambiguous");
    assert_eq!(learning::list().expect("list learning").len(), 2);
    learning::clear().expect("clear learning");
    assert!(learning::list().expect("list learning").is_empty());
    let _ = std::fs::remove_file(&path);
    println!("learning selftest: OK (aggregate / ambiguous / clear)");
}

fn run_shortcut_selftest() {
    let apps = catalog::start_menu_apps();
    let mut resolved = 0usize;
    let mut existing = 0usize;
    for target in apps.iter().filter(|target| {
        target
            .path
            .as_deref()
            .is_some_and(|path| path.to_lowercase().ends_with(".lnk"))
    }) {
        let Some(path) = target.path.as_deref() else {
            continue;
        };
        let Some(exe) = catalog::resolve_shortcut_target(path) else {
            continue;
        };
        resolved += 1;
        if exe.exists() {
            existing += 1;
        }
        if resolved <= 5 {
            println!(
                "lnk: {} -> {} (exists={})",
                target.label,
                exe.display(),
                exe.exists()
            );
        }
    }
    assert!(resolved > 0, "expected at least one resolvable .lnk");
    assert!(existing > 0, "expected at least one existing .lnk target");
    let missing = LaunchTarget::shortcut("missing", "C:\\__ai00_missing__.lnk");
    assert!(
        !target_available(&missing),
        "missing lnk should be unavailable"
    );
    println!("shortcut selftest: OK ({resolved} resolved, {existing} existing)");
}

fn run_route_json() {
    let route = IslandRoute::Launch {
        request_id: "r1".to_string(),
        target: LaunchTarget::default_browser(),
        candidates: Vec::new(),
        decision: "rule".to_string(),
        latency_ms: 3,
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&route).expect("serialize route")
    );

    let ui = IslandRoute::UiTask {
        request_id: "r2".to_string(),
        text: "打开浏览器，点当前页第二篇文章".to_string(),
        message: "会先打开「默认浏览器」，再把界面操作交给工作台。".to_string(),
        launch: Some(LaunchTarget::default_browser()),
    };
    let ui_json = serde_json::to_string_pretty(&ui).expect("serialize ui task");
    assert!(ui_json.contains("\"kind\": \"uiTask\""));
    assert!(ui_json.contains("\"requestId\""));
    assert!(ui_json.contains("\"launch\""));
    assert!(!ui_json.contains("request_id"));
    println!("{ui_json}");

    let stop = IslandRoute::UiStop {
        message: "当前没有正在执行的界面操作；工作台任务没有停。".to_string(),
    };
    let stop_json = serde_json::to_string_pretty(&stop).expect("serialize ui stop");
    assert!(stop_json.contains("\"kind\": \"uiStop\""));
    println!("{stop_json}");
    println!("route json selftest: OK (launch / uiTask / uiStop)");
}

fn run_alias_selftest() {
    let dir = PathBuf::from(".ai00-x-dev").join("jev");
    std::fs::create_dir_all(&dir).expect("create selftest dir");
    let path = dir.join("aliases-selftest.json");
    let _ = std::fs::remove_file(&path);
    std::env::set_var("AI00_X_ISLAND_ALIAS_PATH", &path);

    let exe = std::env::current_exe().expect("current exe");
    let target = LaunchTarget::exe("selftest", exe.to_string_lossy().to_string(), "selftest");
    let saved = aliases::upsert("工作浏览器", target.clone()).expect("save alias");
    assert_eq!(saved.phrase, "工作浏览器");
    let found = aliases::lookup("“工作浏览器”")
        .expect("lookup alias")
        .expect("alias should exist");
    assert_eq!(found.target.id, target.id);
    assert!(
        target_available(&found.target),
        "existing exe should be available"
    );

    let removed = aliases::delete("工作浏览器").expect("delete alias");
    assert!(removed, "alias should be removed");
    assert!(
        aliases::lookup("工作浏览器")
            .expect("lookup after delete")
            .is_none(),
        "alias should be gone"
    );

    let missing = LaunchTarget::exe("missing", "C:\\__ai00_missing__\\nope.exe", "selftest");
    assert!(
        !target_available(&missing),
        "missing exe should be unavailable"
    );
    let _ = std::fs::remove_file(&path);
    println!("alias selftest: OK (save / lookup / delete / uninstall)");
}

fn run_capture_selftest() {
    match ai00_x_desktop_lib::island_cua::capture_foreground() {
        Ok(context) => {
            println!(
                "capture: {} | process={} pid={} hwnd={} rect={}x{} at {},{}",
                context.title,
                context.process_name,
                context.process_id,
                context.window_id,
                context.rect.width,
                context.rect.height,
                context.rect.left,
                context.rect.top
            );
            match context.screenshot_path.as_deref() {
                Some(path) => {
                    let exists = std::path::Path::new(path).exists();
                    println!("screenshot: {path} (exists={exists})");
                    assert!(exists, "screenshot file must exist");
                }
                None => println!("screenshot: none"),
            }
            println!("capture selftest: OK");
        }
        Err(error) => panic!("capture selftest failed: {error}"),
    }
}

fn run_query(text: &str) {
    let decision = classify(text, None);
    println!("decision: {decision:?}");
    let ActionDecision::Launch { query, .. } = decision else {
        return;
    };
    let store = usage_store();
    match catalog::resolve(&query, store.as_ref()) {
        catalog::Resolution::One(target) => println!(
            "{query} -> [{}] {} ({:?}) process={:?} path={:?}",
            target.label, target.source, target.kind, target.process_name, target.path
        ),
        catalog::Resolution::Many(candidates) => {
            println!("{query} -> candidates");
            for target in candidates {
                println!(
                    "  - [{}] {} ({:?})",
                    target.label, target.source, target.kind
                );
            }
        }
        catalog::Resolution::None => println!("{query} -> not found"),
    }
}

fn run_launch(scenarios: &[Scenario], id: &str) {
    let scenario = scenarios
        .iter()
        .find(|scenario| scenario.id == id)
        .unwrap_or_else(|| panic!("scenario id not found: {id}"));
    let decision = classify(&scenario.text, None);
    let ActionDecision::Launch { query, .. } = decision else {
        panic!("scenario is not a launch: {id}");
    };
    let store = usage_store();
    let target = match catalog::resolve(&query, store.as_ref()) {
        catalog::Resolution::One(target) => target,
        catalog::Resolution::Many(candidates) => candidates[0].clone(),
        catalog::Resolution::None => panic!("target not found: {query}"),
    };
    let request = LaunchRequest {
        request_id: format!("replay-{id}"),
        target,
    };
    let receipt = launch::launch(&request);
    println!(
        "{}",
        serde_json::to_string_pretty(&receipt).expect("serialize receipt")
    );
}

fn run_resolve(scenarios: &[Scenario]) {
    let store = usage_store();
    for scenario in scenarios
        .iter()
        .filter(|scenario| scenario.expect == "launch")
    {
        let decision = classify(&scenario.text, None);
        let ActionDecision::Launch { query, .. } = decision else {
            println!("{}: not a launch decision", scenario.id);
            continue;
        };
        match catalog::resolve(&query, store.as_ref()) {
            catalog::Resolution::One(target) => println!(
                "{}: {query} -> [{}] {} ({:?}) process={:?}",
                scenario.id, target.label, target.source, target.kind, target.process_name
            ),
            catalog::Resolution::Many(candidates) => {
                println!("{}: {query} -> candidates", scenario.id);
                for target in candidates {
                    println!(
                        "  - [{}] {} ({:?})",
                        target.label, target.source, target.kind
                    );
                }
            }
            catalog::Resolution::None => println!("{}: {query} -> not found", scenario.id),
        }
    }
}
