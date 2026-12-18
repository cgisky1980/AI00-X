//! 纯文本桌面启动动作判定。
//!
//! 只回答「这句话是不是一个启动命令、要启动什么」，不接触应用目录与操作系统。
//! 这样同一份规则可以同时用于在线分发和离线回放（`examples/island_replay.rs`）。

use std::sync::OnceLock;

use regex::Regex;
use serde::Serialize;

/// 动作判定结果。
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ActionDecision {
    /// 明确的启动命令；`query` 是清理后的目标描述。
    Launch {
        query: String,
        verb: String,
        confidence: f32,
    },
    /// 明确要求保存个人叫法。
    Alias {
        phrase: String,
        target_query: String,
    },
    /// 看起来像启动，但守卫判定不应执行。
    NoLaunch { reason: NoLaunchReason },
    /// 需要观察/操作当前界面（Computer Use）；可选同时先启动一个本地目标。
    UiTask { launch_query: Option<String> },
    /// 停止或纠正界面操作；不停止工作台任务。
    UiStop,
    /// 与本路由无关。
    None,
}

/// 不启动的可解释原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum NoLaunchReason {
    /// 问句：「怎么打开浏览器」「浏览器怎么打开」。
    Question,
    /// 否定：「别打开浏览器」。
    Negation,
    /// 引用/提及：「说“打开浏览器”是什么意思」。
    Quoted,
    /// 改口：「打开浏览器，算了」。
    Cancelled,
    /// 故障描述：「浏览器打不开」。
    Failure,
    /// 状态询问：「打开浏览器了吗」。
    Status,
    /// 指代不明：「打开那个」。
    Reference,
    /// 缺少目标：「打开」。
    MissingTarget,
}

impl NoLaunchReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Question => "question",
            Self::Negation => "negation",
            Self::Quoted => "quoted",
            Self::Cancelled => "cancelled",
            Self::Failure => "failure",
            Self::Status => "status",
            Self::Reference => "reference",
            Self::MissingTarget => "missingTarget",
        }
    }

    pub fn message(self) -> &'static str {
        match self {
            Self::Question => "这是提问，不会启动程序。",
            Self::Negation => "听到的是否定，不启动。",
            Self::Quoted => "这句是在提到「打开…」，没有执行启动。",
            Self::Cancelled => "你随后改口取消了，不启动。",
            Self::Failure => "这是在描述打不开，不会重复启动。",
            Self::Status => "这是状态询问，不启动。",
            Self::Reference => "目标还不明确，请说出具体程序名。",
            Self::MissingTarget => "没有听清要打开哪个程序。",
        }
    }
}

fn regex_of<'a>(slot: &'a OnceLock<Regex>, pattern: &str) -> &'a Regex {
    slot.get_or_init(|| Regex::new(pattern).expect("island_launch static regex"))
}

static QUESTION_RE: OnceLock<Regex> = OnceLock::new();
static FAILURE_RE: OnceLock<Regex> = OnceLock::new();
static STATUS_RE: OnceLock<Regex> = OnceLock::new();
static NEGATION_RE: OnceLock<Regex> = OnceLock::new();
static QUOTED_MENTION_RE: OnceLock<Regex> = OnceLock::new();
static QUOTE_PAIR_RE: OnceLock<Regex> = OnceLock::new();
static CANCEL_RE: OnceLock<Regex> = OnceLock::new();
static TASK_LEADING_RE: OnceLock<Regex> = OnceLock::new();
static TASK_SIGNAL_RE: OnceLock<Regex> = OnceLock::new();
static ALIAS_STATEMENT_RE: OnceLock<Regex> = OnceLock::new();
static ALIAS_REMEMBER_RE: OnceLock<Regex> = OnceLock::new();
static OPEN_BEFORE_RE: OnceLock<Regex> = OnceLock::new();
static VERB_FIRST_RE: OnceLock<Regex> = OnceLock::new();
static LAUNCH_LEADING_RE: OnceLock<Regex> = OnceLock::new();
static QUOTE_CHARS_RE: OnceLock<Regex> = OnceLock::new();
static CLAUSE_SPLIT_RE: OnceLock<Regex> = OnceLock::new();
static UI_TASK_RE: OnceLock<Regex> = OnceLock::new();
static UI_STOP_RE: OnceLock<Regex> = OnceLock::new();

fn question_re() -> &'static Regex {
    regex_of(
        &QUESTION_RE,
        r"(?:怎么|如何|怎样|为什么|为啥|什么是|啥是|什么是|是否|是不是|能不能|可不可以|能否|会不会|有没有|哪里|哪个|哪款|打开了没有|打开了吗|启动了吗|开了没|开没开)",
    )
}

fn failure_re() -> &'static Regex {
    regex_of(
        &FAILURE_RE,
        r"(?:打不开|开不了|启动不了|无法打开|没法打开|没能打开|没反应|闪退|崩溃|报错了)",
    )
}

fn status_re() -> &'static Regex {
    regex_of(
        &STATUS_RE,
        r"(?:打开了吗|启动了吗|开了没|开没开|打开了没有|是不是打开了|已经打开了吗|在运行吗)",
    )
}

fn negation_re() -> &'static Regex {
    regex_of(
        &NEGATION_RE,
        r"(?:别|不要|不用|先别|甭|勿|不是让你|没让你|谁让你|没叫你|别再|不要再)\s*(?:再|给我|帮我|替我|帮忙)?\s*(?:把|将)?\s*[^，,。；;]{0,12}?(?:打开|启动|运行|开一下|开下|开启)",
    )
}

fn quoted_mention_re() -> &'static Regex {
    regex_of(
        &QUOTED_MENTION_RE,
        r"(?:说|叫|提到|所谓|指的是|意思是|写着|念|读)\s*(?:是|要|的是)?\s*(?:打开|启动|运行)",
    )
}

fn quote_pair_re() -> &'static Regex {
    regex_of(&QUOTE_PAIR_RE, r#"[“"「『'][^”"」』']{0,80}[”"」』']"#)
}

fn cancel_re() -> &'static Regex {
    regex_of(
        &CANCEL_RE,
        r"(?:算了|不用了|不开了|别开了|取消|当我没说|还是不开了|先不开了|不要了|不必了)",
    )
}

fn task_leading_re() -> &'static Regex {
    regex_of(
        &TASK_LEADING_RE,
        r"^(?:(?:请|麻烦|帮我|给我|替我|帮忙|你|您)\s*)*\s*(?:调研|调查|研究|写|整理|生成|分析|制作|安排|提醒|创建|设计|翻译|对比|总结|计划|报告|提纲|做|列|准备|查)",
    )
}

fn task_signal_re() -> &'static Regex {
    regex_of(
        &TASK_SIGNAL_RE,
        r"(?:调研|调查|研究|整理|生成|分析|制作|安排|提醒|创建|设计|翻译|对比|总结|计划|报告|提纲|周报|邮件|幻灯片|方案|文档)",
    )
}

fn alias_statement_re() -> &'static Regex {
    regex_of(
        &ALIAS_STATEMENT_RE,
        r#"^(?:以后|从现在起|往后|记住|请记住|记一下)[，,]?\s*(?:我说|我说过|我说的是|把|将)?\s*[“"「']?(?P<phrase>[^，,。；;”"」']{1,20})[”"」']?\s*(?:就是|代表|指的是|等于|记成|记为|叫成)\s*[“"「']?(?P<target>[^，,。；;”"」']{1,40})[”"」']?[。！!]?\s*$"#,
    )
}

fn alias_remember_re() -> &'static Regex {
    regex_of(
        &ALIAS_REMEMBER_RE,
        r#"^(?:把|将)?\s*[“"「']?(?P<phrase>[^，,。；;”"」']{1,20})[”"」']?\s*(?:记成|记为|叫成)\s*[“"「']?(?P<target>[^，,。；;”"」']{1,40})[”"」']?[。！!]?\s*$"#,
    )
}

fn open_before_re() -> &'static Regex {
    regex_of(
        &OPEN_BEFORE_RE,
        r"^(?:(?:请|麻烦|帮我|给我|替我|帮忙|你|您|我想|我要|想要|想|需要|是|而是|还是|改成|换成)\s*)*\s*(?:把|将)?\s*(?P<target>[^，,。；;!?！？]{1,40}?)\s*(?P<verb>打开|启动|运行|开启)(?:一下|下)?(?:吧|呗|啊|呀|嘛)?\s*$",
    )
}

fn verb_first_re() -> &'static Regex {
    regex_of(
        &VERB_FIRST_RE,
        r"^(?:(?:请|麻烦|帮我|给我|替我|帮忙|你|您|我想|我要|想要|想|需要|是|而是|还是|改成|换成)\s*)*\s*(?P<verb>打开|启动|运行|开一下|开下|开启|开)\s*(?:一下|下)?\s*(?P<target>[^，,。；;!?！？]{1,40})\s*$",
    )
}

fn launch_leading_re() -> &'static Regex {
    regex_of(
        &LAUNCH_LEADING_RE,
        r"^(?:(?:请|麻烦|帮我|给我|替我|帮忙|你|您|我想|我要|想要|想|需要|是|而是|还是|改成|换成)\s*)*\s*(?:把|将)?\s*[^，,。；;]{0,12}?(?:打开|启动|运行|开一下|开下|开启|开)",
    )
}

fn quote_chars_re() -> &'static Regex {
    regex_of(&QUOTE_CHARS_RE, r#"[“”"「」『』']"#)
}

fn clause_split_re() -> &'static Regex {
    regex_of(&CLAUSE_SPLIT_RE, r"[，,。；;\n]+|然后|接着|随后|再")
}

/// 需要看/操作当前界面的动作词。只认带界面对象的动词，避免把「点外卖」
/// 或「这个按钮是干什么的」当成界面操作。
fn ui_task_re() -> &'static Regex {
    regex_of(
        &UI_TASK_RE,
        r"(?:点击|点一下|点开|点(?:当前|这个|那个|这页|页面|网页|窗口|左边|右边|上面|下面)|滚动|拖动|拖拽|填写|填入|输入到|勾选|截图|截屏|打字|键入|粘贴|读取(?:当前|这个|这页|页面|网页|窗口|表格)|(?:发送|发)(?:消息|信息|文本|文字|一句|一条|这条|这个|给)|回复(?:一下|消息|这条|这个|他|她|它)|(?:当前|这个|这页|页面|网页|窗口)[^，,。；;]{0,14}(?:点击|点一下|滚动|拖动|填写|输入|勾选|选中|截图)|(?:当前|这个|这页|页面|网页|窗口)[^。；;]{0,30}(?:发送|回复|打字|键入|粘贴)|(?:字号|缩放)[^，,。；;]{0,8}(?:调大|调小|放大|缩小|一档)|(?:这页|当前页面|当前窗口|这个窗口)[^，,。；;]{0,10}(?:表格|内容|文字)[^，,。；;]{0,10}(?:整理|提取|读取|导出)|(?:打开|点开|进入|查看)[^，,。；;]{0,12}(?:当前|这个|这页|页面|网页|窗口)[^，,。；;]{0,10}(?:第[一二三四五六七八九十0-9]+(?:篇|条|个|项)|[上下]一(?:篇|条|个|项)|文章|链接|结果|表格)|(?:到|去|在|进|从)\s*(?i:(?:q\s*q|微信|weixin|we\s*chat|vx|钉钉|飞书|lark|记事本|计算器|终端|powershell|vscode|vs\s*code|word|excel|wps))\s*(?:里面|里头|里|中|上|窗口|界面|页面)?[^。；;\n]{0,40}(?:找|查|看|搜|翻|点|发|回复|打字|输入|粘贴|发送|操作)|(?:找|查找|寻找|搜)\s*(?:一下|下|找)?\s*(?i:(?:q\s*q|微信|weixin|we\s*chat|vx|钉钉|飞书|lark|记事本|计算器|终端|powershell|vscode|vs\s*code|word|excel|wps))(?:\s*(?:窗口|界面|里|里面|里头|中))?|(?i:(?:q\s*q|微信|weixin|we\s*chat|vx|钉钉|飞书|lark))[^，,。；;\n]{0,12}(?:里面|里头|里|中|窗口|界面|页面)[^。；;\n]{0,40}(?:找|查|看|搜|翻|点|发|回复|打字|输入|粘贴|发送))",
    )
}

fn ui_stop_re() -> &'static Regex {
    regex_of(
        &UI_STOP_RE,
        r"(?:点错|不是这个|不是那个|是右边那个|是左边那个|别点了|不要点了|不要点击|别点击|停一下[^，,。；;]{0,6}点)",
    )
}

/// 复合句里先启动哪个目标；否定/故障子句不参与。
fn first_launch_query(text: &str, app_names: &[String]) -> Option<String> {
    for clause in clause_split_re().split(text) {
        let clause = clause.trim();
        if clause.is_empty() || negation_re().is_match(clause) || failure_re().is_match(clause) {
            continue;
        }
        if let Some((target, _)) = extract_launch(clause, app_names) {
            return Some(target);
        }
    }
    None
}

/// 文本是否点名了本机程序目录中的应用（名单来自开始菜单/UWP 动态读取，仅作权重信号）。
fn mentions_ui_app(text: &str, app_names: &[String]) -> bool {
    let lower = text.to_lowercase();
    app_names.iter().any(|name| {
        let hint = name.trim().to_lowercase();
        hint.chars().count() >= 2 && lower.contains(&hint)
    })
}

/// 识别「操作当前界面」与「停止界面操作」。
///
/// 问句、引用不执行；否定点击按停止处理（不会去点）。返回 `None` 时
/// 继续走原有启动/委托判定。
fn parse_ui_action(text: &str, app_names: &[String]) -> Option<ActionDecision> {
    let trimmed = text.trim();
    let bare = trimmed.trim_end_matches(['。', '！', '!', ' ']);
    let starts_with_question = question_re()
        .find(trimmed)
        .is_some_and(|matched| matched.start() == 0);
    if bare.ends_with('？')
        || bare.ends_with('?')
        || bare.ends_with('吗')
        || bare.ends_with('呢')
        || starts_with_question
        || quoted_mention_re().is_match(trimmed)
    {
        return None;
    }
    let app_directive = mentions_ui_app(trimmed, app_names) && ui_task_re().is_match(trimmed);
    // 「到QQ里找一下X，不要点击别的」里的“不要点击”是约束而非停止指令：
    // 点名应用的界面任务优先于停止词。
    if !app_directive && ui_stop_re().is_match(trimmed) {
        return Some(ActionDecision::UiStop);
    }
    if ui_task_re().is_match(trimmed) {
        return Some(ActionDecision::UiTask {
            launch_query: first_launch_query(trimmed, app_names),
        });
    }
    None
}

/// 规范化叫法/目标，用于匹配个人别名与内置名称。
pub fn normalize_phrase(text: &str) -> String {
    let lower = text.trim().to_lowercase();
    let stripped = quote_chars_re().replace_all(&lower, "");
    let mut out = String::with_capacity(stripped.len());
    for ch in stripped.chars() {
        if ch.is_whitespace()
            || matches!(
                ch,
                '，' | ',' | '。' | '.' | '；' | ';' | '！' | '!' | '？' | '?'
            )
        {
            continue;
        }
        out.push(ch);
    }
    out.trim_matches(|ch: char| matches!(ch, '的' | '了' | '吧' | '呢'))
        .to_string()
}

fn is_cancel_only(clause: &str) -> bool {
    let trimmed = clause.trim_matches(|ch: char| {
        ch.is_whitespace()
            || matches!(
                ch,
                '，' | ',' | '。' | '.' | '；' | ';' | '！' | '!' | '？' | '?'
            )
    });
    cancel_re().is_match(trimmed)
        && !trimmed.contains("打开")
        && !trimmed.contains("启动")
        && !trimmed.contains("运行")
}

fn is_reference_target(target: &str) -> bool {
    matches!(
        target,
        "它" | "他"
            | "她"
            | "那个"
            | "这个"
            | "那个东西"
            | "这个东西"
            | "这里"
            | "那边"
            | "刚才那个"
            | "之前那个"
    )
}

/// 目标是否是本机程序目录里的应用（动态读取，作为权重提示而非硬编码词表）。
fn looks_like_app_target(target: &str, app_names: &[String]) -> bool {
    let lower = target.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }
    let normalized = normalize_phrase(&lower);
    app_names.iter().any(|name| {
        let hint = name.trim().to_lowercase();
        let hint_normalized = normalize_phrase(&hint);
        (hint.chars().count() >= 2 && lower.contains(&hint))
            || (!normalized.is_empty()
                && !hint_normalized.is_empty()
                && (hint_normalized.contains(&normalized) || normalized.contains(&hint_normalized)))
    })
}

fn trim_target(raw: &str) -> String {
    let mut target = raw.trim().to_string();
    let prefixes = [
        "请",
        "麻烦",
        "帮我",
        "给我",
        "替我",
        "帮忙",
        "把",
        "将",
        "我的",
        "我们的",
        "咱的",
    ];
    loop {
        let before = target.clone();
        for prefix in prefixes {
            if let Some(rest) = target.strip_prefix(prefix) {
                target = rest.trim().to_string();
            }
        }
        if target == before {
            break;
        }
    }
    let suffixes = [
        "一下", "一次", "下", "吧", "呗", "啊", "呀", "嘛", "呢", "了", "哦",
    ];
    loop {
        let before = target.clone();
        for suffix in suffixes {
            if let Some(rest) = target.strip_suffix(suffix) {
                target = rest.trim().to_string();
            }
        }
        if target == before {
            break;
        }
    }
    for suffix in ["应用程序", "程序", "软件", "应用"] {
        if let Some(rest) = target.strip_suffix(suffix) {
            if !rest.trim().is_empty() {
                target = rest.trim().to_string();
            }
        }
    }
    target
        .trim_matches(|ch: char| {
            ch.is_whitespace()
                || matches!(
                    ch,
                    '，' | ','
                        | '。'
                        | '.'
                        | '；'
                        | ';'
                        | '！'
                        | '!'
                        | '？'
                        | '?'
                        | '"'
                        | '“'
                        | '”'
                        | '\''
                )
        })
        .to_string()
}

fn strip_launch_verb(text: &str) -> String {
    let trimmed = text.trim();
    for verb in ["打开", "启动", "运行", "开启", "开一下", "开下"] {
        if let Some(rest) = trimmed.strip_prefix(verb) {
            return rest.trim().to_string();
        }
    }
    trimmed.to_string()
}

fn extract_launch(clause: &str, app_names: &[String]) -> Option<(String, String)> {
    if let Some(captures) = open_before_re().captures(clause) {
        let target = trim_target(captures.name("target")?.as_str());
        let verb = captures.name("verb")?.as_str().to_string();
        if !target.is_empty() {
            return Some((target, verb));
        }
    }
    if let Some(captures) = verb_first_re().captures(clause) {
        let verb = captures.name("verb")?.as_str().to_string();
        let target = trim_target(captures.name("target")?.as_str());
        if target.is_empty() {
            return None;
        }
        if verb == "开" && !looks_like_app_target(&target, app_names) {
            return None;
        }
        return Some((target, verb));
    }
    None
}

fn parse_alias(text: &str) -> Option<ActionDecision> {
    let captures = alias_statement_re()
        .captures(text)
        .or_else(|| alias_remember_re().captures(text))?;
    let phrase = strip_launch_verb(captures.name("phrase")?.as_str().trim());
    let target_query = strip_launch_verb(captures.name("target")?.as_str().trim());
    let phrase = normalize_phrase(&phrase);
    if phrase.is_empty() || target_query.is_empty() {
        return None;
    }
    Some(ActionDecision::Alias {
        phrase,
        target_query,
    })
}

fn contains_launch_verb(text: &str) -> bool {
    text.contains("打开") || text.contains("启动") || text.contains("运行") || text.contains("开启")
}

/// 判断整句是否以「启动」语义开头；用于避免把「帮我调研怎么打开浏览器」
/// 这类委托误当成本地启动。
fn starts_as_launch(text: &str) -> bool {
    let mut first_meaningful = true;
    for clause in clause_split_re().split(text) {
        let clause = clause.trim();
        if clause.is_empty() || is_cancel_only(clause) {
            continue;
        }
        if first_meaningful && task_leading_re().is_match(clause) {
            return false;
        }
        first_meaningful = false;
        // 委托语义只允许出现在「开头就是要启动」之后，例如「打开浏览器帮我查天气」。
        if launch_leading_re().is_match(clause)
            || negation_re().is_match(clause)
            || failure_re().is_match(clause)
            || (question_re().is_match(clause) && contains_launch_verb(clause))
        {
            return true;
        }
    }
    false
}

fn clause_decision(clause: &str, app_names: &[String]) -> ActionDecision {
    let clause = clause.trim();
    if clause.is_empty() {
        return ActionDecision::None;
    }
    if quoted_mention_re().is_match(clause) {
        return ActionDecision::NoLaunch {
            reason: NoLaunchReason::Quoted,
        };
    }
    let unquoted = quote_pair_re().replace_all(clause, " ");
    let had_quotes = unquoted != clause;
    let effective = unquoted.trim();
    if had_quotes {
        let launch_inside_quote =
            clause.contains("打开") || clause.contains("启动") || clause.contains("运行");
        let launch_outside_quote =
            effective.contains("打开") || effective.contains("启动") || effective.contains("运行");
        if launch_inside_quote && !launch_outside_quote {
            return ActionDecision::NoLaunch {
                reason: NoLaunchReason::Quoted,
            };
        }
    }
    if effective.is_empty() {
        return ActionDecision::None;
    }
    if status_re().is_match(effective) {
        return ActionDecision::NoLaunch {
            reason: NoLaunchReason::Status,
        };
    }
    let bare = effective.trim_end_matches(['。', '！', '!', ' ']);
    if bare.ends_with('吗') || bare.ends_with('呢') {
        let launch_word =
            effective.contains("打开") || effective.contains("启动") || effective.contains("运行");
        return ActionDecision::NoLaunch {
            reason: if launch_word {
                NoLaunchReason::Status
            } else {
                NoLaunchReason::Question
            },
        };
    }
    if bare.ends_with('？') || bare.ends_with('?') {
        return ActionDecision::NoLaunch {
            reason: NoLaunchReason::Question,
        };
    }
    if question_re().is_match(effective) {
        return ActionDecision::NoLaunch {
            reason: NoLaunchReason::Question,
        };
    }
    if failure_re().is_match(effective) {
        return ActionDecision::NoLaunch {
            reason: NoLaunchReason::Failure,
        };
    }
    if negation_re().is_match(effective) {
        return ActionDecision::NoLaunch {
            reason: NoLaunchReason::Negation,
        };
    }
    if cancel_re().is_match(effective) && extract_launch(effective, app_names).is_none() {
        return ActionDecision::NoLaunch {
            reason: NoLaunchReason::Cancelled,
        };
    }
    let Some((target, verb)) = extract_launch(effective, app_names) else {
        return ActionDecision::None;
    };
    if is_reference_target(&target) {
        return ActionDecision::NoLaunch {
            reason: NoLaunchReason::Reference,
        };
    }
    if target.is_empty() {
        return ActionDecision::NoLaunch {
            reason: NoLaunchReason::MissingTarget,
        };
    }
    ActionDecision::Launch {
        query: target,
        verb,
        confidence: 0.96,
    }
}

/// 对完整转写做动作判定。
///
/// `jev_label` 只作为辅助：本地守卫永远优先，避免「怎么打开浏览器」因为
/// JEV 判成桌面操作而误启动。`app_names` 是调用方从本机程序目录读取的
/// 应用名列表（仅作为权重/提示，不在规则里维护预设名单）。
pub fn classify_action_with_apps(
    text: &str,
    jev_label: Option<&str>,
    app_names: &[String],
) -> ActionDecision {
    let text = text.trim();
    if text.is_empty() {
        return ActionDecision::None;
    }
    if let Some(alias) = parse_alias(text) {
        return alias;
    }
    if let Some(ui) = parse_ui_action(text, app_names) {
        return ui;
    }
    if !starts_as_launch(text) {
        // 无启动语义，或明确是委托/问答；JEV 只能帮助「只说了应用名」的短句，
        // 不能越过本地守卫。
        if jev_label == Some("桌面操作") {
            let cleaned = trim_target(text);
            if !cleaned.is_empty()
                && looks_like_app_target(&cleaned, app_names)
                && text.chars().count() <= 12
            {
                return ActionDecision::Launch {
                    query: cleaned,
                    verb: "打开".to_string(),
                    confidence: 0.62,
                };
            }
        }
        return ActionDecision::None;
    }
    let mut latest: Option<ActionDecision> = None;
    let mut cancelled = false;
    for clause in clause_split_re().split(text) {
        let clause = clause.trim();
        if clause.is_empty() {
            continue;
        }
        if is_cancel_only(clause) {
            if latest.is_some() {
                cancelled = true;
            }
            continue;
        }
        match clause_decision(clause, app_names) {
            ActionDecision::Launch { .. } => {
                latest = Some(clause_decision(clause, app_names));
                cancelled = false;
            }
            decision @ ActionDecision::NoLaunch { .. } => {
                if latest.is_none() {
                    latest = Some(decision);
                }
            }
            ActionDecision::Alias { .. } => return clause_decision(clause, app_names),
            // 界面操作在整句层识别（parse_ui_action），子句层不会产出。
            ActionDecision::UiTask { .. } | ActionDecision::UiStop | ActionDecision::None => {}
        }
    }
    if cancelled {
        if let Some(ActionDecision::Launch { .. }) = latest {
            return ActionDecision::NoLaunch {
                reason: NoLaunchReason::Cancelled,
            };
        }
    }
    match latest {
        Some(decision) => decision,
        None => {
            // 短句只说了应用名，JEV 判为桌面操作时可作为启动候选。
            if jev_label == Some("桌面操作") {
                let cleaned = trim_target(text);
                if !cleaned.is_empty()
                    && looks_like_app_target(&cleaned, app_names)
                    && text.chars().count() <= 12
                {
                    return ActionDecision::Launch {
                        query: cleaned,
                        verb: "打开".to_string(),
                        confidence: 0.62,
                    };
                }
            }
            ActionDecision::None
        }
    }
}

/// 给 UI / 报告用的中文解释。
pub fn decision_label(decision: &ActionDecision) -> String {
    match decision {
        ActionDecision::Launch { query, .. } => format!("启动 {}", query),
        ActionDecision::Alias {
            phrase,
            target_query,
        } => format!("记住 {} = {}", phrase, target_query),
        ActionDecision::NoLaunch { reason } => format!("不启动（{}）", reason.as_str()),
        ActionDecision::UiTask { .. } => "界面操作（交工作台）".to_string(),
        ActionDecision::UiStop => "停止界面操作".to_string(),
        ActionDecision::None => "非启动".to_string(),
    }
}

/// 判断文本是否包含委托/问答语义（离线回放统计用）。
pub fn has_task_signal(text: &str) -> bool {
    task_signal_re().is_match(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 单测夹具：模拟本机程序目录返回的应用名（生产由 catalog 动态读取，不在规则里预设）。
    fn test_app_names() -> Vec<String> {
        [
            "qq",
            "微信",
            "浏览器",
            "火狐",
            "chrome",
            "工作台",
            "记事本",
            "计算器",
        ]
        .iter()
        .map(|name| name.to_string())
        .collect()
    }

    fn classify(text: &str, jev_label: Option<&str>) -> ActionDecision {
        classify_action_with_apps(text, jev_label, &test_app_names())
    }

    fn launch(text: &str) -> Option<String> {
        match classify(text, None) {
            ActionDecision::Launch { query, .. } => Some(query),
            _ => None,
        }
    }

    fn reason(text: &str) -> Option<NoLaunchReason> {
        match classify(text, None) {
            ActionDecision::NoLaunch { reason } => Some(reason),
            _ => None,
        }
    }

    #[test]
    fn opens_browser_variants() {
        assert_eq!(launch("打开浏览器").as_deref(), Some("浏览器"));
        assert_eq!(launch("把浏览器打开").as_deref(), Some("浏览器"));
        assert_eq!(launch("帮我打开浏览器").as_deref(), Some("浏览器"));
        assert_eq!(launch("开一下火狐").as_deref(), Some("火狐"));
        assert_eq!(launch("启动 Chrome").as_deref(), Some("Chrome"));
        assert_eq!(launch("打开工作台").as_deref(), Some("工作台"));
    }

    #[test]
    fn blocks_questions() {
        assert_eq!(reason("怎么打开浏览器？"), Some(NoLaunchReason::Question));
        assert_eq!(reason("浏览器怎么打开"), Some(NoLaunchReason::Question));
        assert_eq!(
            reason("为什么打开不了浏览器"),
            Some(NoLaunchReason::Question)
        );
        assert_eq!(reason("能不能打开浏览器"), Some(NoLaunchReason::Question));
    }

    #[test]
    fn blocks_negation_and_failure() {
        assert_eq!(reason("别打开浏览器"), Some(NoLaunchReason::Negation));
        assert_eq!(reason("先别启动火狐"), Some(NoLaunchReason::Negation));
        assert_eq!(reason("浏览器打不开"), Some(NoLaunchReason::Failure));
        assert_eq!(reason("打开浏览器了吗"), Some(NoLaunchReason::Status));
    }

    #[test]
    fn compound_negation_keeps_positive_clause() {
        assert_eq!(
            launch("不是让你打开浏览器，是打开记事本").as_deref(),
            Some("记事本")
        );
        assert_eq!(
            launch("别打开浏览器，打开工作台").as_deref(),
            Some("工作台")
        );
    }

    #[test]
    fn handles_change_of_mind() {
        assert_eq!(reason("打开浏览器，算了"), Some(NoLaunchReason::Cancelled));
        assert_eq!(launch("算了，打开浏览器").as_deref(), Some("浏览器"));
        assert_eq!(
            launch("打开浏览器，算了，还是打开记事本").as_deref(),
            Some("记事本")
        );
    }

    #[test]
    fn accepts_stacked_polite_prefixes() {
        assert_eq!(launch("请帮我打开计算器。").as_deref(), Some("计算器"));
        assert_eq!(launch("麻烦你帮我启动记事本").as_deref(), Some("记事本"));
        assert_eq!(launch("请您把浏览器打开").as_deref(), Some("浏览器"));
    }

    #[test]
    fn quoted_mentions_do_not_launch() {
        assert_eq!(
            reason("说“打开浏览器”是什么意思"),
            Some(NoLaunchReason::Quoted)
        );
        assert_eq!(
            classify("帮我调研“打开浏览器”为什么慢", None),
            ActionDecision::None
        );
    }

    #[test]
    fn task_requests_are_not_launches() {
        assert_eq!(classify("帮我调研浏览器", None), ActionDecision::None);
        assert_eq!(
            classify("帮我写一份浏览器对比报告", None),
            ActionDecision::None
        );
        assert_eq!(
            classify("怎么把这段代码改成异步", None),
            ActionDecision::None
        );
    }

    #[test]
    fn reference_without_target_is_rejected() {
        assert_eq!(reason("打开那个"), Some(NoLaunchReason::Reference));
    }

    #[test]
    fn parses_personal_alias_statements() {
        match classify("以后我说工作浏览器就是 Edge", None) {
            ActionDecision::Alias {
                phrase,
                target_query,
            } => {
                assert_eq!(phrase, "工作浏览器");
                assert_eq!(target_query, "Edge");
            }
            other => panic!("expected alias, got {other:?}"),
        }
        match classify("记住，工作浏览器就是 Edge", None) {
            ActionDecision::Alias { phrase, .. } => assert_eq!(phrase, "工作浏览器"),
            other => panic!("expected alias, got {other:?}"),
        }
    }

    #[test]
    fn routes_screen_operations_to_ui_task() {
        match classify("打开浏览器，点当前页第二篇文章", None) {
            ActionDecision::UiTask { launch_query } => {
                assert_eq!(launch_query.as_deref(), Some("浏览器"))
            }
            other => panic!("expected ui task, got {other:?}"),
        }
        assert_eq!(
            classify("把这个窗口里的字号调大一档", None),
            ActionDecision::UiTask { launch_query: None }
        );
        assert_eq!(
            classify("打开当前页面的第二篇文章", None),
            ActionDecision::UiTask {
                launch_query: Some("当前页面的第二篇文章".to_string())
            }
        );
        assert_eq!(
            classify("把这页表格整理成报告，放到当前项目", None),
            ActionDecision::UiTask { launch_query: None }
        );
        // 窗口内查找会话并发送/回复消息：属于界面操作，不能落入工作台委托。
        match classify(
            "呃，在这个窗口找一下软酷RWKV应用测试群，发送一句“hello”。",
            None,
        ) {
            ActionDecision::UiTask { launch_query } => assert!(launch_query.is_none()),
            other => panic!("expected ui task, got {other:?}"),
        }
        assert_eq!(
            classify("在这个窗口里回复他一下", None),
            ActionDecision::UiTask { launch_query: None }
        );
        // 未附窗口时在指令里点名应用/窗口：也应交给 CUA 自动找窗口。
        assert_eq!(
            classify("到QQ里面找一下", None),
            ActionDecision::UiTask { launch_query: None }
        );
        assert_eq!(
            classify("找下微信", None),
            ActionDecision::UiTask { launch_query: None }
        );
        match classify(
            "那个你找一下R W K V，Q Q里面的R W K V技术研发群发一个。哎呀天冷了！",
            None,
        ) {
            ActionDecision::UiTask { .. } => {}
            other => panic!("expected ui task, got {other:?}"),
        }
        // 命令句里的从句疑问词/「不要点击」约束不能把界面任务当成提问或停止。
        assert_eq!(
            classify(
                "到QQ里面找一下RWKV应用内测群，只告诉我能否看到它，不要点击、不要输入、不要发送任何消息。",
                None
            ),
            ActionDecision::UiTask { launch_query: None }
        );
        // 以疑问词开头仍是提问，不执行。
        assert_eq!(classify("怎么在QQ里面找一下群", None), ActionDecision::None);
        // 非应用场景的「找一下」仍不是界面操作。
        assert_eq!(classify("在家里找一下钥匙", None), ActionDecision::None);
        assert_eq!(classify("找一下我的文件", None), ActionDecision::None);
    }

    #[test]
    fn screen_stop_is_not_a_task_stop() {
        assert_eq!(
            classify("停一下，点错了，是右边那个", None),
            ActionDecision::UiStop
        );
        assert_eq!(classify("别点了", None), ActionDecision::UiStop);
    }

    #[test]
    fn ui_words_without_screen_context_stay_non_ui() {
        assert_eq!(classify("这个按钮是干什么的？", None), ActionDecision::None);
        assert_eq!(classify("帮我点一份外卖", None), ActionDecision::None);
        assert_eq!(launch("打开浏览器").as_deref(), Some("浏览器"));
    }

    #[test]
    fn jev_desktop_label_only_helps_bare_app_names() {
        assert!(matches!(
            classify("浏览器", Some("桌面操作")),
            ActionDecision::Launch { .. }
        ));
        assert_eq!(classify("浏览器", Some("直接问答")), ActionDecision::None);
        assert_eq!(
            classify("怎么打开浏览器", Some("桌面操作")),
            ActionDecision::NoLaunch {
                reason: NoLaunchReason::Question
            }
        );
    }
}
