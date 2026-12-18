//! 叫法/目标的最小文本规范化（不使用正则，跨语言只做通用标点/空白清理）。

/// 规范化叫法/目标：小写、去空白与常见中英文标点/引号，并去掉句尾语气词。
pub fn normalize_phrase(text: &str) -> String {
    let lower = text.trim().to_lowercase();
    let mut out = String::with_capacity(lower.len());
    for ch in lower.chars() {
        if ch.is_whitespace()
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
                    | '：'
                    | ':'
                    | '"'
                    | '\''
                    | '“'
                    | '”'
                    | '‘'
                    | '’'
                    | '「'
                    | '」'
                    | '『'
                    | '』'
                    | '`'
            )
        {
            continue;
        }
        out.push(ch);
    }
    out.trim_matches(|ch: char| matches!(ch, '的' | '了' | '吧' | '呢'))
        .to_string()
}
