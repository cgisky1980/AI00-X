"""手动标注的多语言情绪样本（中文/英文/日文，8 类，一个头不分语言）。

与合成集、真实回放集一起用于训练；评测按语言分别报告，用于检查跨语言泛化。

用法：
  uv run --no-project python client/scripts/jev/build_island_emotion_manual.py
"""

import json
from pathlib import Path

LABELS = ("neutral", "happy", "excited", "curious", "thinking", "concerned", "sad", "surprised")
LANGS = ("zh", "en", "ja")

TRAIN = {
    "neutral": {
        "zh": ["文件已经保存好了。", "当前连接的是本地服务。", "页面已经打开。", "今天没有新的提醒。",
               "项目按名称排序。", "当前的版本是 1.4.2。", "目录里只有一个文件。", "任务已经归档。"],
        "en": ["The file is saved.", "The page is open.", "No new notifications today.", "You are connected to the local server.",
               "The tasks are sorted by name.", "The current version is 1.4.2.", "There is one file in the folder.", "The task has been archived."],
        "ja": ["ファイルを保存しました。", "ページを開きました。", "今日は新しい通知はありません。", "ローカルサーバーに接続しています。",
               "タスクは名前順です。", "現在のバージョンは 1.4.2 です。", "フォルダにはファイルが一つだけです。", "タスクはアーカイブ済みです。"],
    },
    "happy": {
        "zh": ["都弄好了，放心吧。", "已经按你的要求改好了。", "搜索到了，正是你要的。", "任务完成，辛苦了。",
               "文件找到了，开心。", "一切正常，可以继续。", "已经准备好，随时能用。", "这版效果不错。"],
        "en": ["All done — you're good to go.", "I've made the change you asked for.", "Found exactly what you needed.", "Task complete, nice work.",
               "The file is back, happy ending.", "Everything looks good, carry on.", "It's ready whenever you are.", "This version looks good."],
        "ja": ["全部できました、安心してください。", "ご要望どおりに直しました。", "探していたものが見つかりました。", "タスク完了、お疲れさまでした。",
               "ファイルが戻ってきました。", "問題ありません、続けて大丈夫です。", "いつでも使える状態です。", "この版はいい感じです。"],
    },
    "excited": {
        "zh": ["太棒了，一次就通过！", "哇，速度直接翻倍！", "终于搞定了，值得庆祝！", "绝了，这个结果太惊喜！",
               "成了，而且提前完成！", "厉害，所有检查全绿！", "太爽了，卡住的问题通了！", "漂亮，这版可以直接发！"],
        "en": ["Yes! Passed on the first try!", "Wow, the speed doubled!", "Finally done — worth celebrating!", "This result is amazing!",
               "Done, and ahead of schedule!", "All checks are green!", "The blocker is gone!", "This build is ready to ship!"],
        "ja": ["やった、一発で通りました！", "すごい、速度が倍になりました！", "ついに完了、祝杯ものですね！", "この結果は最高です！",
               "完了、しかも前倒しです！", "全チェックがグリーンです！", "詰まっていた問題が解けました！", "この版は出せます！"],
    },
    "curious": {
        "zh": ["你指的是哪个文件？", "要现在执行还是先看看？", "需要中文还是英文？", "你说的“那个”是指哪项？",
               "想按什么顺序排列？", "这个链接是从哪来的？", "要我继续还是先停？", "你希望多久提醒一次？"],
        "en": ["Which file do you mean?", "Run it now or preview first?", "Chinese or English version?", "Which task is \"that one\"?",
               "How would you like it sorted?", "Where did this link come from?", "Continue or pause here?", "How often should I remind you?"],
        "ja": ["どのファイルのことですか？", "今実行しますか、それとも確認しますか？", "中国語版と英語版、どちらにしますか？", "「あれ」はどのタスクですか？",
               "どの順番で並べますか？", "このリンクはどこから来ましたか？", "続けますか、それとも止めますか？", "どのくらいの頻度で通知しますか？"],
    },
    "thinking": {
        "zh": ["我先看一下日志，稍等。", "让我理一下步骤。", "正在核对数据，马上有结果。", "需要先确认一下上下文。",
               "我在对比两个方案。", "正在读取项目结构。", "先做个小验证再铺开。", "我在整理候选方案。"],
        "en": ["Let me check the logs first.", "Give me a moment to plan the steps.", "Verifying the data now.", "I need to confirm the context first.",
               "Comparing two approaches.", "Reading the project structure.", "Running a small test before scaling.", "Collecting candidate solutions."],
        "ja": ["まずログを確認します、少々お待ちください。", "手順を整理します。", "データを照合しています。", "まず文脈を確認する必要があります。",
               "二つの案を比較しています。", "プロジェクト構成を読んでいます。", "小さく検証してから広げます。", "候補をまとめています。"],
    },
    "concerned": {
        "zh": ["这个操作有风险，先备份。", "网络不太稳定，结果可能延迟。", "磁盘空间快满了。", "版本不一致，可能会出错。",
               "这份数据缺了关键字段。", "截止时间快到了，记得提交。", "这个改动会影响其他模块。", "搜索结果来源不明，慎用。"],
        "en": ["This is risky — back it up first.", "The network is unstable; results may lag.", "Disk space is almost full.", "Version mismatch may cause errors.",
               "The data is missing a key field.", "The deadline is close — submit soon.", "This change affects other modules.", "Search sources look unreliable."],
        "ja": ["この操作は危険です、先にバックアップを。", "ネットワークが不安定で、結果が遅れるかもしれません。", "ディスク容量がほぼ一杯です。", "バージョンが違うと問題が出るかもしれません。",
               "データに重要な項目が欠けています。", "締め切りが近いです、提出を忘れずに。", "この変更は他のモジュールに影響します。", "検索元が不明なので慎重に。"],
    },
    "sad": {
        "zh": ["抱歉，这次没成功。", "我没能找回那份文件。", "对不起，任务没有完成。", "很遗憾，方案没有通过。",
               "我没找到相关内容。", "抱歉，链接已经失效。", "数据恢复失败了。", "这次没能达到你的预期。"],
        "en": ["Sorry, it didn't work this time.", "I couldn't recover that file.", "Unfortunately, the task wasn't completed.", "The proposal was rejected.",
               "I couldn't find anything relevant.", "Sorry, the link is dead.", "Data recovery failed.", "I couldn't meet your expectations this time."],
        "ja": ["すみません、今回はうまくいきませんでした。", "あのファイルを取り戻せませんでした。", "申し訳ありません、タスクは未完了です。", "残念ながら、案は通りませんでした。",
               "関連する内容が見つかりませんでした。", "すみません、リンクが切れています。", "データ復旧に失敗しました。", "今回は期待に応えられませんでした。"],
    },
    "surprised": {
        "zh": ["咦，这里怎么多了一个选项？", "居然和文档写的不一样。", "没想到一次就命中了。", "奇怪，配置自己变了。",
               "原来入口藏在这里。", "这个数值突然跳了一下。", "居然没有报错。", "有点意外，结果反过来了。"],
        "en": ["Huh, there's an extra option here.", "It doesn't match the docs at all.", "It hit on the first try — unexpected.", "Odd, the config changed by itself.",
               "So the entry was hidden here.", "The number jumped suddenly.", "It didn't throw an error at all.", "Surprisingly, the result is reversed."],
        "ja": ["え、ここに選択肢が増えています。", "ドキュメントと全然違いますね。", "一発で当たるとは思いませんでした。", "おかしい、設定が勝手に変わっています。",
               "入口はここに隠れていたんですね。", "数値が急に跳ねました。", "エラーが出なかったのが意外です。", "意外と結果が逆になっています。"],
    },
}

EVAL = {
    "neutral": {
        "zh": ["设置已经打开了。", "现在用的是本地模型。", "任务列表是空的。", "文件路径没有变化。"],
        "en": ["The settings page is open.", "The local model is in use.", "The task list is empty.", "The file path hasn't changed."],
        "ja": ["設定ページを開きました。", "ローカルモデルを使っています。", "タスク一覧は空です。", "ファイルパスは変わっていません。"],
    },
    "happy": {
        "zh": ["已经安排好了，放心吧。", "完成，效果不错。", "找到了，正是这个。", "一切就绪，可以开始了。"],
        "en": ["All set — no worries.", "Done, and it looks good.", "Found it — this is the one.", "Everything's ready, let's start."],
        "ja": ["準備できました、安心してください。", "完了しました、いい感じです。", "見つかりました、これです。", "全部そろいました、始めましょう。"],
    },
    "excited": {
        "zh": ["太厉害了，一次全过！", "哇，这也太快了！", "成了，提前完成！", "绝了，效果炸裂！"],
        "en": ["Amazing — all passed at once!", "Wow, that was fast!", "Done, and early!", "Absolutely nailed it!"],
        "ja": ["すごい、全部一発で通りました！", "わあ、速すぎます！", "完了、しかも早い！", "完璧です、最高！"],
    },
    "curious": {
        "zh": ["你说的是哪一个？", "要按哪种方式处理？", "需要现在开始吗？", "要保留原件吗？"],
        "en": ["Which one do you mean?", "How should I process it?", "Should I start now?", "Keep the original file?"],
        "ja": ["どれのことですか？", "どう処理しますか？", "今始めますか？", "元のファイルは残しますか？"],
    },
    "thinking": {
        "zh": ["我先查一下记录。", "正在整理思路，稍等。", "需要先确认一下前提。", "我在对比版本差异。"],
        "en": ["Let me check the records first.", "Organizing my thoughts, one moment.", "I need to confirm the premise.", "Comparing version differences."],
        "ja": ["まず記録を確認します。", "考えを整理します、少々お待ちを。", "前提を確認する必要があります。", "バージョン差を比べています。"],
    },
    "concerned": {
        "zh": ["这里可能有风险，先备份。", "网络不太稳，可能会超时。", "空间不够了，建议清理。", "截止时间快到了。"],
        "en": ["There may be risk here — back up first.", "The network is shaky; it may time out.", "Space is low — consider cleaning up.", "The deadline is approaching."],
        "ja": ["ここは危険かもしれません、先にバックアップを。", "ネットワークが不安定でタイムアウトするかも。", "容量が足りません、整理をおすすめします。", "締め切りが近づいています。"],
    },
    "sad": {
        "zh": ["抱歉，这次没能成功。", "我没找到那份文件。", "对不起，任务失败了。", "很遗憾，链接失效了。"],
        "en": ["Sorry, it didn't succeed this time.", "I couldn't find that file.", "Sorry, the task failed.", "Unfortunately, the link expired."],
        "ja": ["すみません、今回は成功しませんでした。", "あのファイルが見つかりませんでした。", "申し訳ありません、タスクは失敗しました。", "残念ながら、リンクが切れました。"],
    },
    "surprised": {
        "zh": ["咦，怎么多了一条记录？", "居然和预期相反。", "没想到这么快就完成了。", "奇怪，配置自己变了。"],
        "en": ["Huh, there's an extra record now.", "It's the opposite of what I expected.", "Didn't expect it to finish this fast.", "Odd, the config changed itself."],
        "ja": ["え、記録が一つ増えています。", "予想と逆でした。", "こんなに早く終わるとは思いませんでした。", "おかしい、設定が勝手に変わりました。"],
    },
}


def main() -> None:
    out = Path(__file__).resolve().parent / "data"
    out.mkdir(parents=True, exist_ok=True)
    for split, dataset in (("train", TRAIN), ("eval", EVAL)):
        rows = []
        for label in LABELS:
            for lang in LANGS:
                for index, text in enumerate(dataset[label][lang], start=1):
                    rows.append({"id": f"manual-{label}-{lang}-{index:02d}", "label": label, "text": text,
                                 "source": "manual", "lang": lang})
        path = out / f"island-emotion-manual-{split}-v1.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        per_lang = {lang: sum(1 for row in rows if row["lang"] == lang) for lang in LANGS}
        print(f"{split}: {len(rows)} rows {per_lang} -> {path}")


if __name__ == "__main__":
    main()
