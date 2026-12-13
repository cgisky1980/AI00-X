"""Chinese training scenarios. Other locales are reserved for separate runs.

Each family has three training patterns and one calibration-only pattern per
locale. Different subjects, wording and scenario IDs are used for calibration.
These generated examples are training material, never independent test data.
"""
from __future__ import annotations

import random
import re
import unicodedata

# Seven focus objects x twenty settings. Reserve the last six settings for calibration.
DOMAINS = {
    "zh": ("社区书屋 舞蹈节 公益直播 零售门店 花卉园 乡村诊所 露营基地 机场接驳 新能源展 养老院 科学讲座 夜市摊位 古镇民宿 书画义卖 体育营地 非遗工坊 音乐教室 电影院 托育站 集市".split(),
           "开业 宣传 运营 招募 培训 采购 筹款 选址 招商 扩建 维护".split()),
    "en": ("library|dance festival|charity stream|local shop|flower show|village clinic|campground|airport shuttle|energy expo|care home|science fair|night market|guesthouse|art auction|sports camp|craft workshop|music school|cinema|daycare centre|food fair".split("|"),
           "launch promotion operations recruitment training procurement fundraising".split()),
    "ja": ("地域図書室 ダンス大会 慈善配信 小売店 花の展示会 村の診療所 キャンプ場 空港送迎 エネルギー展 介護施設 科学講座 夜店 旅館 絵画即売会 スポーツ教室 工芸体験会 音楽教室 映画館 保育所 物産展".split(),
           "開設 広報 運営 募集 研修 調達 寄付".split()),
}

# Training quota, label and templates, with @ denoting a localized subject.
FAMILIES = {
    "continuation": {
        "explicit": (250, "followup",
            "接着写刚才的@计划|继续上回的@文档，把结论也补上|请在已有的@方案上再完善细节|恢复上周暂停的@工作，往下做",
            "Continue the @ draft we started|Resume our previous @ task|Keep working on the existing @ proposal|Pick up the @ work where we left off",
            "先ほどの@案の続きを書いて|前回の@作業を再開して|既存の@資料に続きを追加して|中断した@の件を進めてほしい"),
        "implicit": (250, "followup",
            "@那篇，开场太长了，压一压|原稿里@这段换个说法吧|嗯，给你写的@文档再加一张表|@那一页漏了负责人，填上吧",
            "The @ draft needs a shorter ending|Replace the timeline in your @ plan|Add a table to that @ outline|The last @ slide is missing a date, put it in",
            "@案の冒頭をもう少し短くして|例の@資料の図を差し替えて|さっき作った@原稿に表も入れて|@の最終ページに担当者を書き足して"),
        "new": (250, "new",
            "给@做一份独立的成本分析|新起草一份@手册|从头规划@的执行步骤|帮我编一套全新的@材料",
            "Start a fresh plan for @|Draft a new @ handbook|Build a separate @ presentation|Make an original @ checklist from scratch",
            "@の費用を新規に試算して|新しく@の手引きを作って|別件で@の企画を起こして|ゼロから@の資料を用意して"),
        "history": (150, "new",
            "参考上次的格式，另做一本@手册|之前那版保留，单独新建@日程|别动现有文件，重新起个@方案|沿袭去年的风格，另写一份@提纲",
            "Leave the old draft alone and start a separate @ brief|Use last year's style in a brand new @ guide|Inspired by the previous one, create another @ plan|Keep the original intact and draft an independent @ budget",
            "前回の書式で別の@資料を作って|以前の版は残して新しい@案を出して|元の資料を変えずに別件の@企画を立てて|去年を参考に独立した@手引きを書いて"),
        "negative": (300, "new",
            "上次那个@任务现在到哪了？|@这类工作通常要经历哪些阶段？|继续做@有什么好处？先说说看法|我只是想知道@那件事是否完成了",
            "Is the @ task finished yet?|What does @ usually involve?|What are the benefits of continuing @?|Just tell me the status of our earlier @ job",
            "前回の@の進捗はどう？|@の意味を説明して|@を続けるメリットは何ですか|以前の@の件が完了したかだけ教えて"),
    },
    "completeness": {
        "reference": (200, "missing",
            "把@的那一项调一下|@的资料照他说的弄|呃，@里刚才提的那个改掉|@的处理办法换成他们说的那个",
            "Change that one in the @ file|For @ do what she suggested|Remove the part we talked about in @|Use their version for @ instead",
            "@のあの箇所を直して|@は彼の言うとおりにして|@の例の部分を消して|@は向こうの案に差し替えて"),
        "absent": (200, "missing",
            "把@方案发出去|把@排期挪到另一天|@宣传稿翻译成别的语言|将@文件移到另外一个目录",
            "Send the @ plan out|Reschedule @ to another date|Translate the @ brief into another language|Move the @ file to a different folder",
            "@の計画を送信して|@の日程を別の日に変えて|@の原稿を別の言語に訳して|@の資料を別のフォルダに移して"),
        "ambiguous": (150, "missing",
            "两个同名的@文件，修改其中那份|@有三个版本，提交我要的版本|那几张@表格里帮我打印一张|@两份草稿里把其中一份删了",
            "Of the two @ files edit the one I mean|Publish my preferred @ version out of the three|Print one of those @ sheets|Delete one of the two @ drafts",
            "同名の@資料二つのうち例の方を編集して|三つの@案から気に入ったものを提出して|複数の@一覧から一つを印刷して|二つの@草案から片方を削除して"),
        "full": (300, "complete",
            "列出@需要的三项准备工作|为@制作一个为期三天的日程|帮我算算@预算三万还差五千一共是多少|给@写一段八十字介绍",
            "List three priorities for @|Design a three-day @ schedule|Draft a one-page @ brief|Write a short introduction to @",
            "@の準備を三つ挙げて|@の三日間の日程を作成して|@の案内を一枚にまとめて|@を八十字で紹介して"),
        "contextual": (200, "missing",
            "把刚才那份@文案译成法语|给当前那张@表增加合计行|重写我刚贴的@文章|提炼这份@附件的要点",
            "Translate the earlier @ note into French|Add totals to the current @ sheet|Rewrite the @ article I just pasted|Summarize this @ attachment",
            "直前の@原稿を仏訳して|今の@表に合計欄を増やして|貼り付けた@の記事を書き直して|添付の@資料を要約して"),
        "hard_negative": (150, "complete",
            "聊聊@，随便谈点经验|@哪里容易出错？|给我一个@的简单例子就好|为什么很多人会忽视@？",
            "Tell me something about @|What tends to go wrong in @?|Give me an example of @|Why do people often overlook @?",
            "@について雑談しよう|@でよくある失敗は何？|@の例を一つ挙げて|どうして@は見落とされやすいの？"),
    },
}


def normalized(text):
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", text).casefold())


def dataset(kind, seed):
    rng = random.Random(seed)
    result = []
    for split in ("train", "calibration"):
        train = split == "train"
        bucket = []
        for family, (quota, label, *patterns) in FAMILIES[kind].items():
            count = quota if train else quota // 5
            for locale, templates, take in [("zh", patterns[0], count)]:
                domains, subjects = DOMAINS[locale]
                choices = []
                for t, pattern in enumerate(templates.split("|")):
                    if (t < 3) != train:
                        continue
                    for domain in (domains[:14] if train else domains[14:]):
                        for subject in subjects:
                            theme = domain + {"zh": "", "en": " ", "ja": "の"}[locale] + subject
                            text = pattern.replace("@", theme)
                            group = f"{kind}-{family}-{t}"
                            choices.append(dict(text=text, label=label, locale=locale, group=group,
                                                rationale=family, context={"requires_resolution": family == "contextual"}))
                bucket.extend(rng.sample(choices, take))
        rng.shuffle(bucket)
        result.extend(dict(id=f"{kind}-{split}-{i:04d}", split=split, **r) for i, r in enumerate(bucket))
    return result
