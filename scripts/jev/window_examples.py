"""Computer-use window requests for the JEV semantic head.

Text-only intent labels: asking the assistant to read or operate a desktop
application window (chat messages, sender search, sending a message, reading
the current window, switching windows) is ``desktop``. How-to questions about
an app stay ``qa``; public information lookups stay ``search``; producing a
deliverable stays ``delegate``.
"""
from __future__ import annotations

CHATS = ("RWKV技术研发群 项目讨论群 家庭群 同学群 产品体验群 客服工作群", "设计评审群 客户沟通群 行政通知群 篮球约球群")
SENDERS = ("灭Bug 小王 李工 阿杰 陈老师 张经理", "小周 老赵 运营同学")
APPS = ("QQ 微信 钉钉 飞书 企业微信", "Telegram Slack")
ORGS = ("腾讯QQ 微信团队 钉钉官方 飞书开放平台 企业微信", "Telegram 官方博客 Slack 官网")
DOCS = ("群聊管理规范 客服回复话术 社区公约 活动通知模板", "值班交接清单 新人入群指引")


def _pairs(apps: tuple[str, ...], chats: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(app, chat) for app in apps for chat in chats]


def _family(result: list[dict], action: str, name: str, split: str, patterns: list[str], rows: list[tuple[str, ...]]):
    for index, pattern in enumerate(patterns):
        group = f"window-zh-{name}-{split}-{index}"
        for row in rows:
            values = dict(zip(("app", "chat", "sender"), row))
            result.append(dict(text=pattern.format(**values), locale="zh", action=action,
                               group=group, split=split))


def examples() -> list[dict]:
    result: list[dict] = []
    train_pairs = _pairs(("QQ", "微信", "钉钉", "飞书", "企业微信"), tuple(CHATS[0].split())[:3])
    cal_pairs = _pairs(("Telegram", "Slack"), tuple(CHATS[1].split())[:2])

    chat_patterns = (
        ("到{app}窗口看群聊，{chat}", "打开{app}看看{chat}最近的消息",
         "去{app}里翻一下{chat}的聊天记录", "在{app}里看看{chat}最近聊了什么",
         "帮我看下{app}的{chat}里最新几条消息", "看看{app}里{chat}今天都聊了啥",
         "到{app}窗口读一下{chat}的消息", "切到{app}，打开{chat}看看未读",
         "在{app}窗口找到{chat}，念一下最近几条", "去{app}的{chat}翻翻历史消息",
         "帮我读一下{app}里{chat}的最近消息", "{app}里的{chat}有新消息吗，去看看",
         "打开{app}看一眼{chat}里最近在聊什么", "看看{app}上{chat}的未读消息",
         "在{app}里把{chat}的历史消息翻出来看看"),
        ("打开{app}看一眼{chat}里最近在聊什么", "去{app}的{chat}翻翻历史消息",
         "帮我读一下{app}里{chat}的最近消息", "{app}里的{chat}有新消息吗，去看看"),
    )
    for split, patterns, rows in (("train", chat_patterns[0], train_pairs), ("calibration", chat_patterns[1], cal_pairs)):
        _family(result, "desktop", "chat-read", split, list(patterns), rows)

    sender_train_rows = [(a, c, s) for a, c in (("QQ", "RWKV技术研发群"), ("微信", "项目讨论群"),
                                                ("钉钉", "客服工作群"), ("飞书", "产品体验群"))
                         for s in tuple(SENDERS[0].split())[:2]]
    sender_cal_rows = [(a, c, s) for a, c in (("Telegram", "设计评审群"), ("Slack", "客户沟通群"))
                       for s in tuple(SENDERS[1].split())[:1]]
    sender_patterns = (
        ("到{app}窗口看群聊，{chat}里{sender}最近说了什么", "看看{app}里{chat}的{sender}最近说了啥",
         "{app}的{chat}里{sender}刚刚说了些什么", "在{app}里找找{chat}{sender}的发言",
         "读一下{app}的{chat}里{sender}最近的几条消息",
         "帮我看看{app}里{chat}{sender}这两天说了什么", "去{app}翻翻{chat}{sender}的聊天记录",
         "{chat}里{sender}最近有说话吗，到{app}看看"),
        ("帮我看看{app}里{chat}{sender}这两天说了什么", "去{app}翻翻{chat}{sender}的聊天记录",
         "{chat}里{sender}最近有说话吗，到{app}看看"),
    )
    for split, patterns, rows in (("train", sender_patterns[0], sender_train_rows),
                                  ("calibration", sender_patterns[1], sender_cal_rows)):
        _family(result, "desktop", "sender-read", split, list(patterns), rows)

    send_rows_train = [("QQ", "RWKV技术研发群", "小王"), ("微信", "项目讨论群", "李工"), ("钉钉", "客服工作群", "阿杰"),
                       ("飞书", "产品体验群", "陈老师"), ("企业微信", "同学群", "张经理")]
    send_rows_cal = [("Telegram", "设计评审群", "小周"), ("Slack", "客户沟通群", "老赵")]
    send_patterns = (
        ("在{app}里给{chat}回复{sender}：收到，马上处理", "帮我在{app}的{chat}发一条消息说晚点回复",
         "到{app}窗口在{chat}给{sender}回一句我马上看", "在{app}里打开{chat}发消息通知大家开会",
         "帮我在{app}给{chat}发句辛苦了", "在{app}里给{chat}发消息说今天先到这",
         "去{app}的{chat}回{sender}一句知道了", "打开{app}，在{chat}里发个收到"),
        ("在{app}里给{chat}发消息说今天先到这", "去{app}的{chat}回{sender}一句知道了",
         "打开{app}，在{chat}里发个收到"),
    )
    for split, patterns, rows in (("train", send_patterns[0], send_rows_train),
                                  ("calibration", send_patterns[1], send_rows_cal)):
        _family(result, "desktop", "send-chat", split, list(patterns), rows)

    general_train = [
        "看看当前窗口里写了什么", "读一下现在这个窗口的内容", "把当前窗口显示的文字念给我听",
        "帮我看看前台窗口现在显示什么", "切换到记事本窗口看看里面的内容", "在文件资源管理器里打开下载文件夹",
        "在记事本里看看刚才记的那段话", "在任务管理器里看看哪个程序占内存", "把当前窗口往下翻一页",
        "看看桌面上现在开着哪些窗口", "切到画图窗口看看刚才画的图", "在便笺里读一下第一条记录",
    ]
    general_cal = [
        "读一下这个窗口里显示的文字", "看看现在最前面的窗口是什么内容",
        "帮我翻一下当前窗口的下一页", "在计算器窗口看看刚才的结果",
    ]
    for split, texts in (("train", general_train), ("calibration", general_cal)):
        for index, text in enumerate(texts):
            result.append(dict(text=text, locale="zh", action="desktop",
                               group=f"window-zh-general-{split}-{index}", split=split))

    howto_train_rows = [("QQ",), ("微信",), ("钉钉",), ("飞书",), ("企业微信",)]
    howto_cal_rows = [("Telegram",), ("Slack",)]
    howto_patterns = (
        ("{app}怎么撤回发错的消息", "{app}群公告怎么设置", "在{app}里怎么清空聊天记录",
         "{app}和微信哪个更适合办公", "怎么在{app}里@全体成员", "{app}密码忘了怎么办",
         "在{app}里怎么搜聊天记录", "{app}聊天记录怎么备份到电脑"),
        ("怎么禁止别人在{app}里拉我进群", "{app}转账限额是多少", "怎么在{app}里建一个新群",
         "{app}的消息提醒怎么关掉"),
    )
    for split, patterns, rows in (("train", howto_patterns[0], howto_train_rows),
                                  ("calibration", howto_patterns[1], howto_cal_rows)):
        _family(result, "qa", "app-howto", split, list(patterns), rows)

    search_train_rows = [("腾讯QQ",), ("微信团队",), ("钉钉官方",), ("飞书开放平台",), ("企业微信",)]
    search_cal_rows = [("Telegram",), ("Slack",)]
    search_patterns = (
        ("上网查一下{app}最近发布了什么新版本", "帮我搜下今年{app}的更新公告",
         "查查网上有没有{app}的公开报道", "{app}官网的下载地址是多少",
         "搜一下{app}的最新使用教程", "看看网上大家对{app}的评价怎么样",
         "查一下{app}在网上的官方介绍", "帮我上网确认下{app}的收费方案",
         "帮我搜下{app}最新的版本号", "上网看看{app}官网最近有什么公告",
         "查一下{app}公开的接口文档在哪", "网上搜搜{app}的新功能说明"),
        ("帮我搜下{app}最新的版本号", "上网看看{app}官网最近有什么公告",
         "查一下{app}公开的接口文档在哪", "网上搜搜{app}的新功能说明"),
    )
    for split, patterns, rows in (("train", search_patterns[0], search_train_rows),
                                  ("calibration", search_patterns[1], search_cal_rows)):
        _family(result, "search", "online-info", split, list(patterns), rows)

    about_train_rows = [("项目讨论群",), ("家庭群",), ("客服工作群",), ("读书会群",)]
    about_cal_rows = [("运维值班群",), ("摄影交流群",)]
    about_patterns = (
        ("{app}一般是干什么的", "想了解一下{app}这种群主要用来做什么",
         "{app}和普通聊天群有什么区别", "像{app}这样的群通常怎么管理"),
        ("{app}这个名字一般指什么群", "{app}通常有哪些人参加"),
    )
    for split, patterns, rows in (("train", about_patterns[0], about_train_rows),
                                  ("calibration", about_patterns[1], about_cal_rows)):
        _family(result, "qa", "chat-about", split, list(patterns), rows)

    doc_train_rows = [("群聊管理规范",), ("客服回复话术",), ("社区公约",), ("活动通知模板",)]
    doc_cal_rows = [("值班交接清单",), ("新人入群指引",)]
    doc_patterns = (
        ("帮我写一份{app}", "起草一份{app}，做成文档发我", "整理一份{app}的表格", "给团队做一份{app}模板"),
        ("帮我拟一份{app}", "做一份可打印的{app}"),
    )
    for split, patterns, rows in (("train", doc_patterns[0], doc_train_rows),
                                  ("calibration", doc_patterns[1], doc_cal_rows)):
        _family(result, "delegate", "artifact", split, list(patterns), rows)

    control_targets = {
        "train": ("文件资源管理器", "任务管理器", "计算器", "记事本", "画图程序", "日历", "录音机"),
        "calibration": ("控制面板", "便笺", "闹钟", "截图工具"),
    }
    control_patterns = (
        ("帮我在电脑上运行{app}程序", "我想打开{app}程序", "打开电脑上的{app}", "帮我把{app}窗口切到前台",
         "把{app}窗口最小化一下", "把{app}调到屏幕左边", "关闭{app}窗口"),
        ("在电脑上运行{app}", "我想打开{app}程序", "帮我把{app}窗口放到最前面", "请打开{app}并切到前台"),
    )
    for split, patterns in (("train", control_patterns[0]), ("calibration", control_patterns[1])):
        _family(result, "desktop", "system-control", split, list(patterns),
                [(app,) for app in control_targets[split]])

    system_actions = {
        "train": ("帮我关闭蓝牙", "把蓝牙打开", "麻烦把分辨率调整一下", "帮我改一下屏幕分辨率",
                  "复制一下当前文件路径", "把文件路径复制到剪贴板", "把屏幕亮度调低一点",
                  "帮我把音量开大一些", "打开飞行模式", "关闭夜间模式", "把电脑静音", "打开任务视图"),
        "calibration": ("麻烦把蓝牙关掉好吗", "帮我立即复制一下路径", "麻烦帮我改一下屏幕分辨率好吗",
                        "请把电脑音量调小一点", "把夜间模式关掉", "帮我复制一下这个文件路径"),
    }
    for split, texts in system_actions.items():
        for index, text in enumerate(texts):
            result.append(dict(text=text, locale="zh", action="desktop",
                               group=f"window-zh-system-action-{split}-{index}", split=split))

    doc_edits = {
        "train": ("把文档里第二段移到第一段前面", "把幻灯片里的标题对齐到左边", "把表格第三列删掉",
                  "把这段文字压缩一点", "把图片尺寸调小一些", "把报告里的结论挪到开头",
                  "把折线图的颜色改一下", "把这一页内容翻译成英文", "在文档末尾插入一页",
                  "把这个段落字号调大一点", "把表格边框加粗", "把列表第二项改成表格"),
        "calibration": ("把报告右侧的图表对齐到左边", "把总结那一段稍微压缩一点",
                        "把附录表格往后挪一页", "把第三栏的标题改短一些", "把封面上的日期改到右下角",
                        "把第二章的描述精简一些"),
    }
    for split, texts in doc_edits.items():
        for index, text in enumerate(texts):
            result.append(dict(text=text, locale="zh", action="followup",
                               group=f"window-zh-doc-edit-{split}-{index}", split=split))

    return result
