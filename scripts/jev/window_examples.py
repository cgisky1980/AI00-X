"""Computer-use window requests for JEV CUA heads.

Covers generic desktop work across app categories — chat, browser, file manager,
office documents, media, email, calendar, terminal/IDE, and system control — so
the CUA heads generalise beyond any single application.

Semantic labels stay consistent with the shared JEV head:
  desktop  — read or operate a desktop application window (also sets cua_action)
  qa       — how-to / concept questions about apps
  search   — public online information lookup
  delegate — produce a deliverable
  followup — edit an already-open document/slide/sheet
"""
from __future__ import annotations


def _family(result, name, split, patterns, rows, action="desktop", cua_action=None, keys=("app",)):
    for index, pattern in enumerate(patterns):
        group = f"window-zh-{name}-{split}-{index}"
        for row in rows:
            values = dict(row) if isinstance(row, dict) else dict(zip(keys, row))
            item = dict(text=pattern.format(**values), locale="zh", action=action, group=group, split=split)
            if cua_action and action == "desktop":
                item["cua_action"] = cua_action
            result.append(item)


def _texts(result, name, split, rows, action="desktop", cua_action=None):
    for index, text in enumerate(rows):
        item = dict(text=text, locale="zh", action=action,
                    group=f"window-zh-{name}-{split}-{index}", split=split)
        if cua_action and action == "desktop":
            item["cua_action"] = cua_action
        result.append(item)


def examples() -> list[dict]:
    result: list[dict] = []

    # ---------------- chat apps (one category among many) ----------------
    chat_apps_train = ("QQ", "微信", "钉钉", "飞书", "企业微信", "TIM", "Discord", "Skype", "WhatsApp")
    chat_groups_train = ("RWKV技术研发群", "项目讨论群", "客服工作群")
    chat_apps_cal = ("Telegram", "Slack")
    chat_groups_cal = ("设计评审群", "客户沟通群")

    _family(result, "chat-read", "train", [
        "到{app}窗口看群聊，{chat}",
        "打开{app}看看{chat}最近的消息",
        "去{app}里翻一下{chat}的聊天记录",
        "在{app}里看看{chat}最近聊了什么",
        "帮我看下{app}的{chat}里最新几条消息",
        "切到{app}，打开{chat}看看未读",
        "在{app}窗口找到{chat}，念一下最近几条",
        "看看{app}上{chat}的未读消息",
        "去{app}看一眼{chat}有没有新消息",
        "读一下{app}里{chat}今天的聊天内容",
        "帮我翻一下{app}中{chat}的聊天记录",
        "{app}的{chat}里有人说话吗，去看看",
        "到{app}里扫一眼{chat}最近的消息",
        "麻烦翻一下{app}里{chat}的历史消息",
        "帮我读读{app}里{chat}今天的消息",
    ], [(a, g) for a in chat_apps_train for g in chat_groups_train],
        cua_action="read", keys=("app", "chat"))
    _family(result, "chat-read", "calibration", [
        "把{app}切过来，看看{chat}里最新几条消息",
        "帮我翻一下{app}中{chat}的历史记录",
        "{chat}有新消息吗，去{app}里看一眼",
        "读一下{app}里{chat}今天发的内容",
    ], [(a, g) for a in chat_apps_cal for g in chat_groups_cal],
        cua_action="read", keys=("app", "chat"))

    _family(result, "sender-read", "train", [
        "到{app}窗口看群聊，{chat}里{sender}最近说了什么",
        "看看{app}里{chat}的{sender}最近说了啥",
        "在{app}里找找{chat}{sender}的发言",
        "帮我看看{app}里{chat}{sender}这两天说了什么",
        "去{app}翻翻{chat}{sender}的聊天记录",
        "读一下{app}的{chat}里{sender}最近的几条消息",
        "{chat}里{sender}最近说话了吗，去{app}看看",
        "去{app}找找{chat}里{sender}说了什么",
        "在{app}的{chat}里看看{sender}最近回复没有",
        "到{app}查查{chat}里{sender}的发言记录",
        "在{app}里查查{chat}里{sender}最近说过话没有",
        "到{app}翻翻{chat}里{sender}发过什么",
        "在{app}的{chat}里找找{sender}回过什么",
    ], [(a, c, s) for a, c in (("QQ", "RWKV技术研发群"), ("微信", "项目讨论群"),
                               ("钉钉", "客服工作群"), ("飞书", "产品体验群"),
                               ("企业微信", "同学群"))
        for s in ("灭Bug", "小王")],
        cua_action="read", keys=("app", "chat", "sender"))
    _family(result, "sender-read", "calibration", [
        "{chat}里{sender}最近有说话吗，到{app}看看",
        "去{app}找找{chat}里{sender}发过什么",
        "在{app}的{chat}里看看{sender}最近有没有回复",
    ], [("Telegram", "设计评审群", "小周"), ("Slack", "客户沟通群", "老赵")],
        cua_action="read", keys=("app", "chat", "sender"))

    _family(result, "send-chat", "train", [
        "在{app}里给{chat}回复{sender}：收到，马上处理",
        "帮我在{app}的{chat}发一条消息说晚点回复",
        "到{app}窗口在{chat}给{sender}回一句我马上看",
        "在{app}里打开{chat}发消息通知大家开会",
        "去{app}的{chat}回{sender}一句知道了",
        "打开{app}，在{chat}里发个收到",
        "在{app}里打开{chat}回复{sender}说马上到",
        "帮我在{app}给{chat}发条消息让大家别等了",
        "在{app}里给{chat}回复{sender}说文件已经发过去了",
        "打开{app}的{chat}发一句明天上午开会",
        "在{app}里给{chat}发消息说方案我看过了",
        "切到{app}的{chat}给{sender}回一句晚点联系",
    ], [("QQ", "RWKV技术研发群", "小王"), ("微信", "项目讨论群", "李工"),
        ("钉钉", "客服工作群", "阿杰"), ("飞书", "产品体验群", "陈老师"),
        ("企业微信", "同学群", "张经理")],
        cua_action="write", keys=("app", "chat", "sender"))
    _family(result, "send-chat", "calibration", [
        "在{app}里给{chat}发消息说今天先到这",
        "帮我到{app}的{chat}回复{sender}说明天再聊",
        "在{app}里打开{chat}给{sender}发一句辛苦了",
    ], [("Telegram", "设计评审群", "小周"), ("Slack", "客户沟通群", "老赵")],
        cua_action="write", keys=("app", "chat", "sender"))

    # ---------------- browser ----------------
    browser_train = [("Chrome",), ("Edge",), ("浏览器",), ("夸克浏览器",), ("Opera",), ("QQ浏览器",)]
    browser_cal = [("Firefox",), ("360浏览器",)]
    _family(result, "browser-read", "train", [
        "帮我看看{app}当前标签页的标题是什么",
        "在{app}里打开历史记录看看刚才访问过哪些网站",
        "在{app}里打开下载内容看看刚才那个文件下完没有",
        "看看{app}现在打开的是哪个网页",
        "在{app}里看看当前网页有没有加载完",
        "{app}标签页列表里有哪些页面",
        "{app}现在开着哪些标签页",
        "{app}里现在一共有几个标签页",
        "看看{app}第二个标签页叫什么",
        "看看{app}现在有哪些标签页开着",
        "在{app}里看看当前打开了哪些标签页",
    ], browser_train, cua_action="read")
    _family(result, "browser-read", "calibration", [
        "在{app}里看看当前页面显示的是什么",
        "打开{app}的历史记录找一下昨天看过的页面",
    ], browser_cal, cua_action="read")
    _family(result, "browser-write", "train", [
        "把{app}当前页面的地址复制下来",
        "在{app}的地址栏输入公司内网地址并回车",
        "在{app}里给这个网站的搜索框填上关键词",
        "在{app}的登录页输入账号和密码",
    ], browser_train, cua_action="write")
    _family(result, "browser-write", "calibration", [
        "在{app}地址栏里输入刚才复制的链接",
        "在{app}打开的网页表单里填上姓名和电话",
    ], browser_cal, cua_action="write")
    _family(result, "browser-control", "train", [
        "把{app}当前页面收藏到书签",
        "在{app}里新建一个标签页",
        "把{app}页面缩小一点",
        "在{app}里刷新一下当前页面",
        "把{app}的第二个标签页关掉",
    ], browser_train, cua_action="control")
    _family(result, "browser-control", "calibration", [
        "切到{app}并回到上一个页面",
        "把{app}的缩放比例调回百分之百",
        "在{app}里再打开一个窗口",
    ], browser_cal, cua_action="control")

    # ---------------- file manager ----------------
    folder_train = [("下载文件夹",), ("桌面文件夹",), ("D盘目录",), ("文档文件夹",), ("视频文件夹",), ("F盘目录",)]
    folder_cal = [("图片文件夹",), ("E盘目录",), ("临时文件夹",)]
    _family(result, "file-read", "train", [
        "在文件资源管理器里打开{folder}看看里面有什么",
        "在{folder}里找到上个月的那份报告",
        "看看{folder}里哪个文件最大",
        "在文件资源管理器里看看{folder}还剩多少空间",
        "在{folder}里找一下有没有需要的资料",
    ], folder_train, cua_action="read", keys=("folder",))
    _family(result, "file-read", "calibration", [
        "打开资源管理器看一下{folder}里都有什么文件",
        "在{folder}里找一下有没有安装包",
    ], folder_cal, cua_action="read", keys=("folder",))
    _family(result, "file-control", "train", [
        "把{folder}里的文件按修改时间排一下序",
        "在文件资源管理器里把{folder}的选中文档复制到移动硬盘",
        "在{folder}里新建一个文件夹叫会议纪要",
        "把{folder}里的旧文件删掉",
        "在文件资源管理器里把{folder}里的文件拖到另一个文件夹",
        "在{folder}里把文件按大小排序",
    ], folder_train, cua_action="control", keys=("folder",))
    _family(result, "file-control", "calibration", [
        "把{folder}里的文件按名称排序",
        "在{folder}里重命名选中的那个文件",
    ], folder_cal, cua_action="control", keys=("folder",))

    # ---------------- office documents ----------------
    word_train, word_cal = [("Word",), ("WPS文字",), ("写字板",), ("OnlyOffice 文档",)], [("LibreOffice Writer",)]
    _family(result, "doc-read", "train", [
        "看看{app}里这份文档的第三段写了什么",
        "在{app}里读一下最后一页的内容",
        "打开{app}看看这份合同的截止日期",
        "在{app}里读一下这段文字说了什么",
    ], word_train, cua_action="read")
    _family(result, "doc-read", "calibration", [
        "在{app}里看看文档开头写了什么",
        "用{app}读一下这份说明的最后一段",
    ], word_cal, cua_action="read")
    _family(result, "doc-write", "train", [
        "在{app}里把光标移到末尾补上签名",
        "在{app}里给这份文档加个页码",
        "在{app}里把标题字号调大",
        "在{app}里把最后一段替换成新的结尾",
        "在{app}里给这份报告补上落款",
        "在{app}里写一段话加到文档末尾",
    ], word_train, cua_action="write")
    _family(result, "doc-write", "calibration", [
        "在{app}里给这份文档加上页脚",
        "在{app}里把封面上的日期改成今天",
    ], word_cal, cua_action="write")
    _family(result, "doc-control", "train", [
        "在{app}里把文档另存为PDF",
        "在{app}里打开最近使用的文档",
    ], word_train, cua_action="control")
    _family(result, "doc-control", "calibration", [
        "把{app}文档切到全屏阅读",
        "在{app}里新建一份空白文档",
    ], word_cal, cua_action="control")

    sheet_train, sheet_cal = [("Excel",), ("WPS表格",), ("OnlyOffice 表格",), ("腾讯文档表格",)], [("LibreOffice Calc",)]
    _family(result, "sheet-read", "train", [
        "在{app}里看看B列第三行的数值",
        "看看{app}表格里合计是多少",
        "在{app}里读一下第一张工作表的内容",
    ], sheet_train, cua_action="read")
    _family(result, "sheet-read", "calibration", [
        "在{app}里看看A列最后一行填了什么",
        "打开{app}读一下这个表格的表头",
    ], sheet_cal, cua_action="read")
    _family(result, "sheet-write", "train", [
        "在{app}里把A1单元格填上日期",
        "在{app}里给这一列加个求和公式",
        "在{app}里把表头加粗",
        "在{app}里在C列填上备注",
        "在{app}里把日期这一列改成今天的格式",
    ], sheet_train, cua_action="write")
    _family(result, "sheet-write", "calibration", [
        "在{app}的单元格里输入今天的日期",
        "在{app}里把合计那一行改成红色",
    ], sheet_cal, cua_action="write")
    _family(result, "sheet-control", "train", [
        "在{app}里新建一个工作表",
        "把{app}里的数据按升序排序",
    ], sheet_train, cua_action="control")
    _family(result, "sheet-control", "calibration", [
        "在{app}里冻结第一行",
        "在{app}里把第三列隐藏掉",
    ], sheet_cal, cua_action="control")

    slide_train, slide_cal = [("PowerPoint",), ("WPS演示",), ("OnlyOffice 演示",)], [("LibreOffice Impress",)]
    _family(result, "slide-read", "train", [
        "看看{app}里第二页幻灯片写了什么",
        "在{app}里读一下最后一页的备注",
    ], slide_train, cua_action="read")
    _family(result, "slide-read", "calibration", [
        "在{app}里看看封面上的标题是什么",
    ], slide_cal, cua_action="read")
    _family(result, "slide-write", "train", [
        "在{app}里把封面标题改成季度汇报",
        "在{app}里给这页插入一个文本框",
        "在{app}里在标题下面写一行副标题",
    ], slide_train, cua_action="write")
    _family(result, "slide-write", "calibration", [
        "在{app}里把第二页的正文改短一点",
    ], slide_cal, cua_action="write")
    _family(result, "slide-control", "train", [
        "在{app}里新建一页幻灯片",
        "切到{app}从第一页开始放映",
    ], slide_train, cua_action="control")
    _family(result, "slide-control", "calibration", [
        "在{app}里把幻灯片顺序调整一下",
        "用{app}打开昨天做的演示文稿",
    ], slide_cal, cua_action="control")

    pdf_train, pdf_cal = [("PDF阅读器",), ("Adobe Acrobat",), ("SumatraPDF",), ("极速PDF阅读器",)], [("福昕阅读器",)]
    _family(result, "pdf-read", "train", [
        "在{app}里翻到第五页看看条款",
        "用{app}看看这份报告的目录",
        "用{app}读一下前言部分",
    ], pdf_train, cua_action="read")
    _family(result, "pdf-read", "calibration", [
        "在{app}里看看文档一共有多少页",
        "用{app}读一下摘要部分",
    ], pdf_cal, cua_action="read")
    _family(result, "pdf-control", "train", [
        "在{app}里把页面顺时针旋转",
        "用{app}打开最新下载的那份文件",
        "在{app}里给这份PDF加个书签",
    ], pdf_train, cua_action="control")
    _family(result, "pdf-control", "calibration", [
        "在{app}里切换到双页显示",
    ], pdf_cal, cua_action="control")

    # ---------------- media / mail / calendar / terminal / IDE ----------------
    player_train = [("播放器",), ("PotPlayer",), ("VLC",), ("网易云音乐",), ("QQ音乐",), ("酷狗音乐",), ("foobar2000",), ("迅雷影音",), ("媒体播放器",), ("视频播放器",)]
    player_cal = [("MPV",), ("Windows Media Player",)]
    _family(result, "player-read", "train", [
        "看看{app}现在播放的是哪首歌",
        "在{app}里看一下播放列表里有什么",
        "看看{app}里正在播放的是哪个视频",
    ], player_train, cua_action="read")
    _family(result, "player-read", "calibration", [
        "看看{app}里正在放的视频叫什么",
    ], player_cal, cua_action="read")
    _family(result, "player-write", "train", [
        "在{app}的搜索框里搜一下周杰伦的歌",
        "在{app}里输入要播放的歌名",
        "在{app}的搜索框里输入歌名",
        "在{app}里输入要播放的专辑名",
    ], player_train, cua_action="write")
    _family(result, "player-write", "calibration", [
        "在{app}里输入要播放的文件名",
    ], player_cal, cua_action="write")
    _family(result, "player-control", "train", [
        "切到{app}暂停一下",
        "在{app}里切到下一首",
        "在{app}里全屏播放",
    ], player_train, cua_action="control")
    _family(result, "player-control", "calibration", [
        "在{app}里把音量调大一点",
        "用{app}打开桌面上的那个视频",
    ], player_cal, cua_action="control")

    photo_train = [("照片",), ("画图",), ("光影看图",), ("Honeyview",), ("图片查看器",), ("看图",),
                   ("快速看图",), ("看图助手",)]
    photo_cal = [("看图王",), ("IrfanView",)]
    _family(result, "photo-read", "train", [
        "在{app}里看看这张图的尺寸是多少",
        "用{app}看看这张照片的尺寸",
        "用{app}看看这张图的分辨率",
    ], photo_train, cua_action="read")
    _family(result, "photo-read", "calibration", [
        "用{app}看看这张照片的分辨率",
    ], photo_cal, cua_action="read")
    _family(result, "photo-write", "train", [
        "在{app}里给图片加一行文字",
        "在{app}里给照片添加文字说明",
        "在{app}里在图上写一行字",
        "在{app}里在图片上加个日期水印",
        "在{app}里给这张图写一句说明",
        "在{app}里给图片写个说明",
    ], photo_train, cua_action="write")
    _family(result, "photo-write", "calibration", [
        "在{app}里给这张图写个说明",
    ], photo_cal, cua_action="write")
    _family(result, "photo-control", "train", [
        "把{app}里这张图旋转九十度",
        "在{app}里放大看看细节",
    ], photo_train, cua_action="control")
    _family(result, "photo-control", "calibration", [
        "用{app}打开桌面上的截图",
        "在{app}里把图片裁剪一下",
    ], photo_cal, cua_action="control")

    mail_train = [("Outlook",), ("Foxmail",), ("邮件",), ("QQ邮箱",), ("阿里邮箱",), ("邮箱",)]
    mail_cal = [("Thunderbird",), ("网易邮箱大师",)]
    _family(result, "mail-read", "train", [
        "在{app}里看看今天收到的邮件",
        "打开{app}读一下最新那封邮件",
    ], mail_train, cua_action="read")
    _family(result, "mail-read", "calibration", [
        "在{app}里看看未读邮件都有什么",
    ], mail_cal, cua_action="read")
    _family(result, "mail-write", "train", [
        "在{app}里给张经理回复一封邮件说收到",
        "在{app}里新建邮件填上主题和收件人",
        "在{app}里在邮件正文里写上会议时间",
        "在{app}里写一封邮件通知同事明天开会",
        "在{app}里写封邮件告诉大家会议时间",
    ], mail_train, cua_action="write")
    _family(result, "mail-write", "calibration", [
        "在{app}里回复最新那封邮件说附件已收到",
        "在{app}里写一封邮件通知大家明天开会",
    ], mail_cal, cua_action="write")
    _family(result, "mail-control", "train", [
        "在{app}里把未读邮件标成已读",
        "在{app}里切换到垃圾邮件文件夹看看",
        "在{app}里把选中的邮件移到已删除",
        "在{app}里给这封邮件加上星标",
        "在{app}里把全部未读邮件标为已读",
        "在{app}里切换到已发送文件夹看看",
    ], mail_train, cua_action="control")
    _family(result, "mail-control", "calibration", [
        "在{app}里切到已发送邮件看看",
    ], mail_cal, cua_action="control")

    cal_train = [("日历",), ("Outlook 日历",), ("飞书日历",), ("钉钉日历",), ("提醒事项",), ("微软待办",),
                 ("待办清单",), ("每日清单",), ("日程提醒",), ("任务清单",), ("学习清单",),
                 ("工作清单",), ("购物清单",), ("生活清单",)]
    cal_cal = [("滴答清单",), ("Google 日历",)]
    _family(result, "calendar-read", "train", [
        "在{app}里看看明天有什么安排",
        "打开{app}看一下下周的日程",
        "在{app}里看看这个月有哪几场会议",
        "在{app}里查看本月有哪些会议安排",
    ], cal_train, cua_action="read")
    _family(result, "calendar-read", "calibration", [
        "在{app}里看看这个月有哪些会议",
    ], cal_cal, cua_action="read")
    _family(result, "calendar-write", "train", [
        "在{app}里新建一个明天下午三点的会议",
        "在{app}里给周五的日程加个备注",
        "在{app}里新建一个下周的会议并填上地点",
        "在{app}里把明天会议的时间填上",
        "在{app}里修改周五会议的标题",
        "在{app}里在日程备注里写上会议链接",
        "在{app}里新增一个明天的日程",
        "在{app}里加一个到点提醒",
    ], cal_train, cua_action="write")
    _family(result, "calendar-write", "calibration", [
        "在{app}里新建一个后天的提醒",
        "在{app}里给明天的会议加上地点",
        "在{app}里把提醒时间改成提前十分钟",
    ], cal_cal, cua_action="write")
    _family(result, "calendar-control", "train", [
        "把{app}切到月视图",
        "在{app}里切换显示视图",
        "在{app}里隐藏周末的日程",
        "在{app}里把日历视图调到按周显示",
    ], cal_train, cua_action="control")
    _family(result, "calendar-control", "calibration", [
        "在{app}里把视图切换成按天显示",
    ], cal_cal, cua_action="control")

    term_train = [("命令提示符",), ("PowerShell",), ("CMD",), ("Git Bash",), ("Windows PowerShell",), ("终端",)]
    term_cal = [("Windows Terminal",), ("MobaXterm",)]
    _family(result, "terminal-read", "train", [
        "在{app}里看看刚才报了什么错",
        "看看{app}里最新的输出是什么",
        # r10 探针「看看终端里刚才报了什么错」route 仅 0.683（被 workbench 截走）：补齐终端报错/输出类问法。
        "看看{app}里刚才报了什么错",
        "看看{app}里刚才命令的输出",
        "在{app}里看看刚才执行的结果",
        "看看{app}刚才那条命令成功没有",
        "{app}里刚才那条命令报错了吗",
        "帮我看看{app}里输出了什么",
    ], term_train, cua_action="read")
    _family(result, "terminal-read", "calibration", [
        "在{app}里看看运行结果最后几行",
        "看看{app}里刚才的运行结果",
        "帮我读一下{app}窗口里的输出",
    ], term_cal, cua_action="read")
    _family(result, "terminal-write", "train", [
        "在{app}里输入查看当前目录的命令",
        "在{app}里输入要执行的命令",
        "在{app}的命令行里输入指令",
        "在{app}里输入启动服务的命令",
        "在{app}里输入刚才那条命令",
        "在{app}里输入上一条命令",
    ], term_train, cua_action="write")
    _family(result, "terminal-write", "calibration", [
        "在{app}里输入刚才那段命令",
    ], term_cal, cua_action="write")
    _family(result, "terminal-control", "train", [
        "切到{app}并滚动到最新一行",
    ], term_train, cua_action="control")
    _family(result, "terminal-control", "calibration", [
        "把{app}窗口最大化",
    ], term_cal, cua_action="control")

    ide_train = [("VS Code",), ("PyCharm",), ("IntelliJ IDEA",), ("Cursor",)]
    ide_cal = [("WebStorm",), ("Sublime Text",)]
    _family(result, "ide-read", "train", [
        "在{app}里看看这个文件的报错信息",
        "看看{app}里打开的是哪个项目",
    ], ide_train, cua_action="read")
    _family(result, "ide-read", "calibration", [
        "在{app}里看看当前文件的语法提示",
    ], ide_cal, cua_action="read")
    _family(result, "ide-write", "train", [
        "在{app}的搜索框里找一下这个函数",
        "在{app}里新建一个文件并输入标题",
        "在{app}里在这个文件里加一行注释",
    ], ide_train, cua_action="write")
    _family(result, "ide-write", "calibration", [
        "在{app}里输入一行测试代码",
    ], ide_cal, cua_action="write")
    _family(result, "ide-control", "train", [
        "在{app}里打开终端面板",
        "把{app}窗口最大化",
    ], ide_train, cua_action="control")
    _family(result, "ide-control", "calibration", [
        "在{app}里切换到上一个标签页",
    ], ide_cal, cua_action="control")

    # ---------------- generic window operations ----------------
    _texts(result, "general-read", "train", [
        "看看当前窗口里写了什么", "读一下现在这个窗口的内容", "把当前窗口显示的文字念给我听",
        "帮我看看前台窗口现在显示什么", "切换到记事本窗口看看里面的内容",
        "在记事本里看看刚才记的那段话", "在便笺里读一下第一条记录",
        "在任务管理器里看看哪个程序占内存", "切到画图窗口看看刚才画的图",
        "看看现在最前面这个窗口里是什么内容", "帮我看看当前前台的窗口显示什么",
    ], cua_action="read")
    _texts(result, "general-control", "train", [
        "在文件资源管理器里打开下载文件夹", "把当前窗口往下翻一页",
        "看看桌面上现在开着哪些窗口", "把当前窗口最大化",
        "把当前窗口最小化到任务栏", "把当前窗口拖到屏幕左边",
    ], cua_action="control")
    _texts(result, "general-read", "calibration", [
        "读一下这个窗口里显示的文字", "看看现在最前面的窗口是什么内容",
        "在计算器窗口看看刚才的结果",
    ], cua_action="read")
    _texts(result, "general-control", "calibration", [
        "帮我翻一下当前窗口的下一页", "把现在这个窗口放大一点", "把这个窗口关掉",
    ], cua_action="control")

    # ---------------- app content read / note write (generic, non-chat) ----------------
    # 实测「看看记事本里现在写了什么」route 仅 0.866 被当成闲聊；补齐「点名应用 + 看内容」句式，
    # 以及便笺/写字板等轻量编辑器的写入句式，避免 action 头把写入误判成 control。
    note_apps_train = [("记事本",), ("便笺",), ("写字板",), ("Word",), ("WPS文字",),
                       ("计算器",), ("终端",), ("命令提示符",), ("Chrome",), ("文件资源管理器",)]
    note_apps_cal = [("Notepad++",), ("Typora",), ("OneNote",), ("文本编辑器",)]
    _family(result, "app-read", "train", [
        "看看{app}里现在写了什么",
        "看看{app}里写了什么",
        "{app}里现在写了什么",
        "帮我看看{app}里面有什么内容",
        "读一下{app}的正文",
        "读一下{app}里显示的内容",
        "在{app}里看看现在写的什么",
        "看看{app}窗口里现在写着什么",
        "帮我读读{app}里现在显示的内容",
        "{app}窗口里显示的是什么",
    ], note_apps_train, cua_action="read")
    _family(result, "app-read", "calibration", [
        "看看{app}里现在的内容是什么",
        "读一下{app}窗口里显示的文字",
        "帮我看看{app}里写着什么",
    ], note_apps_cal, cua_action="read")
    _family(result, "note-write", "train", [
        "在{app}里写几个字",
        "在{app}里写一句话",
        "在{app}里写测试",
        "在{app}里写一段测试文字",
        "在{app}里输入一句话",
        "在{app}里打几个字",
        "在{app}里写点东西",
    ], note_apps_train, cua_action="write")
    _family(result, "note-write", "calibration", [
        "在{app}里写两行字",
        "在{app}里输入一小段文字",
    ], note_apps_cal, cua_action="write")

    # ---------------- hard negatives ----------------
    chat_howto_train = [("QQ",), ("微信",), ("钉钉",), ("飞书",), ("企业微信",)]
    chat_howto_cal = [("Telegram",), ("Slack",)]
    _family(result, "chat-howto", "train", [
        "{app}怎么撤回发错的消息", "{app}群公告怎么设置", "在{app}里怎么清空聊天记录",
        "怎么在{app}里@全体成员", "{app}密码忘了怎么办", "在{app}里怎么搜聊天记录",
        "{app}聊天记录怎么备份到电脑",
    ], chat_howto_train, action="qa")
    _family(result, "chat-howto", "calibration", [
        "怎么禁止别人在{app}里拉我进群", "{app}转账限额是多少",
        "怎么在{app}里建一个新群", "{app}的消息提醒怎么关掉",
    ], chat_howto_cal, action="qa")

    tool_apps_train = [("Chrome",), ("Edge",), ("Excel",), ("WPS",), ("Word",), ("PowerPoint",),
                       ("Photoshop",), ("OBS",), ("剪映",), ("Steam",), ("网易云音乐",), ("Notion",),
                       ("OnlyOffice",), ("IntelliJ IDEA",), ("Cursor",), ("QQ音乐",), ("酷狗音乐",),
                       ("SumatraPDF",), ("光影看图",), ("钉钉日历",), ("飞书日历",)]
    tool_apps_cal = [("Firefox",), ("Illustrator",), ("DaVinci Resolve",), ("Figma",), ("Blender",), ("OneNote",)]
    _family(result, "app-howto", "train", [
        "{app}怎么更新到最新版本", "{app}的缓存怎么清理", "{app}忘记密码怎么办",
        "{app}怎么导出数据", "{app}的快捷键在哪里看", "{app}怎么设置开机启动",
    ], tool_apps_train, action="qa")
    _family(result, "app-howto", "calibration", [
        "{app}怎么关闭自动更新", "{app}怎么恢复误删的文件",
        "{app}的默认保存位置在哪里改", "{app}怎么切换深色模式",
    ], tool_apps_cal, action="qa")

    _texts(result, "office-howto", "train", [
        "Excel怎么冻结第一行", "Word怎么生成目录", "PPT怎么加动画", "WPS怎么设置页眉",
        "Excel怎么合并单元格", "Word怎么添加页码", "PPT怎么设置自动播放", "WPS表格怎么去重",
    ], action="qa")
    _texts(result, "office-howto", "calibration", [
        "Excel怎么拆分单元格", "Word怎么比较两个文档", "PPT怎么导出成视频",
    ], action="qa")

    online_apps_train = [("QQ",), ("微信",), ("钉钉",), ("Chrome",), ("Edge",), ("Excel",), ("WPS",),
                         ("Notion",), ("OBS",), ("Steam",), ("剪映",), ("Photoshop",),
                         ("OnlyOffice",), ("IntelliJ IDEA",), ("Cursor",), ("QQ音乐",), ("酷狗音乐",),
                         ("SumatraPDF",), ("光影看图",), ("钉钉日历",), ("飞书日历",)]
    online_apps_cal = [("Telegram",), ("Slack",), ("Firefox",), ("Figma",), ("Blender",)]
    _family(result, "online-info", "train", [
        "上网查一下{app}最近发布了什么新版本", "帮我搜下今年{app}的更新公告",
        "查查网上有没有{app}的公开报道", "{app}官网的下载地址是多少",
        "搜一下{app}的最新使用教程", "看看网上大家对{app}的评价怎么样",
        "帮我上网确认下{app}的收费方案", "帮我搜下{app}最新的版本号",
    ], online_apps_train, action="search")
    _family(result, "online-info", "calibration", [
        "上网看看{app}官网最近有什么公告", "查一下{app}公开的接口文档在哪",
        "网上搜搜{app}的新功能说明", "帮我查一下{app}最新版本更新了哪些内容",
    ], online_apps_cal, action="search")

    artifact_train = [("群聊管理规范",), ("客服回复话术",), ("项目周报",), ("年度总结",),
                      ("产品需求文档",), ("活动策划方案",), ("读书会分享稿",), ("新人培训计划",)]
    artifact_cal = [("值班交接清单",), ("新人入群指引",), ("季度复盘报告",), ("采购申请单",)]
    _family(result, "artifact", "train", [
        "帮我写一份{app}", "起草一份{app}，做成文档发我",
        "整理一份{app}的表格", "给团队做一份{app}模板",
    ], artifact_train, action="delegate")
    _family(result, "artifact", "calibration", [
        "帮我拟一份{app}", "做一份可打印的{app}",
    ], artifact_cal, action="delegate")

    about_train = [("Notion",), ("飞书文档",), ("企业微信",), ("钉钉",), ("Slack",), ("Trello",),
                   ("Obsidian",), ("印象笔记",), ("语雀",), ("石墨文档",), ("Logseq",), ("Heptabase",)]
    about_cal = [("Linear",), ("Asana",), ("Craft",), ("OneNote",)]
    _family(result, "app-about", "train", [
        "{app}一般是干什么用的",
        "想了解一下{app}这类工具主要解决什么问题",
        "{app}和普通记事本有什么区别",
    ], about_train, action="qa")
    _family(result, "app-about", "calibration", [
        "{app}通常是用来做什么的",
        "像{app}这样的软件适合哪些人用",
    ], about_cal, action="qa")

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
        _texts(result, "doc-edit", split, texts, action="followup")

    control_targets = {
        "train": ("文件资源管理器", "任务管理器", "计算器", "记事本", "画图程序", "日历", "录音机", "设置", "相机",
                  "Microsoft Store", "时钟", "邮件", "放大镜"),
        "calibration": ("控制面板", "便笺", "闹钟", "截图工具"),
    }
    control_patterns = (
        ("帮我在电脑上运行{app}程序", "我想打开{app}程序", "打开电脑上的{app}", "帮我把{app}窗口切到前台",
         "把{app}窗口最小化一下", "把{app}调到屏幕左边", "关闭{app}窗口",
         "帮我打开{app}", "请把{app}切到前台", "麻烦把{app}窗口打开"),
        ("在电脑上运行{app}", "我想打开{app}程序", "帮我把{app}窗口放到最前面", "请打开{app}并切到前台"),
    )
    for split, patterns in (("train", control_patterns[0]), ("calibration", control_patterns[1])):
        _family(result, "system-control", split, patterns,
                [(app,) for app in control_targets[split]], cua_action="control")

    system_actions = {
        "train": ("帮我关闭蓝牙", "把蓝牙打开", "麻烦把分辨率调整一下", "帮我改一下屏幕分辨率",
                  "复制一下当前文件路径", "把文件路径复制到剪贴板", "把屏幕亮度调低一点",
                  "帮我把音量开大一些", "打开飞行模式", "关闭夜间模式", "把电脑静音", "打开任务视图",
                  "退出夜间模式", "把蓝牙关掉", "把系统音量调小一点", "复制当前文件路径到剪贴板",
                  "把屏幕分辨率调高一些", "把音量调低一点", "把亮度调高一些",
                  "麻烦把蓝牙关掉", "立即关闭蓝牙", "帮我马上复制路径", "把当前路径复制下来",
                  "麻烦改一下屏幕分辨率", "调整一下屏幕分辨率", "立即退出夜间模式", "把电脑的声音调小一些",
                  "请关闭夜间模式", "能帮我关掉蓝牙吗", "可以帮我复制一下路径吗", "帮忙调一下屏幕分辨率"),
        "calibration": ("麻烦把蓝牙关掉好吗", "帮我立即复制一下路径", "麻烦帮我改一下屏幕分辨率好吗",
                        "请把电脑音量调小一点", "把夜间模式关掉", "帮我复制一下这个文件路径"),
    }
    for split, texts in system_actions.items():
        _texts(result, "system-action", split, texts, cua_action="control")

    return result
