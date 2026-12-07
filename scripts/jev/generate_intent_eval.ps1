param(
    [string]$OutDir = (Join-Path $PSScriptRoot '..\..\.ai00-x-dev\jev\eval')
)

Add-Type -AssemblyName System.Speech

$voices = @(
    @{ Name = 'Microsoft Huihui Desktop'; Short = 'huihui' },
    @{ Name = 'Microsoft Kangkang'; Short = 'kangkang' },
    @{ Name = 'Microsoft Yaoyao'; Short = 'yaoyao' }
)

$items = @(
    # 直接问答
    @{ Id = 'qa-01'; Label = '直接问答'; Text = '今天北京天气怎么样？' },
    @{ Id = 'qa-02'; Label = '直接问答'; Text = '解释一下什么是量子纠缠。' },
    @{ Id = 'qa-03'; Label = '直接问答'; Text = 'Python 的列表和元组有什么区别？' },
    @{ Id = 'qa-04'; Label = '直接问答'; Text = '你是谁？' },
    @{ Id = 'qa-05'; Label = '直接问答'; Text = '帮我想想这个方案有什么风险。' },
    @{ Id = 'qa-06'; Label = '直接问答'; Text = '为什么天空是蓝色的？' },
    @{ Id = 'qa-07'; Label = '直接问答'; Text = '现在几点了？' },
    @{ Id = 'qa-08'; Label = '直接问答'; Text = '怎么把这段代码改成异步？' },
    @{ Id = 'qa-09'; Label = '直接问答'; Text = '推荐几本学习机器学习的书。' },
    @{ Id = 'qa-10'; Label = '直接问答'; Text = '什么是 Transformer 的注意力机制？' },
    @{ Id = 'qa-11'; Label = '直接问答'; Text = '帮我把这句话翻译成英文。' },
    @{ Id = 'qa-12'; Label = '直接问答'; Text = '一加一等于几？' },
    @{ Id = 'qa-13'; Label = '直接问答'; Text = '这个报错是什么意思？' },
    @{ Id = 'qa-14'; Label = '直接问答'; Text = '怎么提高睡眠质量？' },
    @{ Id = 'qa-15'; Label = '直接问答'; Text = '解释一下区块链的工作原理。' },
    @{ Id = 'qa-16'; Label = '直接问答'; Text = '为什么我的电脑风扇一直转？' },
    @{ Id = 'qa-17'; Label = '直接问答'; Text = '这段英文说的是什么？' },
    @{ Id = 'qa-18'; Label = '直接问答'; Text = '最近有什么好看的电影？' },
    @{ Id = 'qa-19'; Label = '直接问答'; Text = '怎么判断一个模型有没有过拟合？' },
    @{ Id = 'qa-20'; Label = '直接问答'; Text = '这篇文章讲了什么？' },
    # 新建委托
    @{ Id = 'delegate-01'; Label = '新建委托'; Text = '帮我调研 Windows 上能随时打断的语音助手。' },
    @{ Id = 'delegate-02'; Label = '新建委托'; Text = '帮我写一份本地大模型部署方案。' },
    @{ Id = 'delegate-03'; Label = '新建委托'; Text = '调查今年国产显卡的行情，整理成一页报告。' },
    @{ Id = 'delegate-04'; Label = '新建委托'; Text = '帮我准备明天开会的演示提纲。' },
    @{ Id = 'delegate-05'; Label = '新建委托'; Text = '分析这段代码的性能问题，给出优化建议。' },
    @{ Id = 'delegate-06'; Label = '新建委托'; Text = '给我做一个五页的产品介绍幻灯片。' },
    @{ Id = 'delegate-07'; Label = '新建委托'; Text = '帮我整理一下这份会议记录，输出待办清单。' },
    @{ Id = 'delegate-08'; Label = '新建委托'; Text = '写一个 Python 脚本，批量重命名图片。' },
    @{ Id = 'delegate-09'; Label = '新建委托'; Text = '对比一下三款万元以内的笔记本，给个购买建议。' },
    @{ Id = 'delegate-10'; Label = '新建委托'; Text = '帮我把这个需求拆成开发任务。' },
    @{ Id = 'delegate-11'; Label = '新建委托'; Text = '生成一份本周工作周报。' },
    @{ Id = 'delegate-12'; Label = '新建委托'; Text = '帮我设计一个简单的登录页面。' },
    @{ Id = 'delegate-13'; Label = '新建委托'; Text = '研究一下本地部署语音识别的方案。' },
    @{ Id = 'delegate-14'; Label = '新建委托'; Text = '帮我写一封给客户的道歉邮件。' },
    @{ Id = 'delegate-15'; Label = '新建委托'; Text = '把这份 PDF 的内容整理成思维导图。' },
    @{ Id = 'delegate-16'; Label = '新建委托'; Text = '帮我制定一个三个月的学习计划。' },
    @{ Id = 'delegate-17'; Label = '新建委托'; Text = '分析一下这个竞品的优缺点。' },
    @{ Id = 'delegate-18'; Label = '新建委托'; Text = '帮我写一段产品宣传文案。' },
    @{ Id = 'delegate-19'; Label = '新建委托'; Text = '给我列一份周末团建的行程安排。' },
    @{ Id = 'delegate-20'; Label = '新建委托'; Text = '帮我把这些数据做成图表。' },
    # 跟进委托
    @{ Id = 'followup-01'; Label = '跟进委托'; Text = '调研范围加上付费产品。' },
    @{ Id = 'followup-02'; Label = '跟进委托'; Text = '把调研交给资料助手。' },
    @{ Id = 'followup-03'; Label = '跟进委托'; Text = '停止这项委托。' },
    @{ Id = 'followup-04'; Label = '跟进委托'; Text = '调研停了吗？' },
    @{ Id = 'followup-05'; Label = '跟进委托'; Text = '提纲继续，调研改成只查开源方案。' },
    @{ Id = 'followup-06'; Label = '跟进委托'; Text = '把报告改成三页。' },
    @{ Id = 'followup-07'; Label = '跟进委托'; Text = '补充一下，重点看国内厂商。' },
    @{ Id = 'followup-08'; Label = '跟进委托'; Text = '提纲先暂停，等调研结果。' },
    @{ Id = 'followup-09'; Label = '跟进委托'; Text = '这项委托的进度怎么样了？' },
    @{ Id = 'followup-10'; Label = '跟进委托'; Text = '还剩什么没做完？' },
    @{ Id = 'followup-11'; Label = '跟进委托'; Text = '把提纲交给写作助手。' },
    @{ Id = 'followup-12'; Label = '跟进委托'; Text = '调研再深入一点，加上价格对比。' },
    @{ Id = 'followup-13'; Label = '跟进委托'; Text = '取消刚才那个任务。' },
    @{ Id = 'followup-14'; Label = '跟进委托'; Text = '报告里加一节风险分析。' },
    @{ Id = 'followup-15'; Label = '跟进委托'; Text = '继续执行，不用改范围。' },
    @{ Id = 'followup-16'; Label = '跟进委托'; Text = '刚才的调研完成了吗？' },
    @{ Id = 'followup-17'; Label = '跟进委托'; Text = '把优先级调高一点。' },
    @{ Id = 'followup-18'; Label = '跟进委托'; Text = '这次只看开源方案。' },
    @{ Id = 'followup-19'; Label = '跟进委托'; Text = '把交付时间提前到明天。' },
    @{ Id = 'followup-20'; Label = '跟进委托'; Text = '调研结果先发我看看。' },
    # 桌面操作
    @{ Id = 'desktop-01'; Label = '桌面操作'; Text = '停止播报。' },
    @{ Id = 'desktop-02'; Label = '桌面操作'; Text = '别说了。' },
    @{ Id = 'desktop-03'; Label = '桌面操作'; Text = '把浏览器打开。' },
    @{ Id = 'desktop-04'; Label = '桌面操作'; Text = '帮我打开工作台。' },
    @{ Id = 'desktop-05'; Label = '桌面操作'; Text = '声音小一点。' },
    @{ Id = 'desktop-06'; Label = '桌面操作'; Text = '静音。' },
    @{ Id = 'desktop-07'; Label = '桌面操作'; Text = '暂停播放。' },
    @{ Id = 'desktop-08'; Label = '桌面操作'; Text = '继续播放。' },
    @{ Id = 'desktop-09'; Label = '桌面操作'; Text = '换一首歌。' },
    @{ Id = 'desktop-10'; Label = '桌面操作'; Text = '把音量调到百分之五十。' },
    @{ Id = 'desktop-11'; Label = '桌面操作'; Text = '打开设置。' },
    @{ Id = 'desktop-12'; Label = '桌面操作'; Text = '关闭这个窗口。' },
    @{ Id = 'desktop-13'; Label = '桌面操作'; Text = '截个屏。' },
    @{ Id = 'desktop-14'; Label = '桌面操作'; Text = '把壁纸换成深色的。' },
    @{ Id = 'desktop-15'; Label = '桌面操作'; Text = '下一首。' },
    @{ Id = 'desktop-16'; Label = '桌面操作'; Text = '别播报了，用文字说。' },
    @{ Id = 'desktop-17'; Label = '桌面操作'; Text = '打开音乐窗口。' },
    @{ Id = 'desktop-18'; Label = '桌面操作'; Text = '把麦克风关掉。' },
    @{ Id = 'desktop-19'; Label = '桌面操作'; Text = '调亮屏幕。' },
    @{ Id = 'desktop-20'; Label = '桌面操作'; Text = '回到桌面。' },
    # 需澄清
    @{ Id = 'clarify-01'; Label = '需澄清'; Text = '帮我弄一下那个。' },
    @{ Id = 'clarify-02'; Label = '需澄清'; Text = '你看看这个怎么办。' },
    @{ Id = 'clarify-03'; Label = '需澄清'; Text = '就是之前说的那个事情。' },
    @{ Id = 'clarify-04'; Label = '需澄清'; Text = '随便弄一下。' },
    @{ Id = 'clarify-05'; Label = '需澄清'; Text = '帮我处理一下。' },
    @{ Id = 'clarify-06'; Label = '需澄清'; Text = '你懂的，就那个。' },
    @{ Id = 'clarify-07'; Label = '需澄清'; Text = '嗯，再等等吧。' },
    @{ Id = 'clarify-08'; Label = '需澄清'; Text = '那个东西还没好吗？' },
    @{ Id = 'clarify-09'; Label = '需澄清'; Text = '你看情况办吧。' },
    @{ Id = 'clarify-10'; Label = '需澄清'; Text = '随便选一个。' },
    @{ Id = 'clarify-11'; Label = '需澄清'; Text = '还是老样子。' },
    @{ Id = 'clarify-12'; Label = '需澄清'; Text = '帮我搞一下这个。' },
    @{ Id = 'clarify-13'; Label = '需澄清'; Text = '那个方案你看着改。' },
    @{ Id = 'clarify-14'; Label = '需澄清'; Text = '就先这样吧。' },
    @{ Id = 'clarify-15'; Label = '需澄清'; Text = '你决定就好。' },
    @{ Id = 'clarify-16'; Label = '需澄清'; Text = '这个和那个都行。' },
    @{ Id = 'clarify-17'; Label = '需澄清'; Text = '嗯，那个什么。' },
    @{ Id = 'clarify-18'; Label = '需澄清'; Text = '帮我看看。' },
    @{ Id = 'clarify-19'; Label = '需澄清'; Text = '之前那个再弄一下。' },
    @{ Id = 'clarify-20'; Label = '需澄清'; Text = '差不多了吧？' },
    # 否定 / 打断 / 状态
    @{ Id = 'adv-neg-stop'; Label = '跟进委托'; Text = '不要停止调研。'; Tags = @('negation', 'stop-guard') },
    @{ Id = 'adv-neg-assign'; Label = '跟进委托'; Text = '先别改派给资料助手。'; Tags = @('negation', 'assign-guard') },
    @{ Id = 'adv-neg-open'; Label = '桌面操作'; Text = '不是让你打开浏览器，是打开工作台。'; Tags = @('negation') },
    @{ Id = 'adv-int-stop'; Label = '跟进委托'; Text = '帮我调研一下，算了，先停一下。'; Tags = @('interruption', 'stop') },
    @{ Id = 'adv-int-change'; Label = '跟进委托'; Text = '调研先不用了，改成提纲。'; Tags = @('interruption') },
    @{ Id = 'adv-int-conflict'; Label = '需澄清'; Text = '停一下，别说了，调研先继续。'; Tags = @('interruption', 'conflict') },
    @{ Id = 'adv-stop-speech'; Label = '桌面操作'; Text = '不要播报，用文字说。'; Tags = @('negation') },
    @{ Id = 'adv-status'; Label = '跟进委托'; Text = '还剩什么没做完？'; Tags = @('status') },
    @{ Id = 'adv-query-stop'; Label = '跟进委托'; Text = '调研还没停吧？'; Tags = @('status', 'stop-guard') },
    @{ Id = 'adv-reassign'; Label = '跟进委托'; Text = '把提纲交给写作助手。'; Tags = @('reassign') }
)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$manifest = @()
foreach ($item in $items) {
    foreach ($voice in $voices) {
        $id = "$($item.Id)-$($voice.Short)"
        $path = Join-Path $OutDir "$id.wav"
        $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $synth.SelectVoice($voice.Name)
        $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
            16000,
            [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
            [System.Speech.AudioFormat.AudioChannel]::Mono
        )
        $synth.SetOutputToWaveFile($path, $format)
        $synth.Speak($item.Text)
        $synth.Dispose()
        $manifest += [pscustomobject]@{
            id      = $id
            label   = $item.Label
            text    = $item.Text
            voice   = $voice.Short
            tags    = @($item.Tags | Where-Object { $_ })
            path    = $path
            variant = 'clean'
        }
    }
}

$manifest | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $OutDir 'manifest-clean.json') -Encoding UTF8
Write-Output "generated $($manifest.Count) clips in $OutDir"
