# Ai00-X 前端视觉设计规范

> **文档定位**：本文档是 Ai00-X 全部前端（web-ui / underlay-ui / loader-ui / server/web / 官网 / Relay 主页）视觉设计的**唯一规则来源**。规则先于代码：任何实施步骤发现规则缺口或不合理之处，先修订本文档（并记入文末修订记录），再写代码。
>
> **文档结构（v1.0 起）**：**第一部 · 总则**（跨皮肤硬规则：皮肤体系、token、维度、组件、品牌、a11y、checklist、工作台流程——任何皮肤不得违反）+ **第二部 · 皮肤目录**（内置皮肤一览与默认皮肤签名）。设计系统是皮肤体系：内置皮肤由 taste-skill 发牌生成，用户可在设置页自制皮肤。
>
> 版本：v1.1 ｜ 皮肤体系：2026-11-22 ｜ 创建：2026-08-23 ｜ 总则+分册重排：2026-11-11 ｜ 配套实施计划：`.trae/documents/统一视觉设计规范与UI套件建设计划.md`、`.trae/documents/设计系统风格包机制与漫画风格-实施计划.md`

---

## 目录

**第一部 · 总则（跨皮肤硬规则）**

1. [皮肤体系](#一皮肤体系v102026-11-22-起取代风格包)
2. [Token 命名规则](#二token-命名规则)
3. [基础维度规范（通用）](#三基础维度规范通用)
4. [组件通用规则](#四组件通用规则)
5. [品牌资产（灵印）](#五品牌资产灵印)
6. [门面规则（通用）](#六门面规则通用)
7. [可访问性（通用底线）](#七可访问性通用底线)
8. [新页面 / 新前端接入 Checklist](#八新页面--新前端接入-checklist)
9. [工作台流程 UI（计划 / 执行 / 审核）](#九工作台流程-ui计划--执行--审核)

**第二部 · 皮肤目录**

10. [内置皮肤](#十内置皮肤taste-skill-发牌生成v10)
11. [修订记录](#十一修订记录)

---
---

# 第一部 · 总则（跨皮肤硬规则）

## 一、皮肤体系（v1.2，2026-11-29 皮肤单档化）

> **一句话**：皮肤 = 种子 → 派生。一份皮肤给出单档十来个**种子色** + 字体 + 形态档；全部语义 token（表面 5 级、文字 4 级、交互色阶、边框、状态色、git、滚动条、遮罩……）都是种子经 `color-mix(in oklab, …)` 派生的公式。变量名一个不改，存量 scss 无感。
>
> 实施记录：`参考/皮肤体系与taste-skill默认皮肤-实施记录.md` ｜ 决策：`参考/决策档案/2026-11-22-皮肤体系取代风格包.md`、`参考/决策档案/2026-11-29-皮肤单档化.md`

### 1.1 一个选择：皮肤

| 选择 | 取值 | 配置键 | `<html>` 属性 |
|---|---|---|---|
| 皮肤 | 内置 id 或用户皮肤 id | `themes.skin`（用户皮肤本体存 `themes.skins: Skin[]`） | `data-skin` + `data-buttons` / `data-radius` / `data-motion` |
| 该皮肤的明暗 | `dark` / `light`（由皮肤自带，不可单独切换） | `themes.current`（仅镜像为 `ai00-x-dark` / `ai00-x-light`，供 Rust 首帧背景与旧消费方） | `data-theme` + `data-theme-type`**双写**（= 皮肤 mode） |

**一个皮肤只有一档（暗或亮）**，mode 是皮肤自身属性（schema 强制）。不再有独立的「明暗」选择，也没有「跟随系统」：系统明暗只在**首次启动**（无任何保存）时用于挑默认皮肤。皮肤名称自带明暗标签（如「煤黑青柠 · 暗」）。

### 1.2 皮肤文件 `.ai00skin.json`（唯一数据结构，format 2）

```jsonc
{
  "format": 2, "id": "teal-paper", "name": "纸上青", "author": "…", "description": "…",
  "mode": "dark | light",                                                      // 单档，必填
  "seeds": { "bg", "surface", "ink", "muted", "accent", "accentInk",            // 必填 6 项
             "mark?", "markInk?", "success?", "warning?", "error?", "info?" },  // 可选，缺省派生
  "type":  { "display": "geist", "text": "geist", "mono": "geist-mono" },      // 只能选 FONT_CATALOG
  "shape": { "radius": "sharp|soft|round", "buttons": "solid|pill|tonal" },
  "motion": "full|reduced"
}
```

内置皮肤的**生成源**另可写 `palette`（brand/base）+ `mode` + `overrides`（单档种子覆盖），构建时由 `derive-skin.mjs` 派生 `seeds`。旧 format 1（`modes.dark` + `modes.light` 两档）只在加载/导入用户皮肤时兼容：按当前生效档自动升级为单档，保存时写 format 2。

种子语义：`bg` 底 / `surface` 面板 / `ink` 正文 / `muted` 次要文字 / `accent` **唯一交互色**（hover/选中/焦点/链接/主按钮）/ `accentInk` 主按钮文字 / `mark` **高亮笔**（选中填充、徽标、品牌字形；缺省=accent）。框架色 `deep`（壳层）、`high`（最高浮层）、`scrim`（遮罩）、`shadow`、`signature`（品牌字形色）由内核推导，用户不用管。

### 1.3 皮肤契约（硬性底线，任何皮肤不得违反；`checkSkin()` 自动校验）

| 对 | 门槛 | 级别 |
|---|---|---|
| 正文 / 底 | ≥ 7:1 | error（不可保存/不可构建） |
| 正文 / 面板 | ≥ 4.5:1 | error |
| 次要文字 / 底 | ≥ 4.5:1 | error |
| 交互色 / 底（要当链接字用） | ≥ 4.5:1 | error |
| 主按钮文字 / 交互色 | ≥ 4.5:1 | error |
| 高亮文字 / 高亮色 | ≥ 4.5:1 | error |
| 状态色 / 底 | ≥ 3:1 | warn |

另：**一个皮肤只有一个交互色**（accent）；高亮笔只做填充与标记，不做 hover/焦点；品牌资产（灵印字形、"Ai00-X" 名）跨皮肤不变，只变颜色；禁止紫/薰衣草作为皮肤交互色（taste-skill 纪律）。

### 1.4 生效机制（唯一路径，禁止旁路）

- **不写任何 inline CSS 变量**。ThemeService 只设 `<html>` 属性；内置皮肤的种子块在 design-system `css/skins.css`（每个 `html[data-skin=id]` 单块，`color-scheme` 取该皮肤的 mode；默认皮肤另挂 `:where(:root)` 兜底）；用户皮肤与编辑器预览由 `skinCss()` 生成，写入唯一的 `<style id="ai00-skin">`。
- 独立 HTML 入口（loader-ui / underlay-ui / web-ui 各页）首帧引导脚本读 localStorage 镜像键 `ai00-x:skin` + `ai00-x:skin-mode`（缺失时回退旧键 `ai00-x:theme-selection`，再回退 OS 媒体查询），写 `data-skin` + `data-theme` + `data-theme-type`（**双写**，只写 `data-theme` 会静默落回暗色）。
- JS 侧拿不到 CSS 变量的消费者（xterm / Monaco / MiniApp）用 `themeConfigFromSkin(skin)` 取字面色值；它与 `tokens/semantic.json` 的公式一一对应，改公式两边同改。

### 1.5 内置皮肤 = taste-skill 发牌（不凭个人审美挑）

内置皮肤一律由 `scripts/skin-from-taste.mjs <palette-id> --mode <dark|light>` 从 taste-skill 调色库（`library/palettes.json`，software 档）生成：调 `start.mjs brand` 取本档 `--p-*`（taste 自带的对比度修正与 action 回落），按 `--mode` 取本档或反档种子，过 `checkSkin` 后写 `skins/<id>.ai00skin.json`。**生成物勿手改；要改就重新发牌**。顺序与默认皮肤由 `skins/order.json` 决定（首项=默认）。新调色板先用 `start.mjs deal --page software --trade <saas|devtool|ai>` 发牌，取第一张。

### 1.6 用户皮肤

设置 · 外观 · 界面皮肤：画廊（色块预览，每张卡标注「暗/亮」）→ 从任意皮肤「以此为底新建」→ 编辑器（单档调种子、字体/圆角/按钮/动效分段选择，**整个界面实时预览**，对比度 error 时禁止保存）→ 导出 / 导入 `.ai00skin.json`（导入同样过 schema + 对比度；format 1 旧文件按当前生效档升级）。内置 id 不可覆盖；跨窗口经 `skin:changed` / `skins:changed` 广播 + localStorage 镜像收敛。

### 1.7 微动效层（移植自 taste-skill motion.css）

按钮 hover 上抬 1px、按下 1px + 缩 1.5%；可点卡片（`.ds-card` / `.ds-lift`）hover 抬起 2px；链接下划线描入（`.ds-link`）；hover 进 150ms 出 120ms；hover 位移只在精确指针上出现；焦点环 2px 交互色、即时出现不做动画；面板进入 = 淡入沉降 6px（`.ds-enter`，旧类 `ds-brush-reveal*` 兼容为同效果）。`data-motion="reduced"` 或系统减动效 → 只留颜色变化。**不搬**：滚动触发、首屏入场、卡片循环、数字滚动（营销页专属）。

### 1.8 新增一套内置皮肤（照做即可）

1. `node scripts/skin-from-taste.mjs <palette-id> --id <id> --name "显示名" --mode <dark|light> --radius <sharp|soft|round>`
2. 把 id 加进 `skins/order.json`
3. `pnpm --dir packages/design-system build`（`check-skins.mjs` 契约 + 对比度门禁）
4. 在本文档第二部「皮肤目录」加一行

## 二、Token 命名规则

Design tokens 采用 **W3C DTCG 2025.10 格式**（JSON、`$value`/`$type`/`$description`），三层架构：primitives（原始值）→ semantic（语义，明暗两套）→ component（组件级，按需）。

### 2.1 1:1 直出原则（核心，用户确认）

**JSON 分组路径就是 CSS 变量名，构建脚本只做机械转换（`.` → `-`），没有任何映射表。**

```
JSON:  color.bg.primary        →  CSS:  --color-bg-primary
JSON:  size.gap.1              →  CSS:  --size-gap-1
JSON:  motion.duration.fast    →  CSS:  --motion-duration-fast
```

**规则**：JSON 长什么样，CSS 变量就叫什么。新增 token 不需要改构建脚本，不需要维护任何映射。

### 2.2 别名 token

兼容名（`--radius-sm`、`--spacing-1`、`--font-sans` 等 ThemeService 依赖）**不用转换映射**，直接在 JSON 里用 DTCG 原生别名语法声明：

```json
{
  "alias": {
    "radius": {
      "sm": { "$value": "{size.radius.sm}", "$type": "dimension" }
    }
  }
}
```

生成：`--alias-radius-sm: var(--size-radius-sm);` —— **别名关系在数据里，不在代码里**。

### 2.3 命名 Do / Don't

| ✅ Do | ❌ Don't |
|-------|----------|
| 语义名：`color.bg.elevated`（做什么用） | 外观名：`color.light-gray-3`（长什么样） |
| 角色 + 层级：`color.text.muted` | 色值入名：`color-blue-500` 作为语义色使用 |
| 状态后缀：`border.focus`、`bg.hover` | 场景碎片名：`login-page-blue` |
| 数字刻度：`size.gap.1/2/3/4...`（数字=刻度序号） | 无意义序号：`shadow-1`、`shadow-2`（无法插入中间值） |

### 2.4 尺度设计规则

- 间距用 4px 基准数字刻度（1=4px，2=8px...），允许后续插入半档（如 1.5）。
- 颜色语义层引用 primitive 色板（`{color.ink.500}`），**组件与页面禁止直接引用 primitive**——必须走语义层，否则换肤失效。
- **形态一律走 token**：组件不得写死描边宽度（`--style-stroke-width`）、圆角（`--size-radius-*` / `--button-radius`）、焦点环（`--style-focus-ring`）、字体（`--font-family-*`）等字面值，否则换皮肤失效。新增颜色类 token 必须写成 `--skin-*` 种子的 color-mix 公式，禁止字面色值。

---

## 三、基础维度规范（通用）

> 本章定义跨风格的**结构纪律**（刻度、层级、用途、禁令）；具体色值全部由皮肤种子派生（公式见 `tokens/semantic.json`，皮肤见第二部）。

### 3.1 表面层级体系（核心）

表面层级是跨风格的结构骨架：所有皮肤共用同一组表面 token。**相邻两层至少差一档；不要用边框替代表面层级来表达层级**（卡片可带 1px 描边阴影环作为分界，但层级关系靠表面亮度差）。

| 层级 | Token | 用途 |
|------|-------|------|
| L0 | `color.bg.workbench` | 工作台编辑区（比全局背景深半档，沉浸区） |
| L1 | `color.bg.base` | app 全局背景 |
| L2 | `color.bg.sunken` | 工作区/内容侧栏 |
| L2-deep | `color.bg.shell` | 应用外壳导航（主侧边栏；与内容侧边栏拉开一档区隔） |
| L3 | `color.bg.card` | 卡片/面板 |
| L4 | `color.bg.overlay` | 浮层（dropdown/popover） |
| L5 | `color.bg.modal` | 弹窗/最高层 |

**表面分层用法（以工作台窗口为例）**：应用外壳导航 `shell` → 内容侧边栏（项目栏/对话栏）`sunken` → 中央画布 `base` → 卡片 `card/elevated`。**不要**让两个相邻侧栏同档（会糊成一块），也**不要**用边框替代表面层级。

**表面层可分辨性（v1.1 硬规则，暗色/亮色皮肤都适用）**：工作台的四个菜单承载层 `shell` / `workbench` / `sunken` / `base`，两两 OKLab 明度差必须 ≥ **0.012**（低于此值肉眼难分，等于没分层）；`scene` 与 `overlay` 同为浮层，差 ≥ **0.005** 不得撞色。由 `checkSkin()` 在构建（含编辑器保存）时校验，不达标即 error 阻断。浮层靠 `box-shadow` 辅助，不单靠明度。
>
> **为何亮色档需要单独约束**：taste-skill 的暗色主体调色板在做黑白反档时，亮色档只保证文字对比度，`bg` 直接取纯白（明度天花板）。若语义公式照搬暗色档，从 `bg` 下压得到的 `deep` 会挤在 `sunken` 附近，工作台导航与内容栏糊成一片（实测相邻差仅 0.001–0.009）。故 `core.js skinVars` 对亮色档的框架色做专门取值：
> - `deep`（shell）：从 `surface` 下压 0.03（暗色档仍从 `bg` 下压 0.035，逐字节不变）；
> - `scene`：亮色档按 `bg` 30% / `surface` 70% 混（暗色档仍 40/60），避开与 `overlay` 撞色。
>
> 修正只落在框架色派生层，**不手改皮肤种子 JSON**（生成物），暗色档取值逐字节不变。
>
> **为何不要求全 7 层严格单调**：亮色档 `base` 是纯白顶点，`scene` / `card` / `overlay` / `modal` 必然挤在 L≈0.94–1.0 的窄区间（总跨度约 0.06），物理上放不下 7 个均 ≥0.012 的可分辨层；强行单调会反把暗色档健康梯度（相邻 ≥0.019）拉坏。故契约只约束**真正相邻会出现在同一屏的菜单层**，浮层交阴影辅助。

**深度策略总则**：层次**首选表面亮度差**，阴影只做辅助；阴影统一为柔和模糊，颜色取皮肤 `shadow` 框架色。近黑不宜纯黑——暗色底保持墨色质感区间（Material #121212–#1E1E1E 共识）。

### 3.2 圆角（刻度语义跨皮肤；值随皮肤 shape.radius 档）

| Token | sharp / soft / round | 用途语义（跨皮肤不变） |
|-------|-----|------|
| `radius.sm` | 3 / 6 / 8px | 小元素：badge、input、tag |
| `radius.base` | 4 / 8 / 10px | 默认：按钮、卡片 |
| `radius.lg` | 6 / 12 / 16px | 中型卡片、**浮层弹窗统一档（dialog/panel/popup/胶囊外框）** |
| `radius.xl` | 8 / 16 / 20px | 大面板（慎用，新代码优先 lg） |
| `radius.2xl` | 10 / 20 / 24px | **废弃**：弹窗/浮窗禁用大圆角（2026-08-25 用户定案；存量迁移机会性清理） |
| `radius.full` | 9999px | 药丸、头像、圆钮（小尺寸元素的**形状语义**，非圆角装饰） |

> 刻度值由皮肤 `shape.radius` 档给出（默认皮肤 = sharp），但**用途语义与下列浮层纪律跨皮肤不变**。按钮圆角另走 `--button-radius`（`shape.buttons=pill` 时为全圆）。

**浮层圆角纪律（v0.15）**：
1. **浮层弹窗一律 `radius.lg` 档**——dialog / 悬浮面板 / 弹出卡 / 专注胶囊等外框，不使用 2xl 及以上大圆角；大圆角在弹窗上显廉价。
2. **内部容器酌情 `radius.base/sm` 档**，跟随嵌套层级递减，不超过宿主表面圆角。
3. **药丸形仅限小尺寸元素**（按钮/徽章/输入条/紧凑 chip）；大表面（宽 >240px）禁用 pill 形。
4. **唯一例外**：DynamicIsland compact 胶囊（产品签名形态，iOS 灵动岛语义）；其展开态仍走 `radius.lg`。

### 3.3 间距（白为息）

4px 基准：`1(4) / 2(8) / 3(12) / 4(16) / 5(20) / 6(24) / 8(32) / 10(40) / 12(48) / 16(64)`。

- **页面级留白从 32px 起**（`size.gap.8`+）；密度只允许出现在数据区（表格行高、紧凑列表）。
- 表单字段间距 12px；标签-输入间距 4px；按钮组间距 8px；弹窗内容 padding 16px。

### 3.4 文字层级

**四级角色（跨风格）**：

| 层级 | 用途 | 跨风格纪律 |
|------|------|-----------|
| **Display** | 空状态大标题、欢迎页标语、登录页标语、官网 hero | 只用于"门面时刻"；正文区禁用 Display 级。**字体族随皮肤 `type.display`**（默认皮肤=Geist） |
| **Title** | 卡片/面板/弹窗标题 | 20px / 600 档 |
| **Body** | 正文 | 14px / 400，行高 1.5 |
| **Data** | 统计值、token 计数、时间戳、版本号、终端输出 | **机器输出一律 mono + `font-variant-numeric: tabular-nums`**——跨风格不变 |

- **大数字 + 小标签**的组合（token 用量、会话数等）是产品级签名构图：数字用 Data 级 mono 大号（20–28px），标签用 Body 级 muted 小字。
- 文字四级亮度阶梯：primary/secondary/muted/disabled，层级靠亮度差而非字号微调。相邻级亮度差 ≥ 0.15（暗色）/ ≥ 0.13（亮色），保证一眼分层。具体值由皮肤种子派生（secondary = ink 与 muted 混合，disabled = muted 与 bg 混合）。
- 禁止：超过 3 种字号同屏（数据表格除外）。

### 3.5 语义色

success / warning / error / info 各配 `solid/bg/border` 变体。**语义色只表达状态语义，不用于美化**；大面积表面禁止用语义色；不与各风格签名色抢戏。基名（`--color-success` 等）经 aliases 引用 `*.solid`；状态色由皮肤 `success/warning/error/info` 种子给出（缺省按档取并推到 ≥3:1）。

### 3.6 玻璃克制规则

`backdrop-blur` **仅限浮层**：dialog / dropdown / tooltip / popover / 侧栏抽屉 / toast。卡片、面板、按钮一律实体表面。理由：可读性 + 性能。皮肤不得放宽到浮层之外。

### 3.7 图标

- 库：`lucide-react`；默认 `strokeWidth: 1.5`。
- 尺寸刻度：12 / 14 / 16 / 20 / 24px。
- 图标颜色跟随文字层级 token，不单独定义色。

### 3.8 z-index 分层

`0-50` 基础 → `50-100` 浮动 → `100-200` 覆盖/抽屉 → `200-300` 弹窗 → `300-400` tooltip/popover → `400+` 通知 → `500+` 右键菜单；应用级悬浮 UI（动态岛/悬浮球/歌词/音乐窗）走 chrome 层级 `50010/50020/50030`。禁止新增刻度外的魔法数字；**z-index ≥ 100 必须 `var(--z-*)`**（stylelint 卡点）。

### 3.9 动效时长

| Token | 值 | 用途 |
|-------|-----|------|
| `motion.duration.instant` | 0.1s | hover、按下 |
| `motion.duration.fast` | 0.15s | 高频反馈 |
| `motion.duration.base` | 0.3s | 常规过渡 |
| `motion.duration.slow` | 0.6s | 场景级切换 |
| 缓动 | standard / decelerate / accelerate；微动效层另有 `--m-ease`（taste-skill，见 1.7） | |

高频操作一律快速微动效（0.1–0.15s + standard easing）。微动效层见 1.7（移植自 taste-skill），不设签名动效。

---

## 四、组件通用规则

组件技术形态：shadcn 模式（Radix 无头原语 + CVA 变体 + `cn()`）。本章是跨皮肤的结构纪律；组件颜色全部来自皮肤派生 token，组件不得按皮肤 id 分叉。

### 4.1 技术形态与通用纪律

1. 新组件一律 **ds 系模式**（Radix 无头原语 + CVA + `ds-` 类，样式集中 `css/components.css`），双出口 `./react` 与 `./web`（Tooltip 例外：仅 `./react`，web 系自有 BEM 版同名冲突）。
2. **业务侧禁止手写下拉/弹出菜单——一律用 DropdownMenu/Popover**（散点自制是历史债务）。
3. 全部复用既有 token，禁止新硬编码值；形态（描边/阴影/圆角/focus/标题字体）一律走 `--style-*` 变量与 token，组件侧带默认值兜底。
4. 组件内文案走 `label()`（labels.ts 文案注入），包不依赖消费方 i18n。
5. 动效只走 3.9 时长刻度——浮层微动效 0.1–0.15s、Drawer 0.3s、骨架脉冲 ≈1.6s；微动效只走 1.7 的层，组件不得自造位移动画。

### 4.2 浮层（dialog / dropdown / popover / tooltip）

L4/L5 表面 + 允许 `backdrop-blur`（3.6 白名单内）+ 阴影分层；进出场 0.2–0.3s decelerate（**不**用签名动效，高频元素）；圆角走 3.2 浮层纪律（`radius.lg` 档）。

### 4.3 输入框

沉底表面（L2/L3 档）+ `radius.sm` 档；focus ring = `--style-focus-ring`（颜色随风格）；错误态 = error 色 ring。

### 4.4 Tab

当前项文字 primary、其余 muted；指示条平移 240ms `--m-ease-io`（taste-skill tab 指示条）。

### 4.5 加载

- 小场景：mono 省略号或简约 spinner（交互色）。
- 关键时刻（AI 开始生成）：灵印灵韵态（`animated`）。

### 4.6 空状态

大留白居中 + Display 级标题（低亮度 muted 色调，字体随皮肤）+ 单个 icon + 单个主行动。主行动是「一屏一处」高亮笔（`--color-brand-seal` = mark）的合法落点。

### 4.7 组件总目录（v0.13 扩展：交互原语 + 数据展示）

**交互原语（11）**：

| 组件 | 规则要点 |
|---|---|
| DropdownMenu | Content 复用 `.ds-menu`（与 ContextMenu 同款 L4 玻璃）；键盘导航 Radix 自带；进出 0.1–0.15s 微动效（高频） |
| Popover | `.ds-popover` 非模态锚定浮层；适合「锚点+面板」组合（如 Select 类自定义面板） |
| Tooltip（react 系） | `.ds-tooltip`：L4 玻璃小字 12px、delay 300ms；一句话以内，不承载操作 |
| Toast | `ToastProvider` + 命令式 `toast(msg, {variant})`；variant=info/success/warning/error——语义色只表状态（左缘状态条，不做整彩底）；L4 玻璃；默认 4s；**禁止**用于装饰性通知 |
| Progress | value 0–100；轨道沉底、填充 accent（default）或语义色（variant 仅表状态语义）；高 6px 细条 |
| Skeleton | 表面色底慢速脉冲（≈1.6s）；占位尺寸由消费方给，组件不自造宽度 |
| ScrollArea | 8px 命中区 4px 可见 thumb（表面浮起档）；容器滚动一律优先它，禁用裸 overflow+自绘滚动条 |
| Separator | 1px `--border-subtle`；horizontal/vertical；内容分组用，禁止当装饰线满屏铺 |
| Avatar | 圆形；src 加载失败 fallback 表面色圆底+首字；size sm/base/lg/xl；禁止彩色描边头像 |
| Empty | 大留白居中；默认 icon=BrandMark line muted；action 只放一个 |
| AlertDialog | L4 玻璃确认原语（组合式）；Action 可 destructive；命令式场景用 web 系 confirmService |

**数据展示（4）**：

| 组件 | 规则要点 |
|---|---|
| Table | 组合式（Table/TableHeader/TableBody/TableRow/TableHead/TableCell），**不做内建排序/分页**；卡片实体表面；行 hover=accent-50 浅染；表头 muted 12px；横向分隔 `--border-subtle`；数字列套 `.ds-data`（mono+tabular-nums，3.4 节机器输出纪律）；dense 变体才允许紧凑密度（密度只出现在数据区） |
| Tree | 每级缩进 16px+竖向 guide line；选中 accent-50 底；chevron 0.15s 旋转；非虚拟化——大列表由消费方组合 react-virtuoso |
| Drawer | Radix Dialog side 变体（right/left/top/bottom）；滑入 0.3s；遮罩+L4 玻璃面板；桌面端宽度 ≤ 480px 起步 |
| Pagination | 页码 mono+tabular-nums；当前页 accent 色；siblingCount 默认 1；与 Table 组合而非内嵌 |

---

## 五、品牌资产（灵印）

> 品牌资产**跨皮肤**（契约 1.3）：灵印字形、变体体系、品牌名 "Ai00-X" 在任何皮肤下不得替换或变形，**只变颜色**。印面颜色走 `--color-brand-glyph`（皮肤 signature：高亮笔色与底对比 ≥3 时用它，否则回落交互色）——默认皮肤暗色档为荧光青柠。

品牌主 LOGO 扣住**「灵」**字，以**印章**为形（v1.0 起印色随皮肤）。印者，落款也——品牌本身就是一枚印。

### 5.1 「灵」与 Ai00-X 的文化契合（设计依据）

「灵」字三千年的形义流变，恰是 Ai00-X 产品叙事的完美注脚：

| 演变阶段 | 字形 | 含义 | 对应 Ai00-X |
|----------|------|------|-------------|
| 甲骨文 | 霝（雨滴）+ 示（祭台） | "以舞降神"，人神沟通之媒介 | AI = 人与知识/智能之间的媒介 |
| 楚简 | 上雨下心 | 南方文化重"心灵体验" | 有心灵的 AI（情感陪伴/桌面宠物） |
| 宋明理学 | — | 朱熹"虚灵不昧"、王阳明"灵明即是良知" | 留白哲学（"白为息"）同源；AI 之"良知"对齐 |
| 当代语义 | 简体 灵（彐+火） | **灵感 / 灵敏 / 空灵 / 灵验** | 四大产品美德：激发灵感、响应灵敏、界面空灵、结果灵验 |

简化「灵」的字形本身也有视觉禀赋：上部「彐」笔画灵动轻盈，下部「火」撇捺舒展如火花跃动——上轻下燃，"灵感的火花"，天然是一个可抽象化的图形符号。

### 5.2 字形直构（v0.9 定案：古文「靈」× ai00-x，镂空圆脸擦 X）

印面之字不取简体「灵」（彐+火），以**古文「靈」**（上雨 · 中口 · 下巫）为文化起点，做几何直构——**镂空圆脸擦 X，四角冒头**（与产品内 CubeLoading 圆脸动画同源同形）：

| 古文「靈」部件 | 灵印元素 | Ai00-X 编码 |
|----------------|----------|-------------|
| **巫**（以舞降神，纵横天地轴线之交） | **几何粗笔 X**（圆头等宽，笔宽≈印宽 17%）——后层底座；**中段被圆脸挖空擦除，只余四角自环后冒头** | **ai00-x 之「X」**——巫贯通天地，圆脸遮不住轴线，品牌名落座为印之根基 |
| **口** | **镂空圆脸**（环形描边 r≈印宽 35%，环宽≈7%，印心透底）——居中环抱，X 的断面接缝正好藏于环描边之下 | 「靈」之「口」，呼吸之枢 |
| **雨**（雨滴垂落） | 两枚**实心圆眼**（r≈印宽 6%），与环同色，居于环内水平线两侧 | **ai00 之「00」**；"有灵之眼"——圆脸 + 双眼即熊猫脸，与桌面宠物（有心灵的 AI）同源同形 |

全印可读作 **0·0·X**（双眼×2 + 墨X）；又合一张**"有灵性的脸"**（环为面、眼为目、X 为骨）。X 既是「巫」亦是品牌名，双眼既是「雨」亦是 00——形义名三位一体。

结构律与印色：
- **单色印，无框无底**：整个字形（X + 环 + 眼）一色构成，无外框无底面——印的仪式感来自纯粹；
- X 中段被环内区域 mask 擦除，四角冒头长度≈印宽 17.5%；断面被环描边覆盖，视觉上 X 自环后穿出；
- **挖空印心**：环内透底，印落在任何表面印心即透该色；
- **变色即变体**：ink 走 currentColor（主题自适应，日常导航标）；seal 走 `--color-brand-glyph`（门面仪式）；inverse 走 `--color-bg-base`（放在交互色/墨色实体块上）；line 走 muted（水印）；
- **灵韵态（animated）**：圆环呼吸 + 双眼眨眼（X 静止为骨）——产品 loading（CubeLoading）即灵韵态封装，二者同源同形（单一字形来源 brand-mark.tsx），仅用于 loading / 启动等「AI 运行」场景，LOGO 由此"活"起来；
- 上轻下重：双眼轻灵在上，墨 X 沉稳为底，稳如印钮。

### 5.3 主形态规格

**「灵印」：镂空圆脸擦 X，四角冒头（单色印）**

| 要素 | 规格 |
|------|------|
| 字形 | 镂空圆环（r≈印宽 35%、环宽≈7%）擦除 X（笔宽≈17%、圆头）中段，四角冒头；环内双眼（r≈6%）与环同色；0·0·X 三读 |
| ink（默认） | 无底无框；全字形 currentColor（text-primary）——主题自适应 |
| seal | 全字形 `--color-brand-glyph`，无框无底——门面仪式 |
| inverse | 全字形 `--color-bg-base`——放在实体色块上 |
| 字腔留白 | 印心透底；X 四角端点距印缘≈12.5% |
| 最小尺寸 | 16px（favicon/状态图标）；16px 以下双眼退化为双点 |
| 灵韵态 | `animated` prop：呼吸（scale 0.96↔1.03，2s）+ 眨眼（scaleY 0.08，右眼延迟 0.16s）；X 不动 |

### 5.4 变体体系

| 变体 | 构成 | 用途 |
|------|------|------|
| **水墨版 ink**（默认） | currentColor 字形 | 应用内导航标、页头、日常场景（主题自适应） |
| **印章版 seal** | `--color-brand-glyph` 色字形（无框无底） | 官网导航、启动器页头、安装图标、favicon 等门面仪式 |
| **反白版 inverse** | 底色字形 | 交互色/墨色实体块上的标 |
| **水印版 line** | 同 ink 字形，muted 色（透明度由消费方控制） | 大尺寸装饰水印、loading 过渡 |
| **落款版 lockup** | 印章版缩小 + 品牌 wordmark（"Ai00-X"）横排 | 文档页脚、关于弹窗、加载页 |

### 5.5 使用纪律

1. **一屏一印**：LOGO 印章本身就是页面的那一处品牌落款；页面已有灵印时，不再放其他品牌强调色元素（CTA 改用交互色）。
2. **不拉伸、不描边、不加投影特效**：印章的仪式感来自纯粹。
3. **「灵」字不做装饰性散用**：正文/背景禁止大字"灵"水印（线稿版限低透明度 0.06 以下装饰场景）。
4. **配色绑定 token**：印面 = `--color-brand-glyph`，随皮肤变化，禁止组件内写死印色。
5. **实现形态**：design-system 包提供 `<BrandMark variant="ink|seal|inverse|line|lockup" size={n} animated? />` SVG 组件（自绘几何化字形 path + mask 擦除，不依赖字体文件）；官网/Relay 静态页内联同款 SVG。
6. **位图资产生成**：`pnpm --filter @ai00-x/design-system run brand:icons`（scripts/generate-brand-icons.mjs，resvg 渲染，字形参数与 brand-mark.tsx 逐一对应）——输出 `brand-1024.png`（tauri icon 源）、`Logo-ICON.png`（512 印章色）、三 UI `public/favicon.{png,svg}`（PNG 32 印章色 / SVG 明暗自适应：亮=深墨 暗=宣纸白）、Linux hicolor 全尺寸；客户端全套图标（ico/icns/Square/StoreLogo）由 `pnpm tauri icon src/apps/desktop/icons/brand-1024.png --output src/apps/desktop/icons` 生成。字形迭代后跑这两个命令即可全量更新。

---

## 六、门面规则（通用）

门面 = 用户第一眼。**从官网到应用内，任何触点看到的都是同一个品牌**：同一套表面层级、同一个印色 token（`--color-brand-glyph`）、同一个 Display 级标题位、同一个 mark。门面底色/标语字体/CTA 色全部来自当前皮肤。

### 6.1 五处门面清单

| # | 门面 | 位置 |
|---|------|------|
| 1 | 官网 | `server/sites/ai00-x.com/index.html`（+ `sites/default/index.html` 同步） |
| 2 | 启动器登录/引导 | `client/src/loader-ui/src/pages/Login.tsx` + `OnboardingPanel.tsx` |
| 3 | 主应用欢迎页 | `client/src/web-ui/src/app/scenes/welcome/WelcomeScene.tsx`（Code/Task 两模式） |
| 4 | 后台/会员登录页 | `server/web/src/pages/Login/index.tsx` + `Me/MemberLogin.tsx` |
| 5 | Relay 主页 | `client/src/crates/relay/static/homepage/index.html` |

### 6.2 品牌 mark

**「灵印」**（见第五章）为唯一官方 mark，由 design-system 包提供 `<BrandMark>` SVG 组件，五处门面统一使用；位图资产（favicon/安装图标/Logo-ICON）由 `brand:icons` + `tauri icon` 从同源字形生成。**每个门面页头必须有灵印。**

### 6.3 门面通用规则

- 品牌名一律 "Ai00-X"（"Ai00 Salvo" 旧名清零）；**品牌符号 = 灵印**，标准组合为「灵印 + Ai00-X wordmark」横排落款。
- 官网/Relay 为静态单文件 HTML：内联 `tokens.standalone.css`（构建产物）+ 灵印 SVG，保持零外部依赖。
- **门面 vs 皮肤（v1.0）**：应用内门面（启动器登录/引导、主应用欢迎页）**跟随当前皮肤**；官网、Relay 主页、后台（server/web）是独立静态资产，本轮不消费皮肤（后续另立项，届时固定默认皮肤）。

---

## 七、可访问性（通用底线）

1. 对比度：明暗两主题下，正文文字对所在表面 ≥ **4.5:1**（WCAG AA）；大字号（≥18px bold 或 ≥24px）与图形/交互指示 ≥ **3:1**。辅助文字（muted/hint）≥ 3:1，不用于正文。
2. 对比度由 `checkSkin()` 在构建期（`check-skins.mjs`）与编辑器保存时自动计算（WCAG 2.x 公式），门槛见 1.3；**不再人工回填实测表**。
3. 动效尊重 `prefers-reduced-motion`：签名动效在 reduce 模式下退化为淡入；位移反馈退化为纯颜色变化。
4. 焦点可见：所有可交互元素 focus ring 不移除（颜色随风格，走 `--style-focus-ring`）。
5. v1.0 起不使用表面纹理（宣纸颗粒已删除）；如未来皮肤引入纹理，必须不影响文字判读并在 `prefers-contrast: more` 时关闭。

---

## 八、新页面 / 新前端接入 Checklist

按序逐项检查：

- [ ] 1. 引入 `@ai00-x/design-system`（CSS 产物或 React 组件），无本地自定义色板
- [ ] 2. 表面全部使用表面层级 token（无自造背景色）
- [ ] 3. 交互色只有皮肤 accent（`--color-accent-*`），无第二交互色
- [ ] 4. 高亮笔 CTA（`--color-brand-seal`）≤ 一屏一处
- [ ] 5. 标题层级符合四级文字角色（门面页有 Display 级标题，字体随皮肤）
- [ ] 6. 机器输出（数字/时间戳/版本）用 mono + tabular-nums
- [ ] 7. 间距走刻度，页面级留白 ≥ 32px
- [ ] 8. backdrop-blur 只在浮层
- [ ] 9. 动效只走微动效层（1.7），无自造位移动画
- [ ] 10. 无硬编码色值/px/z-index（用 var/token；stylelint 检查）；形态（描边/阴影/圆角/focus/标题字体）一律走 `--style-*` 变量与 token
- [ ] 11. 明暗两档 × 全部内置皮肤组合下截图验证
- [ ] 12. 门面页：有 `<BrandMark>`、品牌名 "Ai00-X"
- [ ] 13. 皮肤/派生公式变更后：`pnpm --dir packages/design-system build`（check-skins 全绿）+ 全部皮肤 × 明暗下交互四态（hover/active/focus/disabled）可辨识；stylelint 全绿

> **桌面插件（module / iframe 承载）同样受本规范约束**：module 承载直接消费宿主页面 token；iframe 承载（沙箱隔离）自建与宿主同名的两档变量表。

---

## 九、工作台流程 UI（计划 / 执行 / 审核）

产品把 Agent 工作固定成三段：**先计划 → 再执行（任务列表）→ 最后人类审核**。所有工作台（任务场景、项目场景、看板、插件工作台）必须共用同一套流程表达，禁止各自长一套。本章是产品级 UI 结构规则，**跨风格生效**（用色走交互色 token，随风格切换）。

### 9.1 状态到阶段的映射（唯一来源）

技术状态 6 个，业务阶段 3 个，映射只有一份：`app/scenes/workbench/workbenchStage.ts` 的 `stageOf()`。

| 技术状态 | 业务阶段 | 呈现 |
|---|---|---|
| `planning` | 计划 | 计划段 active |
| `running` / `stopped` | 执行 | 执行段 active |
| `awaiting` | 审核 | 审核段 active |
| `done` | — | 三段全部 done |
| `failed` | 执行 | 执行段 failed |

新增状态时必须先改这张表，再改任何 UI。

### 9.2 一张计划卡 + 一个紧凑状态条（v0.23 收敛）

同一份计划文档只允许两种呈现，禁止再长出第三种平行视图（Hero / Timeline / Insights / Summary / 任务卡 / 侧栏要点等，v0.23 全部并入计划卡）：

| 形态 | 组件 | 用在哪 |
|---|---|---|
| 计划卡（主舞台） | `WorkbenchPlanCard` | 中央计划页（首页标签）——计划、批准、执行进度、验收全在这一张卡上 |
| 紧凑状态条 | `WorkbenchProgress`（compact）+ `WorkbenchStageBar` / `WorkbenchStageDots` | 任务行、看板卡、对话头部、输入框上方任务状态卡 |

- **数据源唯一**：计划卡只消费既有解析器（`parsePlanSteps` / `deriveStepState` / `parseAcceptance` / `parsePlanPolicy`）与 `stageOf()`，不新增后端字段。
- **计划卡结构固定三段**：标题区（目标 + 三段阶段条）→ 步骤列表（每行 = 状态 + 标题 + 工人 chip + 可折叠验证/证据）→ 底部动作区（随阶段切换：批准并执行 → 执行统计 → 验收）。
- **空态 / 加载态**：规划中用 Skeleton 步骤行 + 一句进度文案；无计划时用 Empty；禁止只放一行空文案或孤立 spinner。
- **状态词汇统一**：列表、看板、头部一律用 `stageOf()` 的三个阶段 + 「需要你」徽标（覆盖待批准 / 提问 / 待验收 / **执行失败待处理**——额度、凭据、模型等修好后点「已修好，重试」）；技术状态（`taskPhase`）只作内部映射，不直接出 UI 文案。看板 = 三列（计划 / 执行 / 审核）+ 完成。

### 9.3 视觉规则

- **唯一交互色**：进行中的节点用交互色（`--color-accent`）；已完成段用交互色 + 45% 透明连接线；未到段用 `--color-border` 灰环。
- **失败只用语义色**：执行段失败用 `--color-danger`，且只出现在该段，不做全条染色。
- **完成态不庆祝**：三段完成只显示对勾，不加动画、不加品牌强调色。
- **宽度**：流程条内容自适应；`compact` 只留节点与连接线（节点 12px、线 12px），保证窄头部不与标题抢空间。
- **节奏**：流程条所在行的高度不得超过对话头部标题行，避免头部变厚。

### 9.4 验收区纪律（v0.23：移入计划卡）

- 验收区是计划卡底部动作区的「审核」态，只在 `stageOf() === 'review'`（`awaiting`）时出现；**全工作台只有这一处验收入口**，对话输入区不再承载验收档位。
- 内容固定三块：验收项勾选（来自 `parseAcceptance`）、交付物清单（等宽字体、最多 6 条 + `+N`）、两个动作。
- 动作只有两个：**通过**（`completeTask`，**全部验收项勾选后才可点**）、**退回**（清除 `agentCompletedAt`，回到执行态，理由写在对话里）。不提供「忽略」——审核必须留下结论。
- 通过后阶段条三段全绿；退回后阶段条回到执行段。

### 9.5 进度模块（Agent 必备件）

参考 ZCode 的进度卡，做成标准件 `WorkbenchProgress`，所有任务视图共用。

- **数据源唯一**：计划文档的步骤 checklist（`parseStepItems`）。不新增状态字段，不手写进度数字。
- **三态一行一条**：已完成（对勾 + 删除线 + 弱文本）、进行中（箭头 + 交互色 + 浅底）、待办（空心圆 + 弱文本）。
- **标题行**：`进度` + `已完成/总数`（mono + `tabular-nums`）；没有计划时显示说明文案，**不允许编造百分比**。
- **两处呈现**：计划卡步骤列表是完整列表；输入框上方的任务状态卡显示 `2/5` 紧凑进度与当前步骤。二者同源，数字必须一致。
- **位置统一**：完整列表就是计划卡的步骤列表（v0.23 起不另设进度抽屉）；紧凑呈现只在状态条与输入框任务状态卡。

### 9.6 人类介入位置（v0.23：提问在输入框，批准与验收在计划页）

产品约束：**ask user 在输入框；批准计划与最终验收在中央计划卡；同一时刻只有一个推进按钮**。

- **提问在输入框**：agent 的提问（ask user）与用户插话 / steer 只在输入框卡片顶部出现：状态点（琥珀=等你回答）+ 一句话标题 + 计数（mono）+ 内容（≤40vh 滚动）+ 右对齐动作行（次要在前、推进在后）。
- **批准与验收在计划卡**：「批准并执行」与「通过 / 退回」只出现在计划卡底部动作区；`exit_plan_mode` 与 `ai00_plan_write` 两条路径汇入同一个计划卡「待批准」态，禁止在输入框 dock、消息流或浮层另设批准 / 验收入口。
- **唯一推进按钮**：一屏同一时刻只有一个推进动作（批准并执行 / 通过）。「批准并执行」是计划页唯一允许使用高亮笔 CTA（`ds-btn--seal`）的位置（仍受一屏最多一处约束）。
- **改计划即重新待批**：批准后若用户修改了计划（就地编辑或源码编辑），自动清除批准并通过 steer / 队列通道向 agent 发送结构化「计划已修改：diff 摘要」，计划卡回到待批准态。
- **不锁输入**：提问档位出现时输入框仍可写，发送键语义随档位变化（回答 / 补充说明）。
- **留痕在消息流**：动作结束后只在消息流追加一条事实记录（计划已批准 / 计划已修改 / 已验收 / 已退回），交互本身不沉淀成卡片。
- **主操作不兼任发送**：通过、批准必须显式点按钮，禁止让「发送」顺带完成正向结论，避免误触。

### 9.7 三栏与标签框架（所有工作台统一）

**布局**：左（场景列表/项目树）+ 中（多标签）+ 右（常驻对话）。对话永远在最右、宽度可拖拽（`workbench.chatWidth`），不随场景改变位置。

> **例外：快速问答任务**（`executionMode === 'quick'`）不生成计划文档，因此不设中央标签区：左任务列表 + 占满剩余空间的对话主区。此时对话不再限宽，也不渲染计划页、计划标签、阶段条与审批卡。

**标签规则**（`WorkbenchTabs`，全部工作台同一份实现）：

- 第一个标签是**首页**，在**有中央区的场景**中永远存在、永远不可关闭（快速问答任务无中央区，故无首页标签）：
  - 任务 / 项目工作台 → 计划页（计划卡：计划 + 批准 + 执行进度 + 验收；计划书全文为次要「源码」入口）
  - 插件工作台 → 插件页面本身（如「动态背景」的预览）
- 其余标签 = 只读文件预览，可关闭、按绝对路径去重、最多 8 个。
- 视觉：标签栏高 `--spacing-8`、字号 `--font-size-xs`、图标 13px、间距走 token；选中态 = 文字 `--color-text-primary` + 底部 2px 交互色指示条；未选中 `--color-text-secondary`；关闭键仅 hover/focus 时显示。
- 首页标签不带关闭键；标签溢出横向滚动且隐藏滚动条；不提供「关闭全部」。
- 插件宿主在切到文件标签时**只隐藏不卸载**，避免插件状态丢失。
- **计划详情不设侧边抽屉**：计划内容只在中央计划页呈现；对话头部、进度数字与输入框任务卡均不再提供「打开计划抽屉」入口。任务看板的任务详情抽屉不属于对话页，保持原样。

### 9.8 DSH 对话消息流（通用会话 / 会话浮层 / 工作台共用）

三种对话容器（DSH 主场景、AgentTheater 会话浮层、任务 / 项目工作台）渲染同一套消息件，形态与节奏必须一致；差异只允许出现在容器留白上。

- **角色形态**：助手 = 无头像、无外框、无「AI」标题的文档流；用户 = 右侧气泡（`--element-bg-base` 表面，全屏唯一气泡）。origin 记录（子代理 relay / settled）用左侧发丝线，禁止冒充用户气泡。
- **轮次节奏**：用户消息与被它触发的助手消息构成一组（组内 `--spacing-3` 紧凑）；助手结束到下一轮用户之间用 `--spacing-6` 拉开。禁止让消息容器用单一 `gap` 等距铺开所有元素。
- **内容列**：消息流与输入区共用 `--size-content-chat` 居中；助手正文（Markdown）限制 `76ch` 保证行长，工具 / 子代理折叠块可用满内容列，用户气泡上限 `56ch` 且不超过容器 80%，窄容器退化为 100%。
- **等待与流式**：等待提示、实时流、历史助手消息使用同一文档流骨架（不得单独渲染带头像的等待气泡）；三点脉冲与停滞计时可保留。
- **工具 / 子代理**：摘要常显、详情折叠、展开限高滚动；摘要行高度、图标、状态位置跨组件对齐。子代理运行事实只允许出现在「顶部汇总条（可定位）+ 派发点内联卡」两处，禁止在消息流末尾再追加一组活动卡。
- **消息操作区**：复制 / 引用 / 重试图标化并右对齐，保留 `aria-label` 与 `title`；桌面 hover / focus 时显示，`hover: none` 设备常显。左侧留给用量等机器读数；无读数时操作区仍右对齐，不得左漂。

### 9.9 输入区容器与运行态

- **固定顺序**：同一容器内自上而下 = 队列（有待处理输入时）→ 任务状态卡 / 人工介入档位 → 输入卡片。三者左右边缘严格对齐（同内容列），不再各自用外边距定位。
- **任务状态卡**：一条可展开的卡，主行 = 进度 `done/total` + 当前步骤 + 执行状态 + 展开键；辅行 = 本轮消耗（云端积分靠右为唯一强调读数，本地 token / 缓存弱化）；展开区 = 结构化步骤。无计划时不渲染空进度元素；无任何内容时不渲染整卡。
- **两个运行态**：主回合运行（引擎当前 turn）与任务级运行（含子代理）是不同事实。输入框、头部状态点与任务状态卡用**任务级**；插话资格、停滞检测与断线判定只用**主回合**。停止必须覆盖仍在运行的主会话与子代理。
- **工具行**：左侧 controls 可收缩省略（模型 / 档位文本截断），右侧 trailing（`+`、权限、停止、发送）不可溢出；窄容器允许工具行换行，停止与发送始终可见。运行态用静态交互色描边表达，呼吸动效只留给停止按钮。

---
---

# 第二部 · 皮肤目录

## 十、内置皮肤（taste-skill 发牌生成，v1.1 单档）

| id | 名称 | 档 | 来源调色板 | bg / surface / ink / accent | 圆角 |
|---|---|---|---|---|---|
| `soot-lime`（**默认**） | 煤黑青柠 · 暗 | 暗 | `soot-pale-lime` | #0f0f0f / #1a1a1a / #ffffff / **#dafa9c** | sharp |
| `graphite-orange` | 石墨信号橙 · 暗 | 暗 | `graphite-safety-orange` | #18191b / #222427 / #eff0f1 / #ff4a1f | soft |
| `teal-paper` | 纸上青 · 亮 | 亮 | `teal-on-paper` | #f7f9f8 / #ebf0ee / #06525c / #06525c | round |

### 10.1 默认皮肤「煤黑青柠」的签名

- **一抹荧光青柠**：暗色底上青柠就是唯一交互色（主按钮、选中、焦点、链接），界面 90% 是黑白灰，颜色只留给青柠——taste-skill「90–95% 中性 + 一个强调色」纪律。
- **纯黑白骨架**：底与文字几乎无彩度，利落、工具感。
- **Geist / Geist Mono**：自托管可变字重（latin + latin-ext，≈84KB，OFL），中文回落 PingFang SC / 微软雅黑。字重只用 400/500（标题可 600）。
- **利落圆角**（sharp：3/4/6/8/10/14px）：工具感、精确。
- 卡片实体表面 + 1px 描边阴影环；hover 抬起 2px 且描边加深，不做光晕。

另两套：石墨信号橙（暗）工业硬朗；纸上青（亮）冷白纸面、深青一色写满字/形/按钮。

### 10.2 已退役（v1.0 删除，勿再引用）

新东方极简（黛青/朱砂/宣纸纹理/思源宋体 Display 子集/brush-reveal·ink-ripple 签名动效/`--hue`·`--chroma`·`--hue-ink` 换肤公式）与漫画风（comic）两个风格包；`data-style` 属性；`@ai00-x/design-system/packs`、`/packs-meta` 出口；web-ui `presets/dark-theme.ts`、`light-theme.ts`、`STYLE_PACK_OWNED_VARS` inline 注入。v0.23 全文备份见修订记录 v1.0 行。

## 十一、修订记录

| 版本 | 日期 | 变更内容 |
|------|------|----------|
| v0.1 | 2026-08-23 | 初稿：设计哲学、四签名、token 命名规则（1:1 直出）、基础维度、组件规则、门面规则、可访问性、接入 checklist |
| v0.2 | 2026-08-23 | 新增 2.5「品牌之印」：主 LOGO 扣「灵」字，朱砂印章形（灵印），含文化依据（甲骨文霝+示/楚简上雨下心/简体彐+火）、主形态规格、四变体体系、使用纪律；6.2 官方 mark 由盾形改为灵印；2.1/6.3 同步更新朱砂纪律与品牌组合规则 |
| v0.3 | 2026-08-23 | 对比度实测修订（Step 3 token 层落地时）：① 朱砂上文字改走 `--color-brand-seal-foreground`（暗=暖深墨 6.67 / 亮=纸白 5.7；原纸白字在暗色朱砂上仅 2.63）② 亮色朱砂 0.55→0.45（原对宣纸仅 1.58）③ 主按钮文字改纸白字 5.69（原深墨字 3.08 不达标）④ 暗色 text.muted 0.62→0.64（L3 上达 3:1）⑤ 7.2 记录全套实测数据；黛青作正文链接用 300/400（暗）/600（亮）档 |
| v0.4 | 2026-08-23 | 全量落地修订（Step 4–11 实施后）：① 静态消费方的 sRGB 近似值定版：黛青 暗#2f8bd4/亮#1f6fb8、朱砂 暗#bd4a33/亮#a03d28、深墨#16171c、宣纸#f4f1e8（antd 适配层与静态 HTML 用；原因：antd 调色板运算无法消费 OKLCH 公式）② shadcn 存量类名经 tw-theme 语义映射兼容（--color-primary→accent-500 等 17 项；--color-accent 语义冲突以黛青优先）③ 迁移期兼容层允许：消费方 CSS 中旧名→新 token 引用（随存量清理删除）④ 灵印 stroke 版几何字定版（彐=E 骨架+火=两点人字，strokeWidth 2.1，四变体共享同 path）⑤ web-ui 运行时主题（OKLCH 三变量+ThemeService 7 预设）与包 token 同名共存，后加载者胜出 |
| v0.5 | 2026-08-23 | 组件库双出口架构定版：`./react`（ds 系 Radix+CVA）与 `./web`（web-ui API 系，27 组件物理搬迁，props 原样）并存，BEM SCSS 随迁并 token 化（编译期 $ 变量全转运行时 var()）。包基础设施新增：`lib/labels.ts`（文案注入：label(key,fallback)+setComponentLabels 动态 getter，包不依赖消费方 i18n）、`lib/portal.ts`（portal 容器注入+body 兜底）。web-ui 本地仅保留 5 个重耦合组件（Markdown/CodeEditor/FlowChatCards/ConfigPage/WindowControls），其余经 re-export 零改动消费。web 系硬编码 rgba/hex 渐进 token 化中 |
| v0.6 | 2026-08-23 | 深度清理一步到位：① 删除零引用组件（web 系 6：Avatar/Empty/FilterPill/StreamText/TextStrokeEffect/CubeLogo；ds 系 8：dialog/select/checkbox/switch/tooltip/tabs/menu/display）+ 10 个 Radix 依赖——`./react` 收敛为精简系（BrandMark/Button/Card/Input/ContextMenu），富组件统一 `./web`，同质重复归零 ② **组件层硬编码 rgba/hex 清零**（在线残留 12 处全转 token；旧蓝→黛青阶、阴影→token 刻度）③ 新增语义 token：`color.accent.foreground`（黛青底文字，明暗双档）、`color.feedback.star`（评分装饰金 暗亮双档）④ preview registry 断路径修复。组件层色值 100% 运行时 var()，换肤全量即时生效 |
| v0.7 | 2026-08-23 | 预设主题收敛：仅墨（暗）/纸（亮）+ 跟随系统三态；裁撤 slate/midnight/墨韵/墨夜/赛博 五套多风格预设（含 LEGACY_BUILTIN_THEME_FALLBACK 平滑迁移）。连带修复：包组件样式入口引入（components.css 此前无任何入口加载）、`hueFromAccentColor` HSL→OKLCH 色相反推（两空间差 36° 造成整体色相漂移）、包 tokens 亮色档选择器对齐运行时 `data-theme-type`、global.scss 亮色 accent 阶对齐宣纸梯度 |
| v0.8 | 2026-08-23 | **灵印字形重构**：简体「灵」（彐+火）→ 古文「靈」直构「**水墨 X + 挖空白眼**」——毛笔笔触 X（填充路径，中段≈30% 宽、笔尖收锋；巫/ai00-x 之X）为底座，两枚胶囊大眼（雨/ai00 之00）**从 X 上挖空**（负形透底）骑跨上臂；一字三读（靈/00X/有灵之脸，黑X白眼与桌面宠物熊猫同源）。**朱砂印改镂空**：只描朱砂边框（≈7%）、印心透底——红是印的边界而非填充（用户定案）；默认 ink 无框（X=currentColor），inverse=深墨框白X。详见 5.2「字形直构」 |
| v0.9 | 2026-08-23 | **灵印定案（用户主导多轮迭代）**：v0.8 水墨 X 被否（"不像水墨"）→ 用户提出以 CubeLoading 圆脸动画为起点。最终字形：**镂空圆脸擦 X，四角冒头**——几何粗笔 X（笔宽≈17%，巫/X）中段被环内 mask 擦除只余四角；镂空圆环（r≈35%、环宽≈7%，口）印心透底；实心双眼与环同色（雨/00）。**单色印，无框无底**（v0.8 的朱砂框废除）：变体=变色（ink=currentColor / seal=朱砂整字 / inverse=宣纸白 / line=muted）。**新增灵韵态 `animated`**：圆环呼吸+双眼眨眼（复用 CubeLoading 动画语言，X 静止为骨），仅限 loading/启动场景——LOGO 与产品 loading 动画同源同形，品牌资产二合一 |
| v0.10 | 2026-08-23 | **油烟墨暗色重制 + 宣纸纹理实修（Step14，用户驱动）**：① 暗色墨阶 hue 250→**75 油烟墨暖调**（旧值蓝灰既视感、与黛青 15° 同族发闷）——明暗两档同暖底（宣纸 90/油烟墨 75），黛青 235° 成 160° 冷暖互补；② **--hue-ink 解耦**：墨阶/文字/高亮挂新变量（回退 75），换肤滑杆从此只旋转黛青（规范语义兑现：hue 微调=黛青个人偏好）；③ **修复 10 倍饱和度错位**：global.scss `--chroma-surface: 0.12` vs 包公式标定 0.012——旧暗色实为 oklch C≈0.07 的饱和蓝紫（"发蓝发闷"元凶），统一 0.012；④ 墨阶宽阶梯（级差 0.04→0.04–0.06，研究：暗色细微差异塌缩）；⑤ base 首版 0.11 被用户评"太黑不高级"→**0.16 暖墨区间**（Material 近黑共识），文字 primary 0.95→0.92 减晕光；⑥ **宣纸纹理三处 shorthand 覆盖修复**（global.scss/AppLayout.scss/preview.css 的 `background:` 重置了 background-image——纹理从未生效过）+ 透明度上调 0.035/0.055→**0.06/0.09**（原值肉眼不可见）+ html/body 双层兜底；⑦ 静态消费方 sRGB 同步（antd inkBase #1a1814 / relay #1A1814 / favicon INK / 4 个 HTML 预绘制 #050403·#f4f1e8） |
| v0.12 | 2026-08-23 | **松烟墨暗色定案（Step14 迭代）**：用户对比后改冷青方向——油烟墨（hue 75）→**松烟墨 hue 240**（与黛青 235° 同族一体：墨是青的沉睡态）；base L 0.16→**0.27 ≈ #242729** 高级深灰档（对标 Notion #252525/Discord #313338 量级，兼顾墨色质感与暗色可读性），五级墨阶整体上移（sunken 0.31/card 0.35/overlay 0.40/modal 0.45）；明暗两档形成暖宣纸（90）↔冷松烟（240）对比；静态消费方 sRGB 全量同步。详见 Step14 实施记录第六节 |
| v0.13 | 2026-08-23 | **组件库扩展（Step15，本计划）**：新增「组件总目录」——交互原语 11 个（DropdownMenu/Popover/Tooltip-react/Toast/Progress/Skeleton/ScrollArea/Separator/Avatar/Empty/AlertDialog）+ 数据展示 4 个（Table/Tree/Drawer/Pagination），全部 ds 系模式双出口；**业务侧禁止手写下拉/弹出菜单**新纪律入规 |
| v0.14 | 2026-08-24 | **规范管辖扩展到桌面插件**：接入 Checklist 新增插件条款——module 承载直接消费宿主 token、iframe 承载自建与宿主同名两档变量表（沙箱隔离无法继承） |
| v0.15 | 2026-08-25 | **浮层圆角收紧（用户定案）**：弹窗/浮窗禁用大圆角——`radius.2xl`(20px) 废弃，浮层弹窗统一 `radius.lg`(12px) 档；内部容器 6–8px 递减；药丸形仅限小尺寸元素（大表面禁 pill）；DynamicIsland compact 胶囊为唯一例外（产品签名形态），展开态改走 lg。实施：todo 面板/专注胶囊/AI 卡/岛展开态全量迁移 |
| v0.16 | 2026-10-06 | **风格包机制（可插拔风格体系）**：① 新增「风格包机制」章——两轴正交（`data-theme-type` × `data-style`）、风格包契约（对比度/交互三态/focus ring 不可移除/纹理克制/色值只许出现在风格包内/只可覆盖既有 token）、默认风格特权、`--style-*` 形态变量契约、目录结构与双通道构建、新增风格包 SOP；② 签名色节放开"不做多风格"（改为：默认风格 = 新东方极简，四签名是默认风格的签名；其他风格不受其约束但须守契约）；③ token 尺度节新增"形态差异走 `--style-*`"；④ 门面节补门面 vs 风格包规则（应用内门面跟随全局风格；官网/Relay/server-web 固定默认风格）；⑤ checklist 第 3/4 项加"默认风格下"限定、第 11 项扩为全风格组合、新增第 13 项；⑥ 首个非默认风格包 = 漫画风（`comic`） |
| v0.17 | 2026-11-09 | **新增「工作台流程 UI」章**：把「计划→执行→审核」定为跨工作台统一流程表达；规定状态→阶段映射的唯一来源（`stageOf()`）、三种形态（流程条 / 迷你点 / 审核面板）、视觉规则（交互色唯一、失败只染执行段、完成态不庆祝）、审核面板纪律（仅 `awaiting` 出现、三块内容、通过/退回两个动作） |
| v0.18 | 2026-11-09 | 工作台流程补「进度模块」：参考 ZCode 进度卡，定为 Agent 必备件——数据源唯一（计划步骤 checklist）、三态一行一条（完成/进行中/待办）、头部 `已完成/总数` 紧凑徽标、无计划时禁止编造百分比、抽屉第一块恒为进度 |
| v0.19 | 2026-11-09 | 工作台流程补「三栏与标签框架」：工作台统一为「左列表 / 中间多标签 / 右常驻对话」；首页标签不可关闭（任务与项目=计划页，插件=插件页）；文件预览标签可关闭、按路径去重；插件宿主切标签只隐藏不卸载 |
| v0.20 | 2026-11-11 | **总则+分册结构重排（用户定案：规范须覆盖多风格并为未来扩展留位）**：① 文档由「新东方极简专属」改版为**第一部总则（跨风格硬规则）+ 第二部风格分册（每风格一章）**；文件改名《前端视觉设计规范.md》（原《前端视觉设计规范-新东方极简.md》），全仓引用同步；② 原风格包机制章前移为总则第一章（机制是体系元规则，先于具体风格）；③ **漫画风规则从实施记录回填为分册二**（哲学/签名七件/色板/形态/组件形态/实测/六条坑）；④ 总则 1.6 SOP 补「新增风格包必须新增分册一章」及分册固定模板——第 3 套风格照章办事；⑤ 形态变量表按实施实况收敛为**两项**（`--style-stroke-width`/`--style-focus-ring`；圆角/阴影/字体/描边色由既有 token 承载，包直接覆盖）；⑥ 分册一 10.6 墨阶表**修正为 v0.12 松烟墨实际值**（原表滞留 v0.10 油烟墨 hue 75 / base 0.16，与 token 源不符），黛青暗档 500 基准 0.72→0.70 对齐 `semantic.dark.json`；⑦ 旧可访问性节纸纹上限 0.055 与签名纹理节 0.06/0.09 矛盾，统一为分册实测值（总则 7.5）；⑧ 总则组件/工作台规则中「黛青」泛化为「交互色（accent）」（分册可换色），签名组件形态（主按钮/卡片/空状态/门面美学/墨阶/阴影配方）下沉分册一；⑨ 移除失效的 `plugins/AGENT_GUIDE.md` 引用（文件已不存在，插件约束条款本身保留） |
| v0.21 | 2026-11-11 | **分册二漫画风全量化**：11.3 色板由摘要扩为全量 token 值表（表面 9/文字 4/珊瑚与亮珊瑚全阶 50–800+foreground/印章 3/语义色 solid·bg·border/元素底色 6 档/描边族/卡片 7 态/输入 4 态/滚动条/badge/star/alias 基名段，明暗两档齐备，与 `styles/comic/tokens.json` 一一对应）；11.5 组件形态由九条要点扩为**九组定义表**（作用对象类名 + 具体值：位移像素、投影档、描边宽度、圆角档、padding、字号、旋转角、气泡尾巴几何参数），reduce 退化与续行规则入规；同步修正 comic 包文件头注释中的旧章节引用（第九节→总则第一章/1.4/1.5） |
| v0.22 | 2026-11-20 | **DSH 对话统一与工作台输入区收敛**（spec `unify-dsh-chat-workbench-ux`）：① 新增 9.8「DSH 对话消息流」——三种容器共用「助手文档流 + 用户唯一短气泡」，轮次感间距（组内紧凑/轮次间拉开）、共享内容列 `--size-content-chat`、等待态同骨架、子代理运行事实只留顶部汇总+派发卡、消息操作图标化右对齐且触屏常显；② 新增 9.9「输入区容器与运行态」——固定顺序 Queue → 任务状态卡/介入档位 → 输入框，主回合运行与任务级运行分离（插话只听主回合、停止覆盖子代理），工具行窄栏不溢出；③ 9.5 进度呈现改为「抽屉完整列表 + 输入框上方任务状态卡」，取消头部可点击徽标；④ 9.7 明确快速问答无中央区/无首页标签，并新增「计划详情不设侧边抽屉」；⑤ 新增 token `size.content.chat` = 880px（原工作台 880px 字面量收口） |
| v0.23 | 2026-11-20 | **工作台计划页为主**（决策档案 `2026-11-20-工作台计划页为主.md`）：① 9.6 改为「提问在输入框；计划批准与最终验收在计划卡；同一时刻只有一个推进按钮」，保留「主操作不兼任发送」「留痕在消息流」，新增「改计划即重新待批」；② 9.2 七个平行计划视图收敛为「一张计划卡 `WorkbenchPlanCard` + 一个紧凑状态条」，状态词汇统一为三阶段 +「需要你」，看板三列 + 完成；③ 9.4 验收区移入计划卡，全工作台唯一验收入口，「通过」受验收项勾选门控；④ 9.5 完整进度列表即计划卡步骤列表 |
| **v1.0** | 2026-11-22 | **皮肤体系取代风格包（用户定案：老体系全删，默认风格时尚/个性/大气、可被记住，用户可自制皮肤；用 taste-skill 管理）**：① 第一章改为「皮肤体系」——皮肤 = 种子 → 派生，`.ai00skin.json` schema（暗/亮两档必填）、对比度契约（7/4.5/4.5/4.5/4.5/4.5，状态色 3）、唯一生效路径（属性 + css/skins.css + 唯一 `<style id=ai00-skin>`，**禁 inline 变量**）、内置皮肤一律 taste-skill 发牌（`skin-from-taste.mjs`）、用户皮肤编辑器、taste-skill 微动效层；② 第二部由「风格分册」改为「皮肤目录」：默认「煤黑青柠」soot-lime + 石墨信号橙 + 纸上青；③ 删除新东方极简（黛青/朱砂/宣纸/思源宋体 Display/签名动效）与漫画风两个分册及其全部规则；灵印字形保留、印色改走 `--color-brand-glyph`；④ v0.23 全文存档：`参考/历史/前端视觉设计规范-v0.23-新东方与漫画风.md` |
| **v1.1** | 2026-11-22 | **表面层亮度单调性入规（用户驱动：工作台各级菜单颜色区分不清）**：① §3.1 新增硬规则——L0→L5 表面色 OKLab 明度必须单调递增、相邻 ΔL ≥ 0.012、禁止撞色/倒挂，由 `checkSkin()` 构建时 error 阻断；② 查明 taste 暗色主体调色板黑白反档的亮色档只保文字对比度、不设计表面梯度，致三个内置皮肤亮色档全部 3 处倒挂、相邻差仅 0.001–0.009；③ `core.js skinVars` 亮色档框架色专门取值（`deep` 从 `surface` 下压 0.03、`scene` 按 bg20/surface80 混），暗色档逐字节不变、不手改种子 JSON；④ 组件层修正工作台菜单 token 错配（`shell` vs `sunken` 同色、标签条与画布同 base、浮层 modal 统一 overlay）。实施记录 `参考/工作台菜单表面层级配色修复-实施记录.md` |
| **v1.2** | 2026-11-29 | **皮肤单档化（用户定案：一个主题只有一种明暗，不要明暗两档切换）**：① schema 升 format 2——皮肤自带 `mode: dark|light` + 单份 `seeds`，取消 `modes.dark/light` 双档与「跟随系统」明暗选择；② 内置皮肤固定为 煤黑青柠·暗 / 石墨信号橙·暗 / 纸上青·亮；③ `data-theme`/`data-theme-type` 由皮肤 mode 派生，`themes.current` 仅作兼容镜像供 Rust 首帧背景；④ 首帧引导脚本改读 `ai00-x:skin` + `ai00-x:skin-mode`（旧键回退）；⑤ 用户皮肤 format 1 在加载/导入时按当前生效档自动升级。决策：`参考/决策档案/2026-11-29-皮肤单档化.md` |
