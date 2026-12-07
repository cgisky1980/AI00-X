import type { EyeExpression } from '../components/activities/IslandEyes'

export type Limb = 'left' | 'right' | 'leftFoot' | 'rightFoot'
export type Hand = 'palm' | 'fist' | 'point' | 'pinch' | 'peace' | 'thumb'
export type Prop = 'flower' | 'bouquet' | 'heart' | 'star' | 'note' | 'lens' | 'gift' | 'flag' | 'umbrella' | 'bubble' | 'hat' | 'check' | 'block' | 'clock' | 'cloth' | 'cup' | 'book' | 'guitar' | 'drum' | 'mic' | 'cake' | 'confetti' | 'snow' | 'lantern' | 'moon' | 'sprout' | 'box'
export type Reach = readonly [Limb, number, number, Hand?, number?]
export interface Pose {
  limbs: readonly Reach[]
  prop?: Prop
  hand?: 'left' | 'right'
  lift?: number
}
export interface IslandGesture {
  id: string
  name: string
  frames: readonly Pose[]
  duration: number
  eyes: EyeExpression
}

const l = (x: number, y: number, hand: Hand = 'palm', bend = 0): Reach => ['left', x, y, hand, bend]
const r = (x: number, y: number, hand: Hand = 'palm', bend = 0): Reach => ['right', x, y, hand, bend]
const lf = (x: number, y: number): Reach => ['leftFoot', x, y]
const rf = (x: number, y: number): Reach => ['rightFoot', x, y]
const p = (...limbs: Reach[]): Pose => ({ limbs })
const withProp = (prop: Prop, hand: 'left' | 'right', lift: number, ...limbs: Reach[]): Pose => ({ limbs, prop, hand, lift })
const pair = (x: number, y: number, hand?: Hand) => [l(x, y, hand), r(-x, y, hand)] as const
const beat = (a: Pose, b: Pose) => [a, b, a, b]
function gesture(id: string, name: string, eyes: EyeExpression, motionTime: number, ...frames: Pose[]): IslandGesture {
  const hasProp = frames.some(frame => frame.prop)
  const holdTime = hasProp ? 800 : 400
  const duration = Math.max(motionTime, (frames.length + 1) * 240) + holdTime
  return { id, name, eyes, duration, frames }
}

// Coordinates are offsets from each limb root, in CSS pixels. Positive x is screen-right.
export const islandGestures = [
  gesture('001', '挥手', 'happy', 1550,
    p(l(-8, 6, 'fist'), rf(5, 7)),
    p(l(-17, -27, 'palm', -9), rf(9, 3)), p(l(-36, -20, 'palm', -4), lf(-8, 16)),
    p(l(-15, -30, 'palm', -10)), p(l(-29, -21, 'palm', -4)), p(l(-12, -9))),
  gesture('002', '低位招呼', 'content', 900, ...beat(p(r(17, 8)), p(r(30, 5)))),
  gesture('003', '双手打招呼', 'excited', 1200, p(l(-21, -25)), p(...pair(-22, -24)), p(r(21, -26))),
  gesture('004', '邀请靠近', 'curious', 1000, ...beat(p(l(-32, -7, 'palm', 9)), p(l(-15, -14, 'point', -7)))),
  gesture('005', '双手比心', 'love', 1500, p(...pair(-18, -10)), withProp('heart', 'left', 8, ...pair(45, -15, 'pinch')), withProp('heart', 'left', 8, ...pair(45, -15, 'pinch')), p(...pair(21, -8))),
  gesture('006', '单手指尖心', 'shy', 1100, p(l(-12, -17, 'pinch')), withProp('heart', 'left', 12, l(-25, -24, 'pinch'))),
  gesture('007', '抱抱', 'love', 1400, p(...pair(-30, -13)), p(...pair(48, -6, 'palm')), p(...pair(42, -4, 'fist'))),
  gesture('008', '再见', 'content', 1400, p(r(33, -27)), p(r(18, -27)), p(r(28, -14))),
  gesture('009', '礼貌鞠躬', 'content', 950, p(...pair(10, 8)), p(...pair(16, 20), lf(6, 6), rf(-6, 6))),
  gesture('010', '击掌', 'excited', 750, p(l(-12, -11)), p(l(-32, -28)), p(l(-23, -19))),
  gesture('011', '托腮听', 'focused', 950, p(l(23, -18, 'fist', 18)), p(l(26, -21, 'fist', 18))),
  gesture('012', '手搭耳侧', 'curious', 900, p(r(-6, -30, 'palm', -16)), p(r(-10, -33, 'palm', -16))),
  gesture('013', '摊掌说明', 'content', 1000, p(l(-22, -5)), p(l(-26, -18, 'palm', 8)), p(l(-21, -12))),
  gesture('014', '并列比较', 'thinking', 1200, ...beat(p(l(-26, -20), r(25, 3)), p(l(-25, 3), r(26, -20)))),
  gesture('015', '数第一点', 'focused', 850, p(r(17, -27, 'point')), p(r(17, -27, 'point'))),
  gesture('016', '数第二点', 'focused', 900, p(r(12, -18, 'peace')), p(r(24, -29, 'peace'))),
  gesture('017', '捏出一点点', 'curious', 850, p(l(-20, -18, 'pinch')), p(l(-15, -18, 'pinch'))),
  gesture('018', '比划很大', 'excited', 1100, p(...pair(17, -6)), p(...pair(-48, -11))),
  gesture('019', '划范围', 'focused', 1200, p(l(-32, -7, 'point')), p(l(-4, -15, 'point')), p(l(40, -11, 'point'))),
  gesture('020', '总结收手', 'content', 950, p(...pair(-31, -10)), p(...pair(22, -3, 'fist'))),
  gesture('021', '摸下巴', 'thinking', 1100, p(l(26, -12, 'fist', 16)), p(l(30, -17, 'pinch', 14))),
  gesture('022', '探头看', 'curious', 1200, p(r(-5, -19, 'fist')), p(r(-13, -31, 'fist'), l(-22, -12))),
  gesture('023', '左右找', 'suspicious', 1350, p(l(6, -23), r(18, 4)), p(...pair(-17, 1)), p(l(-18, 4), r(-6, -23))),
  gesture('024', '仰头想', 'thinking', 1000, p(l(15, 0, 'fist'), r(-17, -6, 'fist')), p(r(-21, -16, 'fist'))),
  gesture('025', '恍然大悟', 'surprised', 800, p(r(12, 2, 'fist')), p(r(24, -32, 'point'))),
  gesture('026', '掰手指数', 'focused', 1500, p(l(36, -12), r(-34, -13, 'point')), p(l(36, -12), r(-40, -3, 'point')), p(l(36, -12), r(-36, -17, 'point'))),
  gesture('027', '衡量', 'thinking', 1300, ...beat(p(l(-23, -21), r(26, 10)), p(l(-23, 10), r(26, -21)))),
  gesture('028', '绕圈推演', 'thinking', 1400, p(l(-16, -23, 'point')), p(l(-32, -9, 'point')), p(l(-16, 5, 'point')), p(l(-5, -9, 'point')), p(l(-16, -23, 'point'))),
  gesture('029', '翻便笺', 'focused', 1500, withProp('note', 'left', 9, l(37, -6), r(-29, 0)), withProp('note', 'left', 14, l(37, -6), r(-40, -22, 'pinch'))),
  gesture('030', '举放大镜', 'curious', 1550, withProp('lens', 'left', 12, l(-13, -4, 'fist')), withProp('lens', 'left', 16, l(35, -33, 'fist', 14)), withProp('lens', 'left', 16, l(20, -27, 'fist'))),
  gesture('031', '双拳庆祝', 'joy', 950, p(...pair(-9, 14, 'fist')), p(...pair(-24, -30, 'fist')), p(...pair(-21, -20, 'fist'))),
  gesture('032', '鼓掌', 'happy', 1150, ...beat(p(...pair(28, -10)), p(...pair(47, -10)))),
  gesture('033', '竖拇指', 'happy', 950, p(r(17, -17, 'fist')), p(r(24, -22, 'thumb'))),
  gesture('034', '敬礼', 'focused', 950, p(r(-14, -32, 'point')), p(r(20, -32, 'point'))),
  gesture('035', '小惊讶', 'surprised', 720, p(...pair(-27, -13)), p(...pair(-19, -10))),
  gesture('036', '挠头道歉', 'guilty', 1350, ...beat(p(l(16, -36, 'pinch', -18)), p(l(25, -32, 'pinch', -16)))),
  gesture('037', '轻叹', 'sad', 1250, p(...pair(-14, 0)), p(...pair(-4, 24))),
  gesture('038', '害羞', 'shy', 1350, p(...pair(33, -26)), p(...pair(46, -26)), p(l(36, -18), r(-46, -19))),
  gesture('039', '鼓劲', 'excited', 900, p(l(-8, 16, 'fist')), p(l(-28, -32, 'fist'))),
  gesture('040', '松一口气', 'relieved', 1000, p(...pair(15, -13, 'fist')), p(...pair(-23, 10))),
  gesture('041', '单脚点地', 'content', 760, p(lf(-6, 1)), p(lf(-10, 18))),
  gesture('042', '换重心', 'sly', 950, p(lf(-7, 5), rf(14, 19)), p(lf(-14, 19), rf(7, 6))),
  gesture('043', '踮脚', 'curious', 970, p(lf(-4, 25), rf(4, 25)), p(lf(-9, 22), rf(9, 22))),
  gesture('044', '原地踏步', 'happy', 1300, ...beat(p(lf(-8, 3), rf(7, 18), l(-13, 2)), p(lf(-7, 18), rf(8, 3), r(13, 2)))),
  gesture('045', '小跳', 'joy', 1300, p(lf(-4, 3), rf(4, 3), ...pair(4, 2)), p(lf(-10, 31), rf(8, 21), ...pair(-18, -18)), p(lf(-6, 16), rf(12, 27)), p(lf(-8, 8), rf(8, 8))),
  gesture('046', '左右侧滑', 'excited', 1300, p(lf(-21, 14), rf(-7, 11), ...pair(-23, 0)), p(lf(7, 11), rf(21, 14), ...pair(-25, -4))),
  gesture('047', '站定急停', 'surprised', 660, p(lf(-21, 15), rf(8, 11), ...pair(-27, -9)), p(lf(-13, 15), rf(4, 14))),
  gesture('048', '单脚平衡', 'focused', 1250, p(lf(-6, 23), rf(20, 3), ...pair(-33, -4)), p(lf(-3, 22), rf(24, 5), ...pair(-28, -6))),
  gesture('049', '踢腿', 'sly', 850, p(rf(1, 8)), p(rf(30, 5), l(-19, -5)), p(rf(13, 12))),
  gesture('050', '弯腰捡东西', 'focused', 1350, p(lf(-13, 11), rf(13, 11), l(-13, 37, 'pinch', 12)), p(l(-21, -5, 'pinch'))),
  gesture('051', '手中变出一朵花', 'love', 2250,
    p(l(9, 10, 'fist', 12), lf(-3, 5)), p(l(16, 4, 'pinch', 10)),
    withProp('flower', 'left', 5, l(12, -7, 'pinch', 12)),
    withProp('flower', 'left', 19, l(-43, -17, 'palm', 16), lf(-11, 18), rf(7, 6)),
    withProp('flower', 'left', 15, l(-32, -13, 'palm', 10)),
    withProp('flower', 'left', 6, l(-11, 4, 'pinch')), p(l(5, 8, 'fist'))),
  gesture('052', '献花束', 'happy', 1900, p(...pair(25, 3)), withProp('bouquet', 'left', 16, ...pair(44, -10)), withProp('bouquet', 'left', 23, ...pair(46, -22))),
  gesture('053', '捧出小爱心', 'love', 1850, p(...pair(46, -6, 'fist')), withProp('heart', 'left', 16, ...pair(40, -10)), withProp('heart', 'left', 22, ...pair(40, -13)), p(...pair(46, -6, 'fist'))),
  gesture('054', '抛接星星', 'excited', 2150, withProp('star', 'left', 10, l(28, 0)), withProp('star', 'left', 48, l(45, -9), r(-38, -3)), withProp('star', 'right', 35, l(18, -12), r(-45, -10)), withProp('star', 'right', 7, r(-34, -2, 'fist'))),
  gesture('055', '拆礼盒', 'surprised', 1700, withProp('gift', 'left', 9, l(41, 0), r(-30, 4)), withProp('gift', 'left', 10, l(41, -4), r(-44, -27, 'pinch')), withProp('star', 'left', 26, l(41, -4), r(-39, -25))),
  gesture('056', '送便笺', 'content', 1450, withProp('note', 'left', 13, l(16, -4, 'pinch')), withProp('note', 'left', 13, l(-39, -11, 'pinch'))),
  gesture('057', '拉小旗', 'excited', 1550, withProp('flag', 'left', 10, ...pair(41, -6, 'fist')), withProp('flag', 'left', 18, ...pair(21, -17, 'fist')), withProp('flag', 'left', 8, ...pair(39, -8, 'fist'))),
  gesture('058', '撑小伞', 'content', 1750, withProp('umbrella', 'left', 4, l(-19, 2, 'fist')), withProp('umbrella', 'left', 19, l(-24, -27, 'fist')), withProp('umbrella', 'left', 19, l(-24, -22, 'fist'))),
  gesture('059', '吹泡泡', 'happy', 1600, withProp('bubble', 'left', 5, l(20, -13, 'pinch')), withProp('bubble', 'left', 19, l(5, -12, 'pinch')), withProp('bubble', 'left', 37, l(-10, -19))),
  gesture('060', '变魔术帽', 'sly', 1950, withProp('hat', 'left', 8, l(-15, 5, 'fist')), withProp('hat', 'left', 15, l(-27, -8)), withProp('star', 'left', 27, l(-25, -12))),
  gesture('061', '打勾确认', 'happy', 950, p(l(-19, -7, 'point')), p(l(-13, 2, 'point')), withProp('check', 'left', 13, l(-28, -17, 'point'))),
  gesture('062', '接到请求', 'focused', 1250, withProp('note', 'left', 30, l(-28, -7)), withProp('note', 'left', 8, l(-24, -3)), withProp('note', 'left', 9, l(17, 2, 'fist'))),
  gesture('063', '等你确认', 'pleading', 1100, p(r(16, 5, 'point')), withProp('check', 'right', 13, r(23, -14, 'point'))),
  gesture('064', '请稍候', 'content', 740, p(l(-15, -14)), p(l(-20, -24))),
  gesture('065', '指向结果', 'focused', 900, p(r(15, -4, 'point')), p(r(33, -4, 'point'))),
  gesture('066', '需要补充', 'confused', 1000, p(...pair(-22, 5)), p(l(-24, -12), r(17, 4))),
  gesture('067', '暂时卡住', 'worried', 1200, withProp('block', 'left', 8, l(-26, -4)), withProp('block', 'left', 6, l(-16, 2)), withProp('block', 'left', 8, l(-24, -3))),
  gesture('068', '重试', 'focused', 1150, p(r(15, -22, 'point')), p(r(29, -11, 'point')), p(r(16, 1, 'point')), p(r(5, -13, 'point')), p(r(15, -22, 'point'))),
  gesture('069', '主动停止', 'focused', 700, p(...pair(-17, -18)), p(...pair(-17, 8))),
  gesture('070', '汇报结束', 'relieved', 1150, withProp('book', 'left', 11, l(39, -9), r(-38, -5)), withProp('book', 'left', 9, l(33, 4, 'fist'), r(-27, 8))),
  gesture('071', '轻轻伸懒腰', 'relieved', 1400, p(...pair(-27, -23), lf(-9, 22), rf(9, 22)), p(...pair(-38, -30), lf(-12, 24), rf(12, 24)), p(...pair(-22, -9))),
  gesture('072', '打哈欠', 'sleepy', 1400, p(l(24, -21), r(13, 14)), p(l(36, -19, 'fist'))),
  gesture('073', '困了点头', 'sleep', 1450, p(...pair(-6, 18), lf(-9, 8), rf(9, 9)), p(...pair(-11, 9))),
  gesture('074', '擦擦手', 'content', 1100, ...beat(p(l(45, -8), r(-39, -6)), p(l(38, -5), r(-46, -9)))),
  gesture('075', '理理衣角', 'content', 1200, p(l(12, -12, 'pinch')), p(l(16, 11, 'pinch')), p(l(12, 27, 'pinch'))),
  gesture('076', '擦玻璃', 'focused', 1450, withProp('cloth', 'left', 3, l(17, -34)), withProp('cloth', 'left', 3, l(36, -22)), withProp('cloth', 'left', 3, l(21, -9)), withProp('cloth', 'left', 3, l(7, -21))),
  gesture('077', '喝一口水', 'content', 1600, withProp('cup', 'left', 8, l(-13, 1, 'fist')), withProp('cup', 'left', 11, l(27, -24, 'fist')), withProp('cup', 'left', 8, l(-10, 2, 'fist'))),
  gesture('078', '翻书待机', 'focused', 1700, withProp('book', 'left', 14, l(37, 1), r(-33, 4)), withProp('book', 'left', 15, l(37, -2), r(-37, -19, 'pinch')), withProp('book', 'left', 13, l(37, 0), r(-31, 2))),
  gesture('079', '晃下脚', 'content', 1000, p(lf(-18, 12), rf(7, 12)), p(lf(-7, 12), rf(18, 12))),
  gesture('080', '安静抱膝', 'content', 1350, p(lf(6, 7), rf(-6, 7)), p(l(26, 24), r(-26, 24), lf(7, 5), rf(-7, 5))),
  gesture('081', '轻打拍子', 'content', 1000, ...beat(p(l(-21, -14, 'point')), p(l(-21, 3, 'point')))),
  gesture('082', '指挥', 'focused', 1200, p(l(-25, -25, 'point'), r(12, 0)), p(l(-6, -6, 'point')), p(l(-29, -5, 'point'), r(20, -10))),
  gesture('083', '摇摆', 'happy', 1250, ...beat(p(l(-22, -11), r(12, 10), lf(-11, 12)), p(l(-12, 10), r(22, -11), rf(11, 12)))),
  gesture('084', '拍膝', 'happy', 1100, ...beat(p(l(19, 27), r(-12, 9), lf(-4, 5)), p(l(12, 10), r(-19, 27), rf(4, 5)))),
  gesture('085', '弹拨', 'sly', 1400, ...beat(withProp('guitar', 'left', 7, l(41, 0, 'fist'), r(-34, -12)), withProp('guitar', 'left', 7, l(41, -2, 'fist'), r(-42, 4)))),
  gesture('086', '敲鼓', 'happy', 1250, ...beat(withProp('drum', 'left', 3, l(37, 10), r(-36, -17, 'point')), withProp('drum', 'left', 3, l(37, -1), r(-40, 8, 'point')))),
  gesture('087', '举麦跟唱', 'joy', 1500, withProp('mic', 'left', 13, l(28, -15, 'fist'), r(19, -3)), withProp('mic', 'left', 13, l(32, -16, 'fist'), r(26, -21))),
  gesture('088', '转腕跳舞', 'excited', 1250, p(r(16, -24, 'pinch'), rf(14, 6)), p(r(29, -15), rf(16, 17)), p(r(12, -18, 'pinch'), lf(-14, 7))),
  gesture('089', '踩四拍', 'focused', 1400, ...beat(p(lf(-14, 20), rf(4, 5)), p(lf(-4, 5), rf(14, 20)))),
  gesture('090', '结束谢幕', 'happy', 1300, p(...pair(-28, -15)), p(...pair(12, 13), lf(8, 5), rf(-8, 5))),
  gesture('091', '双手递咖啡', 'content', 1700, withProp('cup', 'left', 12, ...pair(32, 6)), withProp('cup', 'left', 18, ...pair(44, -13))),
  gesture('092', '生日蜡烛', 'joy', 2100, withProp('cake', 'left', 16, ...pair(37, -3)), withProp('cake', 'left', 22, ...pair(44, -10)), withProp('cake', 'left', 8, ...pair(36, 4))),
  gesture('093', '撒彩纸', 'joy', 1650, p(...pair(-8, 13, 'fist')), withProp('confetti', 'left', 25, ...pair(-23, -26)), withProp('confetti', 'left', 4, ...pair(-26, -8))),
  gesture('094', '比耶', 'happy', 900, p(r(19, -15, 'peace')), p(r(27, -29, 'peace'))),
  gesture('095', '双手合十', 'content', 1350, p(...pair(32, -2)), p(...pair(47, -17)), p(...pair(47, -17))),
  gesture('096', '雪花落掌', 'curious', 1900, withProp('snow', 'left', 33, l(-25, -7)), withProp('snow', 'left', 14, l(-28, -13)), p(l(-25, -10))),
  gesture('097', '灯笼点亮', 'content', 1750, withProp('lantern', 'left', -9, l(-13, -4, 'fist')), withProp('lantern', 'left', -8, l(-27, -29, 'fist')), withProp('lantern', 'left', -8, l(-24, -20, 'fist'))),
  gesture('098', '举月亮', 'love', 1850, withProp('moon', 'left', 12, ...pair(38, -2)), withProp('moon', 'left', 20, ...pair(46, -27)), withProp('moon', 'left', 14, ...pair(41, -12))),
  gesture('099', '护小苗', 'focused', 1900, withProp('sprout', 'left', 12, l(40, 6), r(-32, -12)), withProp('sprout', 'left', 18, l(39, 3), r(-44, -20, 'pinch')), withProp('sprout', 'left', 24, l(39, 0), r(-32, -7))),
  gesture('100', '收纳道具', 'content', 1550, withProp('box', 'left', 9, l(39, 5), r(-23, -14, 'pinch')), withProp('box', 'left', 9, l(39, 5), r(-43, -1, 'pinch')), p(l(29, 7, 'fist'), r(-21, 6))),
]

export const compactGestures = [
  gesture('L1-01', '脚尖敲两下', 'content', 850, p(lf(-6, 0)), p(lf(-8, 15)), p(rf(6, 0)), p(rf(8, 15))),
  gesture('L1-02', '伸个斜懒腰', 'relieved', 1250, p(l(-18, 3), rf(11, 19)), p(l(-32, -6), rf(17, 25)), p(l(-14, 3), rf(9, 16))),
  gesture('L1-03', '挂边探头', 'curious', 1150, p(r(-9, -4, 'fist', -11)), p(r(-22, -8, 'fist', -10), l(-22, 6)), p(l(-12, 2))),
  gesture('L1-04', '打瞌睡', 'sleepy', 1200, p(l(-4, 15), r(4, 15)), p(l(-4, 18), r(4, 18)), p(...pair(-11, 0))),
  gesture('L1-05', '脚够地板', 'curious', 1050, p(lf(-5, 15)), p(lf(-8, 28)), p(lf(-5, 18))),
  gesture('L1-06', '接住一颗星', 'excited', 1850,
    p(l(-12, -4), rf(7, 6)), withProp('star', 'left', 22, l(-20, 8)),
    withProp('star', 'left', 6, l(-34, 17), rf(11, 4)),
    withProp('star', 'left', 9, l(-26, 8, 'pinch'), lf(-9, 16)),
    p(l(3, 6, 'fist'))),
  gesture('L1-07', '藏一朵花', 'shy', 1650, p(l(12, 9)), withProp('flower', 'left', 11, l(23, 10)), p(l(-6, 6, 'fist'))),
  gesture('L1-08', '两只手碰拳', 'happy', 1150, p(l(29, 17, 'fist'), r(-29, 17, 'fist')), p(l(43, 20, 'fist'), r(-43, 20, 'fist')), p(...pair(22, 16, 'fist'))),
  gesture('L1-09', '小高跷换脚', 'joy', 1200, p(lf(-9, 24), rf(12, 4)), p(lf(-12, 4), rf(9, 25)), p(lf(-6, 10), rf(6, 10))),
  gesture('L1-10', '整理袖口', 'focused', 1150, p(l(31, 10, 'fist'), r(-38, 9, 'pinch')), p(l(19, 8, 'fist'), r(-24, 7, 'pinch'))),
  gesture('L1-11', '脚尖拨泡泡', 'happy', 1600, withProp('bubble', 'right', 1, r(13, 12), rf(10, 7)), withProp('bubble', 'right', -5, r(20, 13), rf(25, 15)), p(rf(9, 12))),
  gesture('L1-12', '悄悄挥手', 'sly', 1150, p(r(6, 6, 'fist')), p(r(19, -5)), p(r(28, 3), lf(-7, 5)), p(r(16, -3)), p(r(6, 5, 'fist'))),
]

export const gestureById = new Map([...islandGestures, ...compactGestures].map(action => [action.id, action]))

export function requestedGesture(text: string) {
  const request = text.trim().replace(/[。！!？?]+$/, '').replace(/^(?:请|帮我|给我|你|能不能|可以)+/, '').replace(/(?:给我看|一下|吧|一个|一朵)+$/, '')
  const aliases = new Map([['挥挥手', '001'], ['比心', '005'], ['比个心', '005'], ['献花', '051'], ['送朵花', '051'], ['变出一朵花', '051'], ['舞一段', '088']])
  const alias = aliases.get(request)
  return alias ? gestureById.get(alias) : islandGestures.find(action => request === action.name || request === '表演' + action.name)
}

export const islandGestureRequest = 'ai00-island-gesture'
