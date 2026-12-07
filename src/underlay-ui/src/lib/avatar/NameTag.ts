// ========================================================================
// 名字标签组件（NameTag）
// ========================================================================
// 主角和访客共用的头顶名字标签。
// - 参数化样式：主角=金黄发光，访客=白色发光
// - 统一 Y 偏移：由调用方按角色实际高度传入（头顶高度 + 留白），不再写死
// - 布局：只有名字，居中排列，无背景框
// ========================================================================

import * as PIXI from 'pixi.js';

export interface NameTagOptions {
    /** 显示的名字 */
    text: string;
    /** 名字文字填充色 */
    fillColor: number;
    /** 描边/发光颜色 */
    strokeColor: number;
    /** 字号 */
    fontSize: number;
}

export class NameTag {
    private container: PIXI.Container;
    private nameText: PIXI.Text;

    constructor(options: NameTagOptions) {
        this.container = new PIXI.Container();
        this.container.zIndex = 11;

        // 名字（黑字 + 指定颜色描边发光，适应各种背景色）
        this.nameText = new PIXI.Text({
            text: options.text,
            style: {
                fontFamily: 'sans-serif',
                fontSize: options.fontSize,
                fill: options.fillColor,
                fontWeight: 'bold',
                stroke: { color: options.strokeColor, width: 3, alpha: 0.9 },
                dropShadow: { color: options.strokeColor, alpha: 0.5, blur: 4, distance: 0, angle: 0 },
            },
        });
        this.nameText.anchor.set(0.5, 0.5);
        this.container.addChild(this.nameText);
    }

    get view(): PIXI.Container {
        return this.container;
    }

    /** 设置锚点（相对父 container 的坐标，通常在角色头顶上方） */
    setAnchor(x: number, y: number): void {
        this.container.x = x;
        this.container.y = y;
    }

    /** 更新名字文本 */
    setText(text: string): void {
        this.nameText.text = text;
    }

    destroy(): void {
        this.container.destroy({ children: true });
    }
}
