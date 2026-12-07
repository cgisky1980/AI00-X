// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

const operate = window.eval(readFileSync(resolve('../../src/apps/desktop/src/api/browser_task.js'), 'utf8'))
beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, 'getClientRects').mockReturnValue([{}] as unknown as DOMRectList)
  document.body.innerHTML = '<form><input required name="name"><textarea></textarea><select><option>一</option><option>二</option></select><input type="checkbox"><button>提交</button></form><output></output>'
  document.querySelector('form')!.onsubmit = e => {
    e.preventDefault()
    document.querySelector('output')!.textContent = [
      document.querySelector('input')!.value, document.querySelector('textarea')!.value,
      document.querySelector('select')!.value, document.querySelector<HTMLInputElement>('[type=checkbox]')!.checked,
    ].join('/')
  }
})
it('拒绝空表单，填入中文、改选项、勾选后由页面提交并读回结果', () => {
  const { revision } = operate({ kind: 'observe' })
  const click = (index: number) => operate({ kind: 'click', index, revision })
  const fill = (index: number, value: string) => operate({ kind: 'fill', index, revision, value })
  click(4)
  expect(document.querySelector('input')!.validity.valueMissing).toBe(true)
  expect(document.querySelector('output')!.textContent).toBe('')
  const input = vi.fn()
  document.querySelector('form')!.addEventListener('input', input)
  fill(0, '小明')
  fill(1, '第一行\n第二行')
  fill(2, '二')
  click(3)
  click(4)
  expect(input).toHaveBeenCalled()
  expect(document.querySelector('output')!.textContent).toBe('小明/第一行\n第二行/二/true')
})
it('页面重绘或重新观察后，旧引用不能点击替代按钮', () => {
  const { revision } = operate({ kind: 'observe' })
  document.querySelector('button')!.outerHTML = '<button>其他操作</button>'
  expect(operate({ kind: 'click', index: 4, revision }).error).toBeTruthy()
  operate({ kind: 'observe' })
  expect(operate({ kind: 'fill', index: 0, revision, value: '旧值' }).error).toBeTruthy()
})
