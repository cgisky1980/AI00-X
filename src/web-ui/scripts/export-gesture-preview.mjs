import { build } from 'vite'
import { readFile, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))
const result = await build({
  root, configFile: false, logLevel: 'warn', esbuild: { jsx: 'automatic' },
  define: { 'process.env.NODE_ENV': JSON.stringify('production') },
  build: { write: false, lib: { entry: root + 'src/preview/gesture-player.tsx', name: 'IslandPlayer', formats: ['iife'] } },
})
const output = (Array.isArray(result) ? result[0] : result).output
const js = output.find(file => file.type === 'chunk').code.replace(/<\/script/gi, '<\\/script')
const css = output.filter(file => file.type === 'asset' && file.fileName.endsWith('.css')).map(file => file.source).join('\n')
const tokens = await readFile(new URL('../../../packages/design-system/css/tokens.standalone.css', import.meta.url), 'utf8')
const html = `<!doctype html><html lang="zh-CN" data-skin="soot-lime" data-theme="dark" data-theme-type="dark"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>灵动岛动作预览</title><style>${tokens}\n${css}</style><div id="root"></div><script>${js}</script></html>`
await writeFile(new URL('../../../docs/island-gesture-preview.html', import.meta.url), html)
