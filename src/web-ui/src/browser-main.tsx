import { bootstrapWindowPage } from './infrastructure/windows/bootstrapWindowPage'
import { primeWindowSkin } from './infrastructure/theme/primeWindowSkin'

primeWindowSkin()
void bootstrapWindowPage({
  name: 'BrowserWindow',
  renderBeforePreferences: true,
  load: () => import('./app/BrowserWindowApp'),
}).catch(error => {
  console.error('Browser window failed to start', error)
  const status = document.querySelector('[role="status"]')
  if (status) status.textContent = '浏览器窗口启动失败，请关闭后重试。'
})
