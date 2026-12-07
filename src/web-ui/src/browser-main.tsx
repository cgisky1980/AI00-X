import { bootstrapWindowPage } from './infrastructure/windows/bootstrapWindowPage'

void bootstrapWindowPage({ name: 'BrowserWindow', load: () => import('./app/BrowserWindowApp') })
