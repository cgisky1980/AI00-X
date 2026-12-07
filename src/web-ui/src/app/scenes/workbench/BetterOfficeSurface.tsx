import { lazy, Suspense } from 'react';
import '@betteroffice/docx-react/styles.css';
import docxZhCN from '@betteroffice/docx-i18n/zh-CN';
import xlsxZhCN from '@betteroffice/xlsx-i18n/zh-CN';
import pptxZhCN from '@betteroffice/pptx-i18n/zh-CN';
import { useI18n } from '@/infrastructure/i18n/hooks/useI18n';

const Word = lazy(() => import('@betteroffice/docx-react').then(m => ({ default: m.DocxEditor })));
const Sheet = lazy(() => import('@betteroffice/xlsx-react').then(m => ({ default: m.XlsxEditor })));
const Deck = lazy(() => import('@betteroffice/pptx-react').then(m => ({ default: m.PptxEditor })));

export interface OfficeSurface {
  container: HTMLElement;
  file: Uint8Array;
  name: string;
  format: string;
  changed(): void;
  ready(save: () => Promise<Uint8Array | null>): void;
  error(error: Error): void;
}

export default function BetterOfficeSurface({ surface }: { surface: OfficeSurface }) {
  const { currentLanguage } = useI18n('common');
  const chinese = currentLanguage.toLowerCase().startsWith('zh');
  const props = {
    file: surface.file,
    fileName: surface.name,
    downloadOnSave: false,
    onDocumentChange: surface.changed,
    onSaveRequest: () => {
      surface.changed();
      return false;
    },
    onError: surface.error,
    style: { height: '100%', width: '100%' },
  };
  return <Suspense fallback={
    <div className="office-editor-loading" role="status">
      <span className="office-editor-loading__bar" aria-hidden="true" />
      <span className="office-editor-loading__name">{surface.name}</span>
    </div>
  }>
    {surface.format === 'pptx'
      ? <Deck {...props} i18n={chinese ? pptxZhCN : undefined} legacySyncApi fonts={[]} onReady={api => surface.ready(async () => api.save())} />
      : surface.format === 'xlsx'
        ? <Sheet {...props} i18n={chinese ? xlsxZhCN : undefined} legacySyncApi onReady={api => surface.ready(async () => api.save())} />
        : <Word {...props} i18n={chinese ? docxZhCN : undefined} legacySyncApi onReady={api => surface.ready(async () => {
          const buffer = await api.save();
          return buffer ? new Uint8Array(buffer) : null;
        })} />}
  </Suspense>;
}
