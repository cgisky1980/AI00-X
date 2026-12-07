import { confirmDialog } from '@/component-library';

export function showPromptModerationDialog(
  action: string,
  t: (key: string) => string,
) {
  const copy = (key: string) => t(`chat.promptModeration.${key}`);
  return confirmDialog({
    title: copy('title'),
    message: (
      <>
        <p>{copy(action)}</p>
        <p>{copy('guidance')}</p>
        <p>
          <a href="https://ai00-x.com/terms/" target="_blank" rel="noopener noreferrer">{copy('terms')}</a>
          {' · '}
          <a href="https://ai00-x.com/aup/" target="_blank" rel="noopener noreferrer">{copy('policy')}</a>
        </p>
      </>
    ),
    type: 'warning',
    showCancel: false,
  });
}
