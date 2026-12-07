import { fetchWithAuth } from '@/infrastructure/auth/fetchWithAuth';

export async function moderateUserPrompt(text: string): Promise<string> {
  const result = await fetchWithAuth<{
    code: number;
    data?: { action: string; requestId?: string };
  }>('/api/v1/me/prompt-moderation', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
    signal: AbortSignal.timeout(12_000),
  }).catch(() => null);
  if (result?.code !== 0) return 'unavailable';
  const verdict = result.data;
  if (verdict?.action === 'too_long') return 'tooLong';
  if (!verdict?.requestId) return 'unavailable';
  if (verdict.action === 'allow') return 'allow';
  if (verdict.action === 'block') return 'blocked';
  if (verdict.action === 'review') return 'review';
  return 'unavailable';
}
