 

import { invoke } from '@tauri-apps/api/core';

export type MemoryType = 
  | 'tech_preference' 
  | 'project_context' 
  | 'user_habit' 
  | 'code_pattern' 
  | 'decision' 
  | 'other';
export type MemoryKind = 'fact' | 'experience' | 'summary' | 'belief';
export type MemoryScope = 'user' | 'project' | 'session' | 'episode';

export interface AIMemory {
  id: string;
  title: string;
  content: string;
  type: MemoryType;
  tags: string[];
  source: string;
  created_at: string;
  updated_at: string;
  importance: number; // 1-5
  enabled: boolean;
  kind?: MemoryKind;
  scope?: MemoryScope;
  evidence?: string[];
  confidence?: number;
  valid_from?: string | null;
  valid_until?: string | null;
  supersedes?: string | null;
}

export interface CreateMemoryRequest {
  title: string;
  content: string;
  type: MemoryType;
  importance: number;
  tags?: string[];
  kind?: MemoryKind;
  scope?: MemoryScope;
  confidence?: number;
  evidence?: string[];
}

export interface UpdateMemoryRequest {
  id: string;
  updated_at?: string;
  title: string;
  content: string;
  type: MemoryType;
  importance: number;
  tags: string[];
  enabled: boolean;
  kind?: MemoryKind;
  scope?: MemoryScope;
}

 
export async function getAllMemories(): Promise<AIMemory[]> {
  return await invoke<AIMemory[]>('get_all_memories');
}

export async function embedMemoryQuery(text: string, allowed: Record<string, string>): Promise<[string, string, number, number?, (string | null)?][]> {
  return invoke('embed_memory_query', { text, allowed });
}

 
export async function addMemory(request: CreateMemoryRequest): Promise<AIMemory> {
  return await invoke<AIMemory>('add_memory', { request });
}

 
export async function updateMemory(request: UpdateMemoryRequest): Promise<boolean> {
  return await invoke<boolean>('update_memory', { request });
}

 
export function forgetPreferences(plan: Record<string, string>) {
  return invoke<number>('forget_island_preferences', { plan });
}

export async function deleteMemory(id: string): Promise<boolean> {
  return await invoke<boolean>('delete_memory', { id });
}

 
export async function toggleMemory(id: string): Promise<boolean> {
  return await invoke<boolean>('toggle_memory', { id });
}

