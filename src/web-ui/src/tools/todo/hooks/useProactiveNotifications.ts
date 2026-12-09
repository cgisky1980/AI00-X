import { useEffect } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { useTodoStore } from '../store/todoStore'
import { goToTask, notifyTask } from '../utils/notify'
import {
  createProactiveNotificationLoop,
  type ProactiveEvent,
  type ProactiveLoopState,
  type ProactiveTraceEntry,
} from '../proactive/notificationLoop'

const PLUGIN_ID = 'com.ai00x.todo'
const STORAGE_KEY = 'proactive_notifications'
const TRACE_KEY = 'proactive_trace'

let active: ReturnType<typeof createProactiveNotificationLoop> | null = null
let traceBuffer: ProactiveTraceEntry[] = []

/**
 * 宿主事件入口：缺材料/交付完成/待批准/待验收/失败可重试。
 * 未挂载 ticker 时返回 duplicate（不重复弹）。
 */
export function emitProactiveEvent(event: ProactiveEvent): 'emitted' | 'duplicate' {
  return active?.emit(event) ?? 'duplicate'
}

/** 用户对通知的回复（“十分钟后再提醒我”/“发票补好了，继续吧”）。 */
export function replyProactiveTask(
  taskId: string,
  text: string,
): Promise<'scheduled' | 'resumed' | 'resumed_failed' | 'ignored'> {
  return active?.reply(taskId, text) ?? Promise.resolve('ignored')
}

/** 独立窗口的 ticker 用：返回当前状态供调试/诊断。 */
export function proactiveState(): ProactiveLoopState | null {
  return active?.snapshot() ?? null
}

export function useProactiveNotifications(): void {
  useEffect(() => {
    let stopped = false
    const loop = createProactiveNotificationLoop({
      now: () => Date.now(),
      notify: ({ title, body, taskId }) => {
        notifyTask(title, body, 'warning', [goToTask(taskId, '去查看')])
        void invoke('send_system_notification', { request: { title, body } }).catch(() => undefined)
      },
      broadcast: text => {
        // 动态 import 避免 todo ↔ island 静态环；语音未启用时静默。
        void Promise.all([
          import('@/tools/island/store/islandEmotion'),
          import('@/tools/island/store/islandPersona'),
          import('@/tools/island/hooks/localVoice'),
        ])
          .then(([emotion, personaStore, voice]) => {
            const persona = personaStore.getIslandPersona()
            if (!persona.speak) return
            const controller = new AbortController()
            for (const line of emotion.speechLines(text, 'calm')) {
              void voice
                .playReply(line.text, controller.signal, {
                  speaker: persona.speaker,
                  rate: emotion.emotionRates[line.emotion],
                })
                .catch(() => undefined)
            }
          })
          .catch(() => undefined)
      },
      resumeTask: async taskId => {
        const task = useTodoStore.getState().data.tasks.find(t => t.id === taskId)
        if (!task) return false
        const workbenchId = task.workbenchId ?? 'tasks'
        try {
          const { resumeTaskRun } = await import('@/app/scenes/tasks/taskSession')
          await resumeTaskRun(task, workbenchId)
          return true
        } catch (error) {
          console.warn('[proactive] resume failed', taskId, error)
          return false
        }
      },
      persist: state => {
        void invoke('plugin_data_set', { pluginId: PLUGIN_ID, key: STORAGE_KEY, value: state }).catch(
          () => undefined,
        )
      },
      trace: entry => {
        traceBuffer = [...traceBuffer, entry].slice(-100)
        void invoke('plugin_data_set', {
          pluginId: PLUGIN_ID,
          key: TRACE_KEY,
          value: traceBuffer,
        }).catch(() => undefined)
      },
    })
    active = loop

    const start = async () => {
      try {
        const saved = await invoke<ProactiveLoopState | null>('plugin_data_get', {
          pluginId: PLUGIN_ID,
          key: STORAGE_KEY,
        })
        const savedTrace = await invoke<ProactiveTraceEntry[] | null>('plugin_data_get', {
          pluginId: PLUGIN_ID,
          key: TRACE_KEY,
        })
        if (stopped) return
        if (Array.isArray(savedTrace)) traceBuffer = savedTrace.slice(-100)
        loop.load(saved)
        loop.tick()
      } catch {
        // 首次运行/读盘失败：从空状态开始，不阻断通知。
      }
    }
    void start()
    const timer = setInterval(() => {
      if (!stopped) loop.tick()
    }, 30_000)
    return () => {
      stopped = true
      clearInterval(timer)
      if (active === loop) active = null
    }
  }, [])
}
