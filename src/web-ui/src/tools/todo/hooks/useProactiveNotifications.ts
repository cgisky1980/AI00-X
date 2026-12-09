import { useEffect } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { useTodoStore } from '../store/todoStore'
import { goToTask, notifyTask } from '../utils/notify'
import {
  createProactiveNotificationLoop,
  type ProactiveEvent,
  type ProactiveLoopState,
} from '../proactive/notificationLoop'

const PLUGIN_ID = 'com.ai00x.todo'
const STORAGE_KEY = 'proactive_notifications'

let active: ReturnType<typeof createProactiveNotificationLoop> | null = null

/**
 * 宿主事件入口：缺材料/交付完成/待批准/待验收/失败可重试。
 * 未挂载 ticker 时返回 duplicate（不重复弹）。
 */
export function emitProactiveEvent(event: ProactiveEvent): 'emitted' | 'duplicate' {
  return active?.emit(event) ?? 'duplicate'
}

/** 用户对通知的回复（“十分钟后再提醒我”/“发票补好了，继续吧”）。 */
export function replyProactiveTask(taskId: string, text: string): 'scheduled' | 'resumed' | 'ignored' {
  return active?.reply(taskId, text) ?? 'ignored'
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
      resumeTask: taskId => {
        const task = useTodoStore.getState().data.tasks.find(t => t.id === taskId)
        if (!task) return false
        const workbenchId = task.workbenchId ?? 'tasks'
        void import('@/app/scenes/tasks/taskSession')
          .then(({ resumeTaskRun }) => resumeTaskRun(task, workbenchId))
          .catch(() => undefined)
        return true
      },
      persist: state => {
        void invoke('plugin_data_set', { pluginId: PLUGIN_ID, key: STORAGE_KEY, value: state }).catch(
          () => undefined,
        )
      },
    })
    active = loop

    const start = async () => {
      try {
        const saved = await invoke<ProactiveLoopState | null>('plugin_data_get', {
          pluginId: PLUGIN_ID,
          key: STORAGE_KEY,
        })
        if (stopped) return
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
