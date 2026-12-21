/**
 * 能力类型适配器注册表。
 *
 * 首版只注册 `cua.declarative`；后续接入 `agent.skill` / `cli.tool` 时在此新增条目，
 * 由通用内核按 capabilityType 分发安装、导出与执行转换。
 */

import { DEFAULT_CAPABILITY_TYPE, type CapabilityType } from '../types'
import { exportLocalSkillContribution, installFromCatalog, toDeclarativeSkill } from './cuaDeclarative'

export interface CapabilityAdapterDescriptor {
  capabilityType: CapabilityType
  /** 展示名（i18n key 由 UI 侧决定，这里只放稳定标识） */
  labelKey: string
  canExportLocal: boolean
  canExecuteLocally: boolean
}

export const CAPABILITY_ADAPTERS: Record<CapabilityType, CapabilityAdapterDescriptor> = {
  [DEFAULT_CAPABILITY_TYPE]: {
    capabilityType: DEFAULT_CAPABILITY_TYPE,
    labelKey: 'capabilityMutualAid.types.cuaDeclarative',
    canExportLocal: true,
    canExecuteLocally: true,
  },
}

export { exportLocalSkillContribution, installFromCatalog, toDeclarativeSkill }
