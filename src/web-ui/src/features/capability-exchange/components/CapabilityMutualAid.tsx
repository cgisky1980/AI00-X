/**
 * 设置 → 能力互助（N0 免费互助）。
 *
 * 区块：授权（四项独立授权，默认关闭）、公开名片、本月互助、求助板、公开目录与我的联网条目、
 * 贡献提交、名片与徽章。所有网络能力默认关闭，开启后仍可随时关闭；关闭统计不影响本地能力。
 */
import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Input, Select, Switch } from '@/component-library'
import {
  ConfigPageContent,
  ConfigPageHeader,
  ConfigPageLayout,
  ConfigPageRow,
  ConfigPageSection,
} from '@/infrastructure/config/components/common'
import { CapExchangeApi } from '@/infrastructure/api/service-api/CapExchangeApi'
import {
  exportLocalSkillContribution,
  installFromCatalog,
  manualReceiptDigest,
  trialCatalogItem,
  type CatalogTrialResult,
} from '@/features/capability-exchange/adapters/cuaDeclarative'
import {
  buildPrivateUsageReport,
  isNetworkSourceFresh,
  readNetworkCapabilities,
  readNetworkPrefs,
  syncDailyValidationIfEnabled,
  syncRevocations,
  updateNetworkPrefs,
  type PrivateUsageReport,
} from '@/features/capability-exchange/store/capabilityExchange'
import {
  readDeclarativeSkills,
  type DeclarativeSkill,
} from '@/tools/island/store/islandDeclarativeSkills'
import type {
  AgentCard,
  CatalogItem,
  HelpOfferItem,
  HelpRequestItem,
  HelpResolutionItem,
  HonorEventItem,
  HonorSummary,
  MyImpact,
  MyProfile,
  NetworkCapability,
  NetworkPrefs,
} from '@/features/capability-exchange/types'
import './CapabilityMutualAid.scss'

function makeIdempotencyKey(prefix: string): string {
  return `${prefix}:${Date.now()}:${Math.random().toString(36).slice(2, 8)}`
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

const REASON_KEY_BY_CODE: Record<string, string> = {
  'wrong-report': 'wrongReport',
  'duplicate-report': 'duplicateReport',
  'appeal-accepted': 'appealAccepted',
  'appeal-ok': 'appealOk',
  'appeal_accepted': 'appealAccepted',
  'review_rejected': 'reviewRejected',
  'daily_limit_review': 'dailyLimitReview',
  'anomaly_concentrated': 'anomalyConcentrated',
  'validation_family_quota': 'validationFamilyQuota',
  'validation_already_credited': 'validationAlreadyCredited',
  'covered_by_correction': 'coveredByCorrection',
  'manual-reject': 'manualReject',
  'manual-ok': 'manualOk',
  'auto_threshold_lost': 'autoThresholdLost',
  'recheck': 'recheck',
  'restored': 'restored',
  'evidence-valid': 'evidenceValid',
  'wrong-reversal': 'wrongReversal',
  'data-error': 'dataError',
}

const RESOURCE_KEY_BY_ID: Record<string, string> = {
  'title.first_help': 'titleFirstHelp',
  'frame.glimmer': 'frameGlimmer',
  'pet.companion': 'petCompanion',
  'card.star_map': 'cardStarMap',
  'frame.helpful_neighbor': 'frameHelpfulNeighbor',
}

export const CapabilityMutualAid: React.FC = () => {
  const { t } = useTranslation('settings')
  const [prefs, setPrefs] = useState<NetworkPrefs>(() => readNetworkPrefs())
  const [report, setReport] = useState<PrivateUsageReport>(() => buildPrivateUsageReport())
  const [networkItems, setNetworkItems] = useState<NetworkCapability[]>(() => readNetworkCapabilities())
  const [profile, setProfile] = useState<MyProfile | null>(null)
  const [impact, setImpact] = useState<MyImpact | null>(null)
  const [honorEvents, setHonorEvents] = useState<HonorEventItem[]>([])
  const [honorSummary, setHonorSummary] = useState<HonorSummary | null>(null)
  const [showHonors, setShowHonors] = useState(false)
  const [showPoints, setShowPoints] = useState(false)
  const [publicCard, setPublicCard] = useState<AgentCard | null>(null)
  const [publicCardHidden, setPublicCardHidden] = useState(false)
  const [appealReasons, setAppealReasons] = useState<Record<number, string>>({})
  const [catalog, setCatalog] = useState<CatalogItem[]>([])
  const [requests, setRequests] = useState<HelpRequestItem[]>([])
  const [offers, setOffers] = useState<Record<string, HelpOfferItem[]>>({})
  const [myRequestIds, setMyRequestIds] = useState<string[]>([])
  const [resolutions, setResolutions] = useState<Record<string, HelpResolutionItem>>({})
  const [trials, setTrials] = useState<Record<string, { running?: boolean; result?: CatalogTrialResult; ticketPublicId?: string }>>({})
  const [displayName, setDisplayName] = useState('')
  const [visibility, setVisibility] = useState<'anonymous' | 'pseudonym' | 'hidden'>('pseudonym')
  const [requestFamily, setRequestFamily] = useState('')
  const [requestCode, setRequestCode] = useState('needs-readonly-adapter')
  const [offerSummary, setOfferSummary] = useState<Record<string, string>>({})
  const [triggerText, setTriggerText] = useState('')
  const [offerSkill, setOfferSkill] = useState<Record<string, string>>({})
  const [flash, setFlash] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const readyLocalSkills: DeclarativeSkill[] = readDeclarativeSkills()
    .filter(skill => skill.risk === 'read' && skill.stage === 'ready')
  const honor = honorSummary ?? impact?.honor ?? null
  const activeHonors = (impact?.honors ?? []).filter(item => !item.revokedAt)
  const nextRemaining =
    honor && honor.nextThreshold != null
      ? Math.max(0, honor.nextThreshold - honor.confirmedPoints)
      : null
  const reversedEventIds = useMemo(() => {
    const sums = new Map<number, number>()
    for (const event of honorEvents) {
      if (event.eventType === 'adjustment' && event.status === 'confirmed' && event.sourceEventId != null) {
        sums.set(event.sourceEventId, (sums.get(event.sourceEventId) ?? 0) + event.delta)
      }
    }
    return new Set([...sums.entries()].filter(([, sum]) => sum < 0).map(([id]) => id))
  }, [honorEvents])

  const refreshLocal = useCallback(() => {
    setReport(buildPrivateUsageReport())
    setNetworkItems(readNetworkCapabilities())
    setPrefs(readNetworkPrefs())
  }, [])

  const refreshRemote = useCallback(async () => {
    const nextPrefs = readNetworkPrefs()
    try {
      const profileResp = await CapExchangeApi.getMyProfile()
      setProfile(profileResp)
      setDisplayName(profileResp.displayName)
      setVisibility(
        profileResp.visibility === 'anonymous' || profileResp.visibility === 'hidden'
          ? profileResp.visibility
          : 'pseudonym',
      )
      setShowHonors(Boolean(profileResp.showHonors))
      setShowPoints(Boolean(profileResp.showPoints))
      const impactResp = await CapExchangeApi.getMyImpact()
      setImpact(impactResp)
      try {
        const eventsResp = await CapExchangeApi.listMyHonorEvents(50)
        setHonorEvents(eventsResp.items)
        setHonorSummary(eventsResp.summary)
      } catch {
        // 荣誉事件读取失败不影响个人成长与求助板
      }
      if (profileResp.agentPublicId) {
        try {
          const card = await CapExchangeApi.getAgentCard(profileResp.agentPublicId)
          setPublicCard(card)
          setPublicCardHidden(false)
        } catch {
          setPublicCard(null)
          setPublicCardHidden(true)
        }
      }
    } catch (err) {
      setError(errorText(err))
    }
    if (nextPrefs.catalogBrowse) {
      try {
        const catalogResp = await CapExchangeApi.listCatalog({ limit: 50 })
        setCatalog(catalogResp.items)
        const [requestResp, mineResp] = await Promise.all([
          CapExchangeApi.listRequests({ limit: 50 }),
          CapExchangeApi.listMyRequests(50).catch(() => null),
        ])
        const mineItems = mineResp?.items ?? []
        if (mineResp) setMyRequestIds(mineItems.map(item => item.publicId))
        // 首期只展示免费互助：合并公开求助板与自己的求助，过滤历史悬赏/交易类求助
        const merged: HelpRequestItem[] = [...mineItems]
        for (const item of requestResp.items) {
          if (!merged.some(existing => existing.publicId === item.publicId)) merged.push(item)
        }
        setRequests(merged.filter(item => !item.kind || item.kind === 'free'))
      } catch (err) {
        setError(errorText(err))
      }
      try {
        await syncRevocations()
      } catch (err) {
        setError(errorText(err))
      }
    }
    if (nextPrefs.dailyStats) {
      try {
        await syncDailyValidationIfEnabled()
      } catch (err) {
        setError(errorText(err))
      }
    }
  }, [])

  useEffect(() => {
    void refreshRemote()
    refreshLocal()
  }, [refreshRemote, refreshLocal])

  const togglePref = useCallback((key: keyof NetworkPrefs, checked: boolean) => {
    const next = updateNetworkPrefs({ [key]: checked })
    setPrefs(next)
    if (checked) void refreshRemote()
  }, [refreshRemote])

  const saveProfile = useCallback(async () => {
    setBusy(true)
    setFlash('')
    setError('')
    try {
      const updated = await CapExchangeApi.upsertMyProfile(displayName.trim(), visibility, {
        showHonors,
        showPoints,
      })
      setProfile(updated)
      setShowHonors(Boolean(updated.showHonors))
      setShowPoints(Boolean(updated.showPoints))
      setFlash(t('capabilityMutualAid.common.done'))
      await refreshRemote()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [displayName, visibility, showHonors, showPoints, refreshRemote, t])

  const publishRequest = useCallback(async () => {
    const family = requestFamily.trim().toLowerCase()
    if (!family) return
    setBusy(true)
    setFlash('')
    setError('')
    try {
      const created = await CapExchangeApi.createRequest({
        familyId: family,
        descriptionCode: requestCode,
        kind: 'free',
        targetAmount: 0,
        idempotencyKey: makeIdempotencyKey('req'),
      })
      // 立即在本地列表展示新建免费求助
      setRequests(prev => [created.request, ...prev.filter(item => item.publicId !== created.request.publicId)])
      setMyRequestIds(prev => (prev.includes(created.request.publicId) ? prev : [...prev, created.request.publicId]))
      setRequestFamily('')
      setFlash(t('capabilityMutualAid.common.done'))
      await refreshRemote()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [requestFamily, requestCode, refreshRemote, t])


  const loadOffers = useCallback(async (requestPublicId: string) => {
    try {
      const detail = await CapExchangeApi.getRequest(requestPublicId)
      setOffers(prev => ({ ...prev, [requestPublicId]: detail.offers }))
      const resolution = detail.resolution
      if (resolution) {
        setResolutions(prev => ({ ...prev, [requestPublicId]: resolution }))
      }
    } catch (err) {
      setError(errorText(err))
    }
  }, [])

  const submitOffer = useCallback(async (requestPublicId: string) => {
    const summary = (offerSummary[requestPublicId] ?? '').trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '-')
    if (!summary) return
    setBusy(true)
    setFlash('')
    setError('')
    try {
      const skillPublicId = (offerSkill[requestPublicId] ?? '').trim()
      await CapExchangeApi.createOffer(requestPublicId, {
        summaryCode: summary,
        ...(skillPublicId ? { skillPublicId } : {}),
        idempotencyKey: makeIdempotencyKey('offer'),
      })
      setFlash(t('capabilityMutualAid.common.done'))
      await loadOffers(requestPublicId)
      await refreshRemote()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [offerSummary, offerSkill, loadOffers, refreshRemote, t])

  /** H1/H2 隔离试用：只对提议引用的公开只读条目试用一次，结果进入本地观察机制，绝不直接置 ready。 */
  const runTrial = useCallback(async (request: HelpRequestItem, offer: HelpOfferItem) => {
    const skillPublicId = offer.skillPublicId
    if (!skillPublicId) return
    setBusy(true)
    setFlash('')
    setError('')
    setTrials(prev => ({ ...prev, [offer.publicId]: { running: true } }))
    try {
      const detail = await CapExchangeApi.getItem(skillPublicId)
      // H2：先签发绑定本次求助/提议/条目修订的一次性凭证（仅用于服务端计分归因，不授权桌面操作）
      let ticketPublicId: string | undefined
      try {
        const ticketResp = await CapExchangeApi.createValidationTicket({
          kind: 'help_resolve',
          requestPublicId: request.publicId,
          offerPublicId: offer.publicId,
          idempotencyKey: makeIdempotencyKey('tkt'),
        })
        ticketPublicId = ticketResp.ticket.publicId
      } catch {
        ticketPublicId = undefined
      }
      const result = await trialCatalogItem(detail.item, { offerPublicId: offer.publicId })
      setTrials(prev => ({ ...prev, [offer.publicId]: { result, ticketPublicId } }))
      refreshLocal()
    } catch (err) {
      setTrials(prev => ({
        ...prev,
        [offer.publicId]: { result: { status: 'fail', reasonCode: 'catalog-item-unavailable' } },
      }))
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [refreshLocal])

  /** H1/H2 求助者本人确认最终有效提议：仅在隔离试用通过或纯经验提议手工确认后调用。 */
  const resolveHelp = useCallback(async (
    request: HelpRequestItem,
    offer: HelpOfferItem,
    receiptDigest: string,
    ticketPublicId?: string,
  ) => {
    setBusy(true)
    setFlash('')
    setError('')
    try {
      const resp = await CapExchangeApi.resolveRequest(request.publicId, {
        offerPublicId: offer.publicId,
        receiptDigest,
        trialResult: 'pass',
        ...(ticketPublicId ? { ticketPublicId } : {}),
      })
      setResolutions(prev => ({ ...prev, [request.publicId]: resp.resolution }))
      setTrials(prev => {
        const next = { ...prev }
        delete next[offer.publicId]
        return next
      })
      setFlash(t('capabilityMutualAid.requests.resolveDone'))
      await loadOffers(request.publicId)
      await refreshRemote()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [loadOffers, refreshRemote, t])

  const dismissTrial = useCallback((offerPublicId: string) => {
    setTrials(prev => {
      const next = { ...prev }
      delete next[offerPublicId]
      return next
    })
  }, [])

  const thankOffer = useCallback(async (offerPublicId: string) => {
    setBusy(true)
    setFlash('')
    setError('')
    try {
      await CapExchangeApi.sendThanks('offer', offerPublicId)
      setFlash(t('capabilityMutualAid.requests.thanked'))
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [t])

  const installItem = useCallback((item: CatalogItem) => {
    const installed = installFromCatalog(item, { localTrigger: triggerText })
    refreshLocal()
    if (!installed) {
      setError(t('capabilityMutualAid.catalog.installUnavailable'))
      return
    }
    setFlash(t('capabilityMutualAid.catalog.installed'))
  }, [triggerText, refreshLocal, t])

  const submitSkillContribution = useCallback(async (skill: DeclarativeSkill) => {
    const submission = exportLocalSkillContribution(skill)
    if (!submission) {
      setError(t('capabilityMutualAid.contributions.exportUnavailable'))
      return
    }
    setBusy(true)
    setFlash('')
    setError('')
    try {
      await CapExchangeApi.createContribution(submission)
      setFlash(t('capabilityMutualAid.contributions.submitted'))
      await refreshRemote()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [refreshRemote, t])

  const stateLabel = useCallback((state: NetworkCapability['state']) => {
    switch (state) {
      case 'quarantine':
        return t('capabilityMutualAid.catalog.stateQuarantine')
      case 'shadow':
        return t('capabilityMutualAid.catalog.stateShadow')
      case 'ready':
        return t('capabilityMutualAid.catalog.stateReady')
      case 'paused':
        return t('capabilityMutualAid.catalog.statePaused')
      case 'revoked':
        return t('capabilityMutualAid.catalog.stateRevoked')
      default:
        return state
    }
  }, [t])

  const statusLabel = useCallback((status: string, closeReason?: string | null) => {
    if (status === 'closed' && closeReason === 'resolved') {
      return t('capabilityMutualAid.requests.statusResolved')
    }
    switch (status) {
      case 'open':
        return t('capabilityMutualAid.requests.statusOpen')
      case 'answered':
        return t('capabilityMutualAid.requests.statusAnswered')
      case 'closed':
        return t('capabilityMutualAid.requests.statusClosed')
      case 'expired':
        return t('capabilityMutualAid.requests.statusExpired')
      default:
        return status
    }
  }, [t])

  const submitAppeal = useCallback(async (eventId: number) => {
    const reasonCode = appealReasons[eventId] ?? 'evidence-valid'
    setBusy(true)
    setFlash('')
    setError('')
    try {
      await CapExchangeApi.appealHonorEvent(eventId, reasonCode)
      setFlash(t('capabilityMutualAid.honors.appealSubmitted'))
      await refreshRemote()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [appealReasons, refreshRemote, t])

  const eventTypeLabel = useCallback((type: string) => {
    const key = `capabilityMutualAid.honors.eventTypes.${type}`
    const text = t(key)
    return text === key ? type : text
  }, [t])

  const eventStatusLabel = useCallback((status: string) => {
    const key = `capabilityMutualAid.honors.status.${status}`
    const text = t(key)
    return text === key ? status : text
  }, [t])

  const reasonLabel = useCallback((code: string | null) => {
    if (!code) return ''
    const key = REASON_KEY_BY_CODE[code]
    return key ? t(`capabilityMutualAid.honors.reasons.${key}`) : code
  }, [t])

  const resourceLabel = useCallback((resourceId: string) => {
    const key = RESOURCE_KEY_BY_ID[resourceId]
    return key ? t(`capabilityMutualAid.honors.resources.${key}`) : resourceId
  }, [t])

  let publicPreviewText = '—'
  if (publicCardHidden) {
    publicPreviewText = t('capabilityMutualAid.profile.publicHidden')
  } else if (publicCard) {
    const shownPoints = publicCard.points == null
      ? t('capabilityMutualAid.profile.pointsHidden')
      : `${publicCard.points} ${t('capabilityMutualAid.honors.pointsUnit')}`
    publicPreviewText = t('capabilityMutualAid.profile.publicSummary', {
      name: publicCard.displayName || t('capabilityMutualAid.profile.anonymousName'),
      honors: publicCard.honors.length,
      points: shownPoints,
      works: publicCard.publishedItems,
    })
  }

  const trialResultText = useCallback((result: CatalogTrialResult) => {
    switch (result.status) {
      case 'pass':
        return t('capabilityMutualAid.requests.trialPass')
      case 'fail':
        return t('capabilityMutualAid.requests.trialFail')
      case 'incompatible':
        return t('capabilityMutualAid.requests.trialIncompatible')
      case 'blocked':
        return t('capabilityMutualAid.requests.trialBlocked')
      default:
        return t('capabilityMutualAid.requests.trialUnknown')
    }
  }, [t])

  return (
    <ConfigPageLayout className="ai00-x-capability-mutual-aid">
      <ConfigPageHeader
        title={t('capabilityMutualAid.title')}
        subtitle={t('capabilityMutualAid.subtitle')}
        extra={
          <Button variant="secondary" size="small" onClick={() => { refreshLocal(); void refreshRemote() }} disabled={busy}>
            {t('capabilityMutualAid.refresh')}
          </Button>
        }
      />
      <ConfigPageContent>
        {flash && <Alert type="success" message={flash} />}
        {error && <Alert type="error" message={error} />}

        <ConfigPageSection title={t('capabilityMutualAid.permissions.title')} description={t('capabilityMutualAid.permissions.description')}>
          <ConfigPageRow label={t('capabilityMutualAid.permissions.catalogBrowse')} align="center">
            <Switch checked={prefs.catalogBrowse} onChange={event => togglePref('catalogBrowse', event.currentTarget.checked)} aria-label={t('capabilityMutualAid.permissions.catalogBrowse')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.permissions.contributeSkill')} align="center">
            <Switch checked={prefs.contributeSkill} onChange={event => togglePref('contributeSkill', event.currentTarget.checked)} aria-label={t('capabilityMutualAid.permissions.contributeSkill')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.permissions.dailyStats')} align="center">
            <Switch checked={prefs.dailyStats} onChange={event => togglePref('dailyStats', event.currentTarget.checked)} aria-label={t('capabilityMutualAid.permissions.dailyStats')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.permissions.participate')} align="center">
            <Switch checked={prefs.participate} onChange={event => togglePref('participate', event.currentTarget.checked)} aria-label={t('capabilityMutualAid.permissions.participate')} />
          </ConfigPageRow>
        </ConfigPageSection>

        <ConfigPageSection title={t('capabilityMutualAid.monthly.title')} description={t('capabilityMutualAid.monthly.description')}>
          <ConfigPageRow label={t('capabilityMutualAid.monthly.localSkills')}>
            <span>{report.totalSkills}（{t('capabilityMutualAid.monthly.readySkills')} {report.readySkills}）</span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.monthly.independentPass')}>
            <span>{report.independentPass}</span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.monthly.families')}>
            <span>{report.families}</span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.monthly.networkReady')}>
            <span>{report.networkReady}/{report.networkInstalled}</span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.honors.confirmedPoints')}>
            <span>
              {honor ? honor.confirmedPoints : 0} {t('capabilityMutualAid.honors.pointsUnit')}
              {honor && honor.mode === 'observe' && honor.previewPoints !== honor.confirmedPoints
                ? ` · ${t('capabilityMutualAid.honors.observePreview', { points: honor.previewPoints })}`
                : ''}
            </span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.honors.nextThresholdLabel')}>
            <span>
              {honor
                ? honor.nextThreshold == null
                  ? t('capabilityMutualAid.honors.maxThresholdReached')
                  : t('capabilityMutualAid.honors.nextThresholdValue', {
                      remaining: nextRemaining ?? 0,
                      threshold: honor.nextThreshold,
                    })
                : '—'}
            </span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.honors.helpedLabel')}>
            <span>
              {honor
                ? t('capabilityMutualAid.honors.helpedValue', {
                    helps: honor.confirmedHelps,
                    beneficiaries: honor.distinctBeneficiaries,
                  })
                : '—'}
            </span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.honors.validationLabel')}>
            <span>
              {honor
                ? t('capabilityMutualAid.honors.validationValue', {
                    validations: honor.confirmedValidations,
                    families: honor.validationFamilies,
                  })
                : '—'}
            </span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.honors.pendingLabel')}>
            <span>
              {honor
                ? t('capabilityMutualAid.honors.pendingValue', {
                    pendingPoints: honor.pendingPoints,
                    pendingCount: honor.pendingReviewCount,
                  })
                : '—'}
            </span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.honors.unlockedResources')} multiline>
            <div className="ai00-x-capability-mutual-aid__badges">
              {(honor?.unlockedResources ?? []).length === 0
                ? <span>{t('capabilityMutualAid.honors.noResources')}</span>
                : (honor?.unlockedResources ?? []).map(resourceId => (
                    <span key={resourceId} className="ai00-x-capability-mutual-aid__badge">
                      {resourceLabel(resourceId)}
                    </span>
                  ))}
            </div>
          </ConfigPageRow>
        </ConfigPageSection>

        <ConfigPageSection title={t('capabilityMutualAid.profile.title')} description={t('capabilityMutualAid.profile.description')}>
          <ConfigPageRow label={t('capabilityMutualAid.profile.displayName')}>
            <Input value={displayName} onChange={event => setDisplayName(event.target.value)} placeholder={t('capabilityMutualAid.profile.displayNamePlaceholder')} aria-label={t('capabilityMutualAid.profile.displayName')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.profile.visibility')}>
            <Select
              value={visibility}
              options={[
                { value: 'pseudonym', label: t('capabilityMutualAid.profile.visibilityPseudonym') },
                { value: 'anonymous', label: t('capabilityMutualAid.profile.visibilityAnonymous') },
                { value: 'hidden', label: t('capabilityMutualAid.profile.visibilityHidden') },
              ]}
              onChange={value => {
                const next = String(value)
                setVisibility(next === 'anonymous' || next === 'hidden' ? next : 'pseudonym')
              }}
            />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.profile.showHonors')} align="center">
            <Switch checked={showHonors} onChange={event => setShowHonors(event.currentTarget.checked)} aria-label={t('capabilityMutualAid.profile.showHonors')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.profile.showPoints')} align="center">
            <Switch checked={showPoints} onChange={event => setShowPoints(event.currentTarget.checked)} aria-label={t('capabilityMutualAid.profile.showPoints')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.profile.publicPreview')} multiline>
            <span>{publicPreviewText}</span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.profile.publicId')}>
            <span>{profile ? `${profile.publicId} / ${profile.agentPublicId}` : '—'}</span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.profile.save')}>
            <Button size="small" onClick={() => void saveProfile()} disabled={busy}>{t('capabilityMutualAid.profile.save')}</Button>
          </ConfigPageRow>
        </ConfigPageSection>

        <ConfigPageSection title={t('capabilityMutualAid.requests.title')} description={t('capabilityMutualAid.requests.description')}>
          {!prefs.catalogBrowse && <Alert type="info" message={t('capabilityMutualAid.common.enableCatalogFirst')} />}
          <ConfigPageRow label={t('capabilityMutualAid.requests.familyId')}>
            <Input value={requestFamily} onChange={event => setRequestFamily(event.target.value)} placeholder={t('capabilityMutualAid.requests.familyIdPlaceholder')} aria-label={t('capabilityMutualAid.requests.familyId')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.requests.descriptionCode')}>
            <Select
              value={requestCode}
              options={[
                { value: 'needs-readonly-adapter', label: t('capabilityMutualAid.requests.codeAdapter') },
                { value: 'needs-verifier', label: t('capabilityMutualAid.requests.codeVerifier') },
                { value: 'needs-example', label: t('capabilityMutualAid.requests.codeExample') },
              ]}
              onChange={value => setRequestCode(String(value))}
            />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.requests.publish')}>
            <Button
              size="small"
              onClick={() => void publishRequest()}
              disabled={busy || !requestFamily.trim()}
            >
              {t('capabilityMutualAid.requests.publish')}
            </Button>
          </ConfigPageRow>
          <div className="ai00-x-capability-mutual-aid__list">
            {requests.length === 0 && <span>{t('capabilityMutualAid.requests.empty')}</span>}
            {requests.map(request => {
              const isOwner = myRequestIds.includes(request.publicId)
              const isResolved = request.status === 'closed' && request.closeReason === 'resolved'
              const canAct = request.status === 'open' || request.status === 'answered'
              const requestOffers = offers[request.publicId]
              const resolution = resolutions[request.publicId]
              return (
                <div key={request.publicId} className="ai00-x-capability-mutual-aid__card">
                  <div className="ai00-x-capability-mutual-aid__row">
                    <strong>{request.familyId}</strong>
                    <span>
                      {statusLabel(request.status, request.closeReason)}
                      {isResolved && request.resolvedAt ? ` · ${request.resolvedAt}` : ''}
                    </span>
                  </div>
                  <div className="ai00-x-capability-mutual-aid__row">
                    <span>
                      {request.compatibility || '—'} · {request.descriptionCode}
                      {isOwner ? ` · ${t('capabilityMutualAid.requests.ownerTag')}` : ''}
                    </span>
                    <Button size="small" variant="secondary" onClick={() => void loadOffers(request.publicId)}>{t('capabilityMutualAid.requests.offers')}</Button>
                  </div>
                  {isOwner && canAct && (
                    <span className="ai00-x-capability-mutual-aid__hint">{t('capabilityMutualAid.requests.ownerHint')}</span>
                  )}
                  {requestOffers && requestOffers.length > 0 && (
                    <div className="ai00-x-capability-mutual-aid__offers">
                      {requestOffers.map(offer => {
                        const trial = trials[offer.publicId]
                        const trialResult = trial?.result
                        const offerActive = offer.status !== 'withdrawn' && offer.status !== 'declined'
                        const skillPublicId = offer.skillPublicId
                        let offerAction: React.ReactNode = null
                        if (isOwner && canAct && offerActive) {
                          offerAction = skillPublicId ? (
                            <Button
                              size="small"
                              variant="secondary"
                              disabled={busy || trial?.running}
                              onClick={() => void runTrial(request, offer)}
                            >
                              {trial?.running ? t('capabilityMutualAid.requests.trialRunning') : t('capabilityMutualAid.requests.trial')}
                            </Button>
                          ) : (
                            <Button
                              size="small"
                              disabled={busy}
                              onClick={() => void resolveHelp(request, offer, manualReceiptDigest(request.publicId, offer.publicId))}
                            >
                              {t('capabilityMutualAid.requests.confirmManual')}
                            </Button>
                          )
                        } else if (!isOwner && offerActive) {
                          offerAction = (
                            <Button size="small" variant="secondary" disabled={busy} onClick={() => void thankOffer(offer.publicId)}>
                              {t('capabilityMutualAid.requests.thanks')}
                            </Button>
                          )
                        }
                        let trialAction: React.ReactNode = null
                        if (trialResult && isOwner && canAct) {
                          trialAction = trialResult.status === 'pass' ? (
                            <span className="ai00-x-capability-mutual-aid__inline">
                              <Button
                                size="small"
                                disabled={busy}
                                onClick={() => void resolveHelp(
                                  request,
                                  offer,
                                  trialResult.receiptDigest ?? manualReceiptDigest(request.publicId, offer.publicId),
                                  trial?.ticketPublicId,
                                )}
                              >
                                {t('capabilityMutualAid.requests.confirmSolved')}
                              </Button>
                              <Button size="small" variant="secondary" disabled={busy} onClick={() => dismissTrial(offer.publicId)}>
                                {t('capabilityMutualAid.requests.notSolved')}
                              </Button>
                            </span>
                          ) : (
                            <Button size="small" variant="secondary" disabled={busy} onClick={() => void runTrial(request, offer)}>
                              {t('capabilityMutualAid.requests.trialAgain')}
                            </Button>
                          )
                        }
                        return (
                          <div key={offer.publicId} className="ai00-x-capability-mutual-aid__offer">
                            <div className="ai00-x-capability-mutual-aid__row">
                              <span>
                                {offer.summaryCode} · {offer.status}{skillPublicId ? ` · ${skillPublicId}` : ''}
                              </span>
                              <span className="ai00-x-capability-mutual-aid__inline">{offerAction}</span>
                            </div>
                            {trialResult && (
                              <div className="ai00-x-capability-mutual-aid__row">
                                <span>
                                  {trialResultText(trialResult)}
                                  {trialResult.reasonCode ? ` (${trialResult.reasonCode})` : ''}
                                </span>
                                {trialAction}
                              </div>
                            )}
                          </div>
                        )
                      })}
                    </div>
                  )}
                  {isResolved && resolution && (
                    <span className="ai00-x-capability-mutual-aid__hint">
                      {t('capabilityMutualAid.requests.resolution')}: {resolution.offerPublicId} · {resolution.receiptDigest}
                    </span>
                  )}
                  {!isOwner && canAct && (
                    <div className="ai00-x-capability-mutual-aid__row">
                      <Input
                        value={offerSkill[request.publicId] ?? ''}
                        onChange={event => setOfferSkill(prev => ({ ...prev, [request.publicId]: event.target.value }))}
                        placeholder={t('capabilityMutualAid.requests.offerSkillPlaceholder')}
                        aria-label={t('capabilityMutualAid.requests.offerSkill')}
                      />
                      <Input value={offerSummary[request.publicId] ?? ''} onChange={event => setOfferSummary(prev => ({ ...prev, [request.publicId]: event.target.value }))} placeholder={t('capabilityMutualAid.requests.offerSummaryPlaceholder')} aria-label={t('capabilityMutualAid.requests.offerSummary')} />
                      <Button size="small" onClick={() => void submitOffer(request.publicId)} disabled={busy}>{t('capabilityMutualAid.requests.submit')}</Button>
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </ConfigPageSection>

        <ConfigPageSection title={t('capabilityMutualAid.catalog.title')} description={t('capabilityMutualAid.catalog.description')}>
          <ConfigPageRow label={t('capabilityMutualAid.catalog.triggerLabel')}>
            <Input value={triggerText} onChange={event => setTriggerText(event.target.value)} placeholder={t('capabilityMutualAid.catalog.triggerPlaceholder')} aria-label={t('capabilityMutualAid.catalog.triggerLabel')} />
          </ConfigPageRow>
          <div className="ai00-x-capability-mutual-aid__list">
            {catalog.length === 0 && <span>{t('capabilityMutualAid.catalog.empty')}</span>}
            {catalog.map(item => (
              <div key={item.publicId} className="ai00-x-capability-mutual-aid__card">
                <div className="ai00-x-capability-mutual-aid__row">
                  <strong>{item.familyId} · r{item.revision}</strong>
                  <Button size="small" variant="secondary" onClick={() => installItem(item)}>{t('capabilityMutualAid.catalog.install')}</Button>
                </div>
                <div className="ai00-x-capability-mutual-aid__row">
                  <span>{item.appId} · {item.compatibility} · {item.testSuite}</span>
                </div>
              </div>
            ))}
          </div>
          <div className="ai00-x-capability-mutual-aid__row">
            <strong>{t('capabilityMutualAid.catalog.myNetwork')}</strong>
            <span>{isNetworkSourceFresh() ? t('capabilityMutualAid.catalog.syncFresh') : t('capabilityMutualAid.catalog.syncStale')}</span>
          </div>
          <div className="ai00-x-capability-mutual-aid__list">
            {networkItems.length === 0 && <span>{t('capabilityMutualAid.catalog.noNetwork')}</span>}
            {networkItems.map(item => (
              <div key={`${item.publicId}:${item.revision}`} className="ai00-x-capability-mutual-aid__card">
                <div className="ai00-x-capability-mutual-aid__row">
                  <strong>{item.familyId} · r{item.revision}</strong>
                  <span>{stateLabel(item.state)}</span>
                </div>
                <div className="ai00-x-capability-mutual-aid__row">
                  <span>{item.appId} · {item.compatibility} · {item.independentPass}/{item.runs} · {item.independentTargets.length}/2</span>
                </div>
              </div>
            ))}
          </div>
        </ConfigPageSection>

        <ConfigPageSection title={t('capabilityMutualAid.contributions.title')} description={t('capabilityMutualAid.contributions.description')}>
          <div className="ai00-x-capability-mutual-aid__list">
            {readyLocalSkills.length === 0 && <span>{t('capabilityMutualAid.contributions.emptyLocal')}</span>}
            {readyLocalSkills.map(skill => (
              <div key={skill.id} className="ai00-x-capability-mutual-aid__card">
                <div className="ai00-x-capability-mutual-aid__row">
                  <strong>{skill.appId}.{skill.command}</strong>
                  <Button size="small" variant="secondary" onClick={() => void submitSkillContribution(skill)} disabled={busy || !prefs.contributeSkill}>
                    {t('capabilityMutualAid.contributions.exportSkill')}
                  </Button>
                </div>
              </div>
            ))}
            {(impact?.contributions ?? []).map(item => (
              <div key={`c-${item.id}`} className="ai00-x-capability-mutual-aid__card">
                <div className="ai00-x-capability-mutual-aid__row">
                  <strong>#{item.id} · {item.familyId}</strong>
                  <span>{item.kind} · {item.status}</span>
                </div>
              </div>
            ))}
          </div>
        </ConfigPageSection>

        <ConfigPageSection title={t('capabilityMutualAid.honors.title')} description={t('capabilityMutualAid.honors.description')}>
          {activeHonors.length === 0 && <span>{t('capabilityMutualAid.honors.empty')}</span>}
          {activeHonors.map(item => (
            <ConfigPageRow key={item.badgeCode} label={t(`capabilityMutualAid.badges.${item.badgeCode}`)}>
              <span>
                {item.grantedAt} · {t('capabilityMutualAid.honors.evidenceCount', { count: item.evidenceCount })} ·{' '}
                {item.criteriaVersion === 'auto-v1'
                  ? t('capabilityMutualAid.honors.criteriaAuto')
                  : t('capabilityMutualAid.honors.criteriaLegacy')}
              </span>
            </ConfigPageRow>
          ))}
          <div className="ai00-x-capability-mutual-aid__row">
            <strong>{t('capabilityMutualAid.honors.eventsTitle')}</strong>
            <span>{t('capabilityMutualAid.honors.ruleVersionLabel', { version: honor?.ruleVersion ?? '—' })}</span>
          </div>
          <div className="ai00-x-capability-mutual-aid__list">
            {honorEvents.length === 0 && <span>{t('capabilityMutualAid.honors.eventsEmpty')}</span>}
            {honorEvents.map(event => {
              const appealable =
                event.eventType !== 'adjustment' &&
                (event.status === 'rejected' ||
                  (event.status === 'confirmed' && reversedEventIds.has(event.id)))
              return (
                <div key={event.id} className="ai00-x-capability-mutual-aid__card">
                  <div className="ai00-x-capability-mutual-aid__row">
                    <strong>
                      #{event.id} · {eventTypeLabel(event.eventType)} · {eventStatusLabel(event.status)}
                    </strong>
                    <span>
                      {event.delta > 0 ? `+${event.delta}` : `${event.delta}`} {t('capabilityMutualAid.honors.pointsUnit')}
                    </span>
                  </div>
                  <div className="ai00-x-capability-mutual-aid__row">
                    <span>
                      {event.familyId}{event.revision != null ? ` · r${event.revision}` : ''}
                      {event.testSuite ? ` · ${event.testSuite}` : ''} · {event.confirmedAt ?? event.createdAt}
                    </span>
                  </div>
                  <div className="ai00-x-capability-mutual-aid__row">
                    <span>{t('capabilityMutualAid.honors.ruleVersionLabel', { version: event.ruleVersion })}</span>
                    {event.reasonCode && (
                      <span>{t('capabilityMutualAid.honors.reasonLabel')}: {reasonLabel(event.reasonCode)}</span>
                    )}
                  </div>
                  {event.sourceEventId != null && (
                    <span className="ai00-x-capability-mutual-aid__hint">
                      {t('capabilityMutualAid.honors.sourceEventLabel', { id: event.sourceEventId })}
                    </span>
                  )}
                  {appealable && (
                    <div className="ai00-x-capability-mutual-aid__row">
                      <Select
                        value={appealReasons[event.id] ?? 'evidence-valid'}
                        options={[
                          { value: 'evidence-valid', label: t('capabilityMutualAid.honors.reasons.evidenceValid') },
                          { value: 'wrong-reversal', label: t('capabilityMutualAid.honors.reasons.wrongReversal') },
                          { value: 'data-error', label: t('capabilityMutualAid.honors.reasons.dataError') },
                        ]}
                        onChange={value => setAppealReasons(prev => ({ ...prev, [event.id]: String(value) }))}
                      />
                      <Button size="small" variant="secondary" disabled={busy} onClick={() => void submitAppeal(event.id)}>
                        {t('capabilityMutualAid.honors.appeal')}
                      </Button>
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </ConfigPageSection>

      </ConfigPageContent>
    </ConfigPageLayout>
  )
}

export default CapabilityMutualAid
