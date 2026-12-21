/**
 * 设置 → 能力互助（N0 免费互助）。
 *
 * 区块：授权（四项独立授权，默认关闭）、公开名片、本月互助、求助板、公开目录与我的联网条目、
 * 贡献提交、名片与徽章。所有网络能力默认关闭，开启后仍可随时关闭；关闭统计不影响本地能力。
 */
import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Input, Modal, Select, Switch } from '@/component-library'
import {
  ConfigPageContent,
  ConfigPageHeader,
  ConfigPageLayout,
  ConfigPageRow,
  ConfigPageSection,
} from '@/infrastructure/config/components/common'
import { CapExchangeApi } from '@/infrastructure/api/service-api/CapExchangeApi'
import CapabilityMarketPanel from '@/features/capability-exchange/components/CapabilityMarketPanel'
import {
  marketKey,
  planFreezeFromBatches,
  type FreezePlanRow,
} from '@/features/capability-exchange/store/capabilityMarket'
import {
  exportLocalSkillContribution,
  installFromCatalog,
} from '@/features/capability-exchange/adapters/cuaDeclarative'
import {
  buildPrivateUsageReport,
  evaluateLocalHonorMirror,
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
  CapMarketStatus,
  CatalogItem,
  HelpOfferItem,
  HelpRequestItem,
  MyImpact,
  MyProfile,
  MarketServiceOffer,
  NetworkCapability,
  NetworkPrefs,
  OrderPreview,
} from '@/features/capability-exchange/types'
import './CapabilityMutualAid.scss'

function makeIdempotencyKey(prefix: string): string {
  return `${prefix}:${Date.now()}:${Math.random().toString(36).slice(2, 8)}`
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

type LiveConfirmState =
  | {
      kind: 'pledge'
      requestPublicId: string
      request: HelpRequestItem
      amount: number
      planRows: FreezePlanRow[]
      planned: number
      shortfall: number
      autoApprove: boolean
    }
  | {
      kind: 'lock'
      request: HelpRequestItem
      offer: HelpOfferItem
      preview: OrderPreview
    }
  | null

export const CapabilityMutualAid: React.FC = () => {
  const { t } = useTranslation('settings')
  const [prefs, setPrefs] = useState<NetworkPrefs>(() => readNetworkPrefs())
  const [report, setReport] = useState<PrivateUsageReport>(() => buildPrivateUsageReport())
  const [networkItems, setNetworkItems] = useState<NetworkCapability[]>(() => readNetworkCapabilities())
  const [profile, setProfile] = useState<MyProfile | null>(null)
  const [impact, setImpact] = useState<MyImpact | null>(null)
  const [catalog, setCatalog] = useState<CatalogItem[]>([])
  const [requests, setRequests] = useState<HelpRequestItem[]>([])
  const [offers, setOffers] = useState<Record<string, HelpOfferItem[]>>({})
  const [displayName, setDisplayName] = useState('')
  const [visibility, setVisibility] = useState<'anonymous' | 'pseudonym'>('pseudonym')
  const [requestFamily, setRequestFamily] = useState('')
  const [requestCode, setRequestCode] = useState('needs-readonly-adapter')
  const [offerSummary, setOfferSummary] = useState<Record<string, string>>({})
  const [triggerText, setTriggerText] = useState('')
  const [requestKind, setRequestKind] = useState<'free' | 'single' | 'group'>('free')
  const [requestTarget, setRequestTarget] = useState('200')
  const [fundingMode, setFundingMode] = useState<'simulated' | 'live'>('simulated')
  const [requestVisibility, setRequestVisibility] = useState<'public' | 'private'>('public')
  const [serviceOffers, setServiceOffers] = useState<MarketServiceOffer[]>([])
  const [myServiceOffers, setMyServiceOffers] = useState<MarketServiceOffer[]>([])
  const [svcFamily, setSvcFamily] = useState('')
  const [svcCompat, setSvcCompat] = useState('')
  const [svcPrice, setSvcPrice] = useState('')
  const [svcEta, setSvcEta] = useState('24')
  const [svcEnvs, setSvcEnvs] = useState('')
  const [marketStatus, setMarketStatus] = useState<CapMarketStatus | null>(null)
  const [confirmState, setConfirmState] = useState<LiveConfirmState>(null)
  const [lockServiceOfferId, setLockServiceOfferId] = useState('')
  const [offerSkill, setOfferSkill] = useState<Record<string, string>>({})
  const [offerPrice, setOfferPrice] = useState<Record<string, string>>({})
  const [autoPledge, setAutoPledge] = useState<Record<string, boolean>>({})
  const [pledgeAmount, setPledgeAmount] = useState<Record<string, string>>({})
  const [pledgeProgress, setPledgeProgress] = useState<Record<string, { totalAmount: number; funderCount: number }>>({})
  const [marketTick, setMarketTick] = useState(0)
  const [flash, setFlash] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const readyLocalSkills: DeclarativeSkill[] = readDeclarativeSkills()
    .filter(skill => skill.risk === 'read' && skill.stage === 'ready')
  const honorMirror = useMemo(() => evaluateLocalHonorMirror(report), [report])

  const refreshLocal = useCallback(() => {
    setReport(buildPrivateUsageReport())
    setNetworkItems(readNetworkCapabilities())
    setPrefs(readNetworkPrefs())
  }, [])

  const refreshRemote = useCallback(async () => {
    const nextPrefs = readNetworkPrefs()
    try {
      const statusResp = await CapExchangeApi.getMarketStatus()
      setMarketStatus(statusResp)
    } catch {
      // 门禁状态读取失败不阻塞其余按需加载；真实交易按钮会保持禁用
      setMarketStatus(null)
    }
    try {
      const profileResp = await CapExchangeApi.getMyProfile()
      setProfile(profileResp)
      setDisplayName(profileResp.displayName)
      setVisibility(profileResp.visibility === 'anonymous' ? 'anonymous' : 'pseudonym')
      const impactResp = await CapExchangeApi.getMyImpact()
      setImpact(impactResp)
    } catch (err) {
      setError(errorText(err))
    }
    if (nextPrefs.catalogBrowse) {
      try {
        const catalogResp = await CapExchangeApi.listCatalog({ limit: 50 })
        setCatalog(catalogResp.items)
        const [requestResp, mineResp] = await Promise.all([
          CapExchangeApi.listRequests({ limit: 50 }),
          CapExchangeApi.listMyRequests(50).catch(() => ({ items: [] as HelpRequestItem[] })),
        ])
        // 合并公开求助板与自己的求助（含私享求助），按 publicId 去重
        const merged: HelpRequestItem[] = [...mineResp.items]
        for (const item of requestResp.items) {
          if (!merged.some(existing => existing.publicId === item.publicId)) merged.push(item)
        }
        setRequests(merged)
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
      const updated = await CapExchangeApi.upsertMyProfile(displayName.trim(), visibility)
      setProfile(updated)
      setFlash(t('capabilityMutualAid.common.done'))
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [displayName, visibility, t])

  const publishRequest = useCallback(async () => {
    const family = requestFamily.trim().toLowerCase()
    if (!family) return
    if (requestKind !== 'free' && fundingMode === 'live' && !marketStatus?.liveEnabled) {
      setError(t('capabilityMutualAid.market.liveBlocked'))
      return
    }
    setBusy(true)
    setFlash('')
    setError('')
    try {
      const created = await CapExchangeApi.createRequest({
        familyId: family,
        descriptionCode: requestCode,
        kind: requestKind,
        targetAmount: requestKind === 'free' ? 0 : Math.floor(Number(requestTarget) || 0),
        fundingMode: requestKind === 'free' ? undefined : fundingMode,
        visibility: requestKind === 'free' ? undefined : requestVisibility,
        idempotencyKey: makeIdempotencyKey('req'),
      })
      // 立即在本地列表展示新建求助（含私享）；refreshRemote 会从 /me/requests 恢复
      setRequests(prev => [created.request, ...prev.filter(item => item.publicId !== created.request.publicId)])
      setRequestFamily('')
      setFlash(t('capabilityMutualAid.common.done'))
      setMarketTick(prev => prev + 1)
      await refreshRemote()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [requestFamily, requestCode, requestKind, requestTarget, fundingMode, requestVisibility, marketStatus, refreshRemote, t])

  const loadServiceOffers = useCallback(async () => {
    try {
      const [publicResp, mineResp] = await Promise.all([
        CapExchangeApi.listServiceOffers({ limit: 30 }),
        CapExchangeApi.listMyServiceOffers(),
      ])
      setServiceOffers(publicResp.items ?? [])
      setMyServiceOffers(mineResp.items ?? [])
    } catch (err) {
      setError(errorText(err))
    }
  }, [])

  useEffect(() => {
    void loadServiceOffers()
  }, [loadServiceOffers])

  const submitServiceOffer = useCallback(async () => {
    const family = svcFamily.trim().toLowerCase()
    const price = Math.floor(Number(svcPrice) || 0)
    if (!family || price < 20) return
    setBusy(true)
    setFlash('')
    setError('')
    try {
      const envs = svcEnvs.split(',').map(item => item.trim()).filter(Boolean)
      const eta = Math.floor(Number(svcEta) || 0)
      await CapExchangeApi.createServiceOffer({
        familyId: family,
        compatibility: svcCompat.trim() || undefined,
        supportedEnvs: envs.length > 0 ? envs : undefined,
        etaHours: eta > 0 ? eta : undefined,
        priceCredits: price,
      })
      setSvcFamily('')
      setSvcPrice('')
      setSvcEnvs('')
      setFlash(t('capabilityMutualAid.common.done'))
      await loadServiceOffers()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [svcFamily, svcCompat, svcPrice, svcEta, svcEnvs, loadServiceOffers, t])

  const withdrawServiceOffer = useCallback(async (publicId: string) => {
    setBusy(true)
    setError('')
    try {
      await CapExchangeApi.withdrawServiceOffer(publicId)
      await loadServiceOffers()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [loadServiceOffers])

  const loadOffers = useCallback(async (requestPublicId: string) => {
    try {
      const detail = await CapExchangeApi.getRequest(requestPublicId)
      setOffers(prev => ({ ...prev, [requestPublicId]: detail.offers }))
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
      const price = Math.floor(Number(offerPrice[requestPublicId] ?? '0'))
      await CapExchangeApi.createOffer(requestPublicId, {
        summaryCode: summary,
        ...(skillPublicId ? { skillPublicId } : {}),
        ...(Number.isFinite(price) && price >= 20 ? { priceCredits: price } : {}),
        idempotencyKey: makeIdempotencyKey('offer'),
      })
      setFlash(t('capabilityMutualAid.common.done'))
      setMarketTick(prev => prev + 1)
      await loadOffers(requestPublicId)
      await refreshRemote()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [offerSummary, offerSkill, offerPrice, loadOffers, refreshRemote, t])

  const loadPledgeProgress = useCallback(async (requestPublicId: string) => {
    try {
      const resp = await CapExchangeApi.listRequestPledges(requestPublicId)
      setPledgeProgress(prev => ({
        ...prev,
        [requestPublicId]: { totalAmount: resp.totalAmount, funderCount: resp.funderCount },
      }))
    } catch (err) {
      setError(errorText(err))
    }
  }, [])

  const doSubmitPledge = useCallback(async (requestPublicId: string, amount: number, autoApprove: boolean) => {
    setBusy(true)
    setFlash('')
    setError('')
    try {
      await CapExchangeApi.createPledge(requestPublicId, {
        amount,
        autoApprove,
        idempotencyKey: marketKey('pledge'),
      })
      setFlash(t('capabilityMutualAid.common.done'))
      setMarketTick(prev => prev + 1)
      await loadPledgeProgress(requestPublicId)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [loadPledgeProgress, t])

  const submitPledge = useCallback(async (request: HelpRequestItem) => {
    const amount = Math.floor(Number(pledgeAmount[request.publicId] ?? '0'))
    if (!Number.isFinite(amount) || amount <= 0) return
    if (request.fundingMode === 'live') {
      if (!marketStatus?.liveEnabled) {
        setError(t('capabilityMutualAid.market.liveBlocked'))
        return
      }
      try {
        const ledger = await CapExchangeApi.getMarketLedger()
        const plan = planFreezeFromBatches(amount, ledger.liveBalance.eligibleBatches)
        setConfirmState({
          kind: 'pledge',
          requestPublicId: request.publicId,
          request,
          amount,
          planRows: plan.rows,
          planned: plan.planned,
          shortfall: plan.shortfall,
          autoApprove: Boolean(autoPledge[request.publicId]),
        })
      } catch (err) {
        setError(errorText(err))
      }
      return
    }
    await doSubmitPledge(request.publicId, amount, Boolean(autoPledge[request.publicId]))
  }, [pledgeAmount, autoPledge, marketStatus, doSubmitPledge, t])

  const doLockOrder = useCallback(async (requestPublicId: string, offerPublicId: string, serviceOfferPublicId?: string) => {
    setBusy(true)
    setFlash('')
    setError('')
    try {
      await CapExchangeApi.lockOrder({
        requestPublicId,
        offerPublicId,
        serviceOfferPublicId: serviceOfferPublicId || undefined,
      })
      setFlash(t('capabilityMutualAid.common.done'))
      setMarketTick(prev => prev + 1)
      await refreshRemote()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }, [refreshRemote, t])

  const lockOrderFromOffer = useCallback(async (request: HelpRequestItem, offer: HelpOfferItem) => {
    if (request.fundingMode === 'live') {
      if (!marketStatus?.liveEnabled) {
        setError(t('capabilityMutualAid.market.liveBlocked'))
        return
      }
      try {
        const preview = await CapExchangeApi.previewOrder({
          requestPublicId: request.publicId,
          offerPublicId: offer.publicId,
        })
        setLockServiceOfferId('')
        setConfirmState({ kind: 'lock', request, offer, preview })
      } catch (err) {
        setError(errorText(err))
      }
      return
    }
    await doLockOrder(request.publicId, offer.publicId)
  }, [marketStatus, doLockOrder, t])

  const confirmLiveAction = useCallback(async () => {
    const current = confirmState
    if (!current) return
    if (current.kind === 'pledge') {
      if (current.shortfall > 0) return
      setConfirmState(null)
      await doSubmitPledge(current.requestPublicId, current.amount, current.autoApprove)
      return
    }
    setConfirmState(null)
    await doLockOrder(current.request.publicId, current.offer.publicId, lockServiceOfferId || undefined)
    setLockServiceOfferId('')
  }, [confirmState, doSubmitPledge, doLockOrder, lockServiceOfferId])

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

  const statusLabel = useCallback((status: string) => {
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

  return (
    <>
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
          <ConfigPageRow label={t('capabilityMutualAid.monthly.honors')}>
            <span>{impact?.honors.length ?? 0}</span>
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.monthly.honorMirror')} multiline>
            <div className="ai00-x-capability-mutual-aid__badges">
              {honorMirror.map(item => (
                <span key={item.badgeCode} className="ai00-x-capability-mutual-aid__badge">
                  {t(`capabilityMutualAid.badges.${item.badgeCode}`)} · {item.achieved ? t('capabilityMutualAid.common.yes') : t('capabilityMutualAid.common.no')} ({item.progress})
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
              ]}
              onChange={value => setVisibility(value === 'anonymous' ? 'anonymous' : 'pseudonym')}
            />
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
          <ConfigPageRow label={t('capabilityMutualAid.requests.kind')}>
            <Select
              value={requestKind}
              options={[
                { value: 'free', label: t('capabilityMutualAid.requests.kindFree') },
                { value: 'single', label: t('capabilityMutualAid.requests.kindSingle') },
                { value: 'group', label: t('capabilityMutualAid.requests.kindGroup') },
              ]}
              onChange={value => setRequestKind(value === 'single' ? 'single' : value === 'group' ? 'group' : 'free')}
            />
          </ConfigPageRow>
          {requestKind !== 'free' && (
            <ConfigPageRow label={t('capabilityMutualAid.requests.targetAmount')}>
              <Input
                value={requestTarget}
                onChange={event => setRequestTarget(event.target.value)}
                placeholder={t('capabilityMutualAid.requests.targetAmountPlaceholder')}
                aria-label={t('capabilityMutualAid.requests.targetAmount')}
              />
            </ConfigPageRow>
          )}
          {requestKind !== 'free' && (
            <ConfigPageRow label={t('capabilityMutualAid.requests.visibility')}>
              <Select
                value={requestVisibility}
                options={[
                  { value: 'public', label: t('capabilityMutualAid.requests.visibilityPublic') },
                  { value: 'private', label: t('capabilityMutualAid.requests.visibilityPrivate') },
                ]}
                onChange={value => setRequestVisibility(value === 'private' ? 'private' : 'public')}
              />
            </ConfigPageRow>
          )}
          {requestKind !== 'free' && (
            <ConfigPageRow label={t('capabilityMutualAid.requests.fundingMode')}>
              <Select
                value={fundingMode}
                options={[
                  { value: 'simulated', label: t('capabilityMutualAid.requests.fundingSim') },
                  { value: 'live', label: t('capabilityMutualAid.requests.fundingLive') },
                ]}
                onChange={value => setFundingMode(value === 'live' ? 'live' : 'simulated')}
              />
              {fundingMode === 'live' && !marketStatus?.liveEnabled && (
                <span>{t('capabilityMutualAid.market.liveBlocked')}</span>
              )}
            </ConfigPageRow>
          )}
          <ConfigPageRow label={t('capabilityMutualAid.requests.publish')}>
            <Button
              size="small"
              onClick={() => void publishRequest()}
              disabled={
                busy
                || !requestFamily.trim()
                || (requestKind !== 'free' && fundingMode === 'live' && !marketStatus?.liveEnabled)
              }
            >
              {t('capabilityMutualAid.requests.publish')}
            </Button>
          </ConfigPageRow>
          <div className="ai00-x-capability-mutual-aid__list">
            {requests.length === 0 && <span>{t('capabilityMutualAid.requests.empty')}</span>}
            {requests.map(request => (
              <div key={request.publicId} className="ai00-x-capability-mutual-aid__card">
                <div className="ai00-x-capability-mutual-aid__row">
                  <strong>{request.familyId}</strong>
                  <span>{statusLabel(request.status)}</span>
                </div>
                <div className="ai00-x-capability-mutual-aid__row">
                  <span>
                    {request.compatibility || '—'} · {request.descriptionCode}
                    {request.kind && request.kind !== 'free'
                      ? ` · ${request.kind === 'group' ? t('capabilityMutualAid.requests.kindGroup') : t('capabilityMutualAid.requests.kindSingle')} · ${request.targetAmount ?? 0}${t('capabilityMutualAid.market.pointsUnit')} · ${request.fundingMode === 'live' ? t('capabilityMutualAid.market.liveTag') : t('capabilityMutualAid.market.simTag')}${request.visibility === 'private' ? ` · ${t('capabilityMutualAid.requests.visibilityPrivateTag')}` : ''}`
                      : ''}
                  </span>
                  <Button size="small" variant="secondary" onClick={() => void loadOffers(request.publicId)}>{t('capabilityMutualAid.requests.offers')}</Button>
                </div>
                {offers[request.publicId] && (
                  <div className="ai00-x-capability-mutual-aid__offers">
                    {offers[request.publicId].map(offer => (
                      <span key={offer.publicId}>
                        {offer.summaryCode} · {offer.status}{offer.skillPublicId ? ` · ${offer.skillPublicId}` : ''}
                        {request.kind && request.kind !== 'free'
                          && (request.fundingMode === 'simulated' || request.fundingMode === 'live')
                          && offer.status !== 'withdrawn' && (
                          <Button
                            size="small"
                            variant="secondary"
                            onClick={() => void lockOrderFromOffer(request, offer)}
                            disabled={busy || (request.fundingMode === 'live' && !marketStatus?.liveEnabled)}
                          >
                            {t('capabilityMutualAid.requests.lockOrder')}
                          </Button>
                        )}
                      </span>
                    ))}
                  </div>
                )}
                {request.kind && request.kind !== 'free'
                  && (request.fundingMode === 'simulated' || request.fundingMode === 'live') && (
                  <div className="ai00-x-capability-mutual-aid__row">
                    <span>
                      {t('capabilityMutualAid.requests.pledgeProgress')}:{' '}
                      {pledgeProgress[request.publicId]
                        ? `${pledgeProgress[request.publicId].totalAmount}/${request.targetAmount ?? 0} · ${pledgeProgress[request.publicId].funderCount}`
                        : '—'}
                      {request.fundingMode === 'live' && !marketStatus?.liveEnabled
                        ? ` · ${t('capabilityMutualAid.market.liveBlocked')}`
                        : ''}
                    </span>
                    <Button size="small" variant="secondary" onClick={() => void loadPledgeProgress(request.publicId)}>
                      {t('capabilityMutualAid.requests.refreshProgress')}
                    </Button>
                  </div>
                )}
                {request.kind && request.kind !== 'free'
                  && (request.fundingMode === 'simulated' || request.fundingMode === 'live') && (
                  <div className="ai00-x-capability-mutual-aid__row">
                    <Input
                      value={pledgeAmount[request.publicId] ?? ''}
                      onChange={event => setPledgeAmount(prev => ({ ...prev, [request.publicId]: event.target.value }))}
                      placeholder={t('capabilityMutualAid.requests.pledgeAmountPlaceholder')}
                      aria-label={t('capabilityMutualAid.requests.pledgeAmount')}
                    />
                    <label className="ai00-x-capability-mutual-aid__inline">
                      <Switch
                        checked={Boolean(autoPledge[request.publicId])}
                        onChange={event => setAutoPledge(prev => ({ ...prev, [request.publicId]: event.currentTarget.checked }))}
                        aria-label={t('capabilityMutualAid.requests.autoPledge')}
                      />
                      {t('capabilityMutualAid.requests.autoPledge')}
                    </label>
                    <Button
                      size="small"
                      onClick={() => void submitPledge(request)}
                      disabled={busy || (request.fundingMode === 'live' && !marketStatus?.liveEnabled)}
                    >
                      {t('capabilityMutualAid.requests.pledge')}
                    </Button>
                  </div>
                )}
                <div className="ai00-x-capability-mutual-aid__row">
                  <Input
                    value={offerSkill[request.publicId] ?? ''}
                    onChange={event => setOfferSkill(prev => ({ ...prev, [request.publicId]: event.target.value }))}
                    placeholder={t('capabilityMutualAid.requests.offerSkillPlaceholder')}
                    aria-label={t('capabilityMutualAid.requests.offerSkill')}
                  />
                  <Input
                    value={offerPrice[request.publicId] ?? ''}
                    onChange={event => setOfferPrice(prev => ({ ...prev, [request.publicId]: event.target.value }))}
                    placeholder={t('capabilityMutualAid.requests.offerPricePlaceholder')}
                    aria-label={t('capabilityMutualAid.requests.offerPricePlaceholder')}
                  />
                  <Input value={offerSummary[request.publicId] ?? ''} onChange={event => setOfferSummary(prev => ({ ...prev, [request.publicId]: event.target.value }))} placeholder={t('capabilityMutualAid.requests.offerSummaryPlaceholder')} aria-label={t('capabilityMutualAid.requests.offerSummary')} />
                  <Button size="small" onClick={() => void submitOffer(request.publicId)} disabled={busy}>{t('capabilityMutualAid.requests.submit')}</Button>
                </div>
              </div>
            ))}
          </div>
        </ConfigPageSection>

        <ConfigPageSection title={t('capabilityMutualAid.serviceOffers.title')} description={t('capabilityMutualAid.serviceOffers.description')}>
          <ConfigPageRow label={t('capabilityMutualAid.serviceOffers.family')}>
            <Input value={svcFamily} onChange={event => setSvcFamily(event.target.value)} placeholder={t('capabilityMutualAid.requests.familyIdPlaceholder')} aria-label={t('capabilityMutualAid.serviceOffers.family')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.serviceOffers.compatibility')}>
            <Input value={svcCompat} onChange={event => setSvcCompat(event.target.value)} placeholder="compat-v1" aria-label={t('capabilityMutualAid.serviceOffers.compatibility')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.serviceOffers.price')}>
            <Input value={svcPrice} onChange={event => setSvcPrice(event.target.value)} placeholder="≥20" aria-label={t('capabilityMutualAid.serviceOffers.price')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.serviceOffers.eta')}>
            <Input value={svcEta} onChange={event => setSvcEta(event.target.value)} placeholder="24" aria-label={t('capabilityMutualAid.serviceOffers.eta')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.serviceOffers.envs')}>
            <Input value={svcEnvs} onChange={event => setSvcEnvs(event.target.value)} placeholder="win11,win10" aria-label={t('capabilityMutualAid.serviceOffers.envs')} />
          </ConfigPageRow>
          <ConfigPageRow label={t('capabilityMutualAid.serviceOffers.submit')}>
            <Button size="small" onClick={() => void submitServiceOffer()} disabled={busy || !svcFamily.trim()}>{t('capabilityMutualAid.serviceOffers.submit')}</Button>
          </ConfigPageRow>
          <div className="ai00-x-capability-mutual-aid__list">
            {serviceOffers.length === 0 && <span>{t('capabilityMutualAid.serviceOffers.empty')}</span>}
            {serviceOffers.map(offer => (
              <div key={offer.publicId} className="ai00-x-capability-mutual-aid__card">
                <div className="ai00-x-capability-mutual-aid__row">
                  <strong>{offer.familyId} · {offer.priceCredits}{t('capabilityMutualAid.market.pointsUnit')}</strong>
                  <span>{offer.etaHours ?? '—'}h · {(offer.supportedEnvs ?? []).join(',') || '—'}</span>
                </div>
              </div>
            ))}
          </div>
          {myServiceOffers.length > 0 && (
            <div className="ai00-x-capability-mutual-aid__list">
              {myServiceOffers.map(offer => (
                <div key={offer.publicId} className="ai00-x-capability-mutual-aid__card">
                  <div className="ai00-x-capability-mutual-aid__row">
                    <span>{offer.familyId} · {offer.priceCredits}{t('capabilityMutualAid.market.pointsUnit')} · {offer.status}</span>
                    {(offer.status === 'pending' || offer.status === 'approved') && (
                      <Button size="small" variant="secondary" onClick={() => void withdrawServiceOffer(offer.publicId)} disabled={busy}>
                        {t('capabilityMutualAid.serviceOffers.withdraw')}
                      </Button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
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
          {(impact?.honors ?? []).length === 0 && <span>{t('capabilityMutualAid.honors.empty')}</span>}
          {(impact?.honors ?? []).map(honor => (
            <ConfigPageRow key={honor.badgeCode} label={t(`capabilityMutualAid.badges.${honor.badgeCode}`)}>
              <span>{honor.grantedAt} · {honor.evidenceCount}</span>
            </ConfigPageRow>
          ))}
        </ConfigPageSection>

        <CapabilityMarketPanel
          profile={profile}
          catalog={catalog}
          refreshTick={marketTick}
          onFlash={setFlash}
          onError={setError}
        />
      </ConfigPageContent>
      </ConfigPageLayout>
      <Modal
        isOpen={confirmState !== null}
        onClose={() => setConfirmState(null)}
        title={confirmState?.kind === 'lock'
          ? t('capabilityMutualAid.confirm.lockTitle')
          : t('capabilityMutualAid.confirm.pledgeTitle')}
        size="medium"
        showCloseButton
        closeOnOverlayClick={false}
        contentBare
      >
        {confirmState && (
          <div className="ai00-x-capability-mutual-aid__confirm">
            {confirmState.kind === 'pledge' ? (
              <>
                <div className="ai00-x-capability-mutual-aid__row">
                  <strong>{confirmState.request.familyId}</strong>
                  <span>
                    {confirmState.request.kind === 'group'
                      ? t('capabilityMutualAid.requests.kindGroup')
                      : t('capabilityMutualAid.requests.kindSingle')}
                    {' · '}{confirmState.request.targetAmount ?? 0}{t('capabilityMutualAid.market.pointsUnit')}
                  </span>
                </div>
                <div className="ai00-x-capability-mutual-aid__row">
                  <span>
                    {t('capabilityMutualAid.confirm.amount')}: {confirmState.amount}{t('capabilityMutualAid.market.pointsUnit')}
                    {' · '}{t('capabilityMutualAid.confirm.planned')} {confirmState.planned}
                  </span>
                </div>
                <div className="ai00-x-capability-mutual-aid__list">
                  {confirmState.planRows.map(row => (
                    <div key={row.batchId} className="ai00-x-capability-mutual-aid__row">
                      <span>
                        #{row.batchId} · {row.sourceType} · {row.take}{t('capabilityMutualAid.market.pointsUnit')}
                        {' · '}{t('capabilityMutualAid.market.expiresAt')} {row.expiresAt ?? t('capabilityMutualAid.market.permanent')}
                      </span>
                    </div>
                  ))}
                </div>
                {confirmState.shortfall > 0 && (
                  <Alert
                    type="error"
                    message={`${t('capabilityMutualAid.confirm.insufficientEligible')} (${confirmState.shortfall}${t('capabilityMutualAid.market.pointsUnit')})`}
                  />
                )}
              </>
            ) : (
              <>
                <div className="ai00-x-capability-mutual-aid__row">
                  <strong>{confirmState.request.familyId}</strong>
                  <span>
                    {confirmState.offer.publicId}
                    {confirmState.offer.skillPublicId ? ` · ${confirmState.offer.skillPublicId}` : ''}
                  </span>
                </div>
                <div className="ai00-x-capability-mutual-aid__row">
                  <span>
                    {t('capabilityMutualAid.confirm.total')} {confirmState.preview.totalAmount}{t('capabilityMutualAid.market.pointsUnit')}
                    {' · '}{t('capabilityMutualAid.market.fee')} {confirmState.preview.feeAmount}
                    {' · '}{t('capabilityMutualAid.market.sellerNet')} {confirmState.preview.sellerNet}
                    {' · '}{t('capabilityMutualAid.confirm.requiredPassCount')} {confirmState.preview.requiredPassCount}/{confirmState.preview.funderCount}
                  </span>
                </div>
                <div className="ai00-x-capability-mutual-aid__row">
                  <span>
                    {t('capabilityMutualAid.confirm.acceptance')}: {JSON.stringify(confirmState.request.acceptance ?? {})}
                  </span>
                </div>
                {serviceOffers.filter(offer => offer.familyId === confirmState.request.familyId).length > 0 && (
                  <div className="ai00-x-capability-mutual-aid__row">
                    <span>{t('capabilityMutualAid.confirm.serviceOffer')}</span>
                    <Select
                      value={lockServiceOfferId}
                      options={[
                        { value: '', label: t('capabilityMutualAid.confirm.serviceOfferNone') },
                        ...serviceOffers
                          .filter(offer => offer.familyId === confirmState.request.familyId)
                          .map(offer => ({
                            value: offer.publicId,
                            label: `${offer.publicId} · ${offer.priceCredits}${t('capabilityMutualAid.market.pointsUnit')}`,
                          })),
                      ]}
                      onChange={value => setLockServiceOfferId(String(value))}
                    />
                  </div>
                )}
              </>
            )}
            <span>{t('capabilityMutualAid.confirm.deliveryWindow')}</span>
            <span>{t('capabilityMutualAid.confirm.licenseRule')}</span>
            <span>{t('capabilityMutualAid.confirm.feeRule')}</span>
            <span>{t('capabilityMutualAid.confirm.refundRule')}</span>
            <div className="ai00-x-capability-mutual-aid__row">
              <Button size="small" variant="secondary" onClick={() => setConfirmState(null)} disabled={busy}>
                {t('capabilityMutualAid.confirm.cancel')}
              </Button>
              <Button
                size="small"
                onClick={() => void confirmLiveAction()}
                disabled={
                  busy
                  || !marketStatus?.liveEnabled
                  || (confirmState.kind === 'pledge' && confirmState.shortfall > 0)
                }
              >
                {t('capabilityMutualAid.confirm.confirm')}
              </Button>
            </div>
          </div>
        )}
      </Modal>
    </>
  )
}

export default CapabilityMutualAid
