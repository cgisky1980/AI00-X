/**
 * N1 模拟市场面板（不可消费测试值）：授权、模拟余额、订单详情、交付/验收/争议/申诉、凭证。
 * 所有状态迁移与计价由服务端计算，客户端只做展示与发起请求。
 */
import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Input, Switch } from '@/component-library'
import {
  ConfigPageRow,
  ConfigPageSection,
} from '@/infrastructure/config/components/common'
import { CapExchangeApi } from '@/infrastructure/api/service-api/CapExchangeApi'
import { marketKey, simEvidenceDigest } from '@/features/capability-exchange/store/capabilityMarket'
import type {
  CatalogItem,
  MarketLedger,
  MarketMandate,
  MarketOrderDetail,
  MarketPrivateGrant,
  MarketServiceCharge,
  MyProfile,
} from '@/features/capability-exchange/types'

interface Props {
  profile: MyProfile | null
  catalog: CatalogItem[]
  /** 父组件在求助/提议/锁单变化后自增，触发订单与账本刷新 */
  refreshTick: number
  onFlash: (message: string) => void
  onError: (message: string) => void
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

const CapabilityMarketPanel: React.FC<Props> = ({ profile, catalog, refreshTick, onFlash, onError }) => {
  const { t } = useTranslation('settings')
  const [ledger, setLedger] = useState<MarketLedger | null>(null)
  const [mandates, setMandates] = useState<MarketMandate[]>([])
  const [maxPerOrder, setMaxPerOrder] = useState('50')
  const [allowGroupBuy, setAllowGroupBuy] = useState(false)
  const [autoApprove, setAutoApprove] = useState(false)
  const [reviewEnv, setReviewEnv] = useState<Record<string, string>>({})
  const [detail, setDetail] = useState<MarketOrderDetail | null>(null)
  const [receipt, setReceipt] = useState<Record<string, unknown> | null>(null)
  const [grants, setGrants] = useState<MarketPrivateGrant[]>([])
  const [grantMemberId, setGrantMemberId] = useState('')
  const [splitBeneficiary, setSplitBeneficiary] = useState('')
  const [splitBps, setSplitBps] = useState('3000')
  const [myCharges, setMyCharges] = useState<MarketServiceCharge[]>([])
  const [busy, setBusy] = useState<string | null>(null)

  const activeMandate = useMemo(
    () => mandates.find(item => item.status === 'active') ?? null,
    [mandates],
  )

  const reload = useCallback(async () => {
    try {
      const [mandateResp, ledgerResp, chargeResp] = await Promise.all([
        CapExchangeApi.listMandates(),
        CapExchangeApi.getMarketLedger(),
        CapExchangeApi.getMyServiceCharges(),
      ])
      setMandates(mandateResp.items)
      setLedger(ledgerResp)
      setMyCharges(chargeResp.items ?? [])
    } catch (err) {
      onError(errorText(err))
    }
  }, [onError])

  useEffect(() => {
    const timer = setTimeout(() => {
      void reload()
    }, 0)
    return () => clearTimeout(timer)
  }, [reload, refreshTick])

  useEffect(() => {
    const active = mandates.find(item => item.status === 'active')
    if (active) {
      setMaxPerOrder(String(active.maxPerOrder))
      setAllowGroupBuy(active.allowGroupBuy)
      setAutoApprove(Boolean(active.autoApprove))
    }
  }, [mandates])

  const saveMandate = useCallback(async () => {
    const perOrder = Math.max(1, Math.floor(Number(maxPerOrder) || 0))
    if (!Number.isFinite(perOrder) || perOrder <= 0) {
      onError(t('capabilityMutualAid.market.invalidLimit'))
      return
    }
    setBusy('mandate')
    try {
      await CapExchangeApi.putMandate(activeMandate?.id ?? 0, {
        maxPerOrder: perOrder,
        maxDaily: Math.max(perOrder * 2, 100),
        maxMonthly: Math.max(perOrder * 10, 500),
        maxParallel: 2,
        allowGroupBuy,
        autoApprove,
        validDays: 30,
      })
      onFlash(t('capabilityMutualAid.common.done'))
      await reload()
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [activeMandate, maxPerOrder, allowGroupBuy, autoApprove, reload, onFlash, onError, t])

  const revokeMandate = useCallback(async () => {
    if (!activeMandate) return
    setBusy('revoke-mandate')
    try {
      await CapExchangeApi.revokeMandate(activeMandate.id)
      onFlash(t('capabilityMutualAid.common.done'))
      await reload()
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [activeMandate, reload, onFlash, onError, t])

  const openOrder = useCallback(async (publicId: string) => {
    setBusy(`detail-${publicId}`)
    setReceipt(null)
    setGrants([])
    try {
      const resp = await CapExchangeApi.getOrder(publicId)
      setDetail(resp.order)
      if (resp.order.order.visibility === 'private') {
        try {
          const grantResp = await CapExchangeApi.listGrants(publicId)
          setGrants(grantResp.items ?? [])
        } catch {
          // 非当事人或旧订单无授权列表时忽略
        }
      }
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [onError])

  const reloadDetail = useCallback(async (current: MarketOrderDetail) => {
    const resp = await CapExchangeApi.getOrder(current.order.publicId)
    setDetail(resp.order)
    if (resp.order.order.visibility === 'private') {
      const grantResp = await CapExchangeApi.listGrants(current.order.publicId)
      setGrants(grantResp.items ?? [])
    }
  }, [])

  const saveSplits = useCallback(async (current: MarketOrderDetail) => {
    const beneficiary = Math.floor(Number(splitBeneficiary) || 0)
    const bps = Math.floor(Number(splitBps) || 0)
    if (beneficiary <= 0 || bps < 1 || bps >= 10000) {
      onError(t('capabilityMutualAid.market.splitInvalid'))
      return
    }
    setBusy('splits')
    try {
      await CapExchangeApi.putRevenueSplits(current.order.publicId, [
        {
          beneficiaryMemberId: current.order.sellerMemberId,
          role: 'maintainer',
          shareBps: 10000 - bps,
        },
        { beneficiaryMemberId: beneficiary, role: 'co-maintainer', shareBps: bps },
      ])
      await reloadDetail(current)
      onFlash(t('capabilityMutualAid.common.done'))
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [splitBeneficiary, splitBps, reloadDetail, onFlash, onError, t])

  const addGrant = useCallback(async (current: MarketOrderDetail) => {
    const memberId = Math.floor(Number(grantMemberId) || 0)
    if (memberId <= 0) return
    setBusy('grant')
    try {
      await CapExchangeApi.addGrant(current.order.publicId, { granteeMemberId: memberId })
      setGrantMemberId('')
      await reloadDetail(current)
      onFlash(t('capabilityMutualAid.common.done'))
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [grantMemberId, reloadDetail, onFlash, onError, t])

  const publishCurrent = useCallback(async (current: MarketOrderDetail) => {
    setBusy('publish')
    try {
      const outcome = await CapExchangeApi.publishOrder(current.order.publicId)
      await reloadDetail(current)
      onFlash(
        outcome.published
          ? t('capabilityMutualAid.market.publishDone')
          : `${t('capabilityMutualAid.market.publishPending')} (${outcome.consentedConsents}/${outcome.requiredConsents})`,
      )
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [reloadDetail, onFlash, onError, t])

  const me = profile?.memberId ?? -1

  const submitDelivery = useCallback(async (current: MarketOrderDetail) => {
    const targetPublicId = current.order.targetSkillPublicId
    const target = catalog.find(item => item.publicId === targetPublicId)
    if (!target) {
      onError(t('capabilityMutualAid.market.targetMissing'))
      return
    }
    setBusy('delivery')
    try {
      await CapExchangeApi.submitDelivery(current.order.publicId, {
        contract: target.contract,
        testSuite: target.testSuite,
        verifierVersion: target.verifier?.version ?? undefined,
        idempotencyKey: marketKey('delivery'),
      })
      onFlash(t('capabilityMutualAid.common.done'))
      const resp = await CapExchangeApi.getOrder(current.order.publicId)
      setDetail(resp.order)
      await reload()
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [catalog, onError, onFlash, reload, t])

  const recordReview = useCallback(async (
    current: MarketOrderDetail,
    result: 'pass' | 'fail' | 'unknown',
  ) => {
    const latest = current.deliveries[current.deliveries.length - 1]
    if (!latest) {
      onError(t('capabilityMutualAid.market.noDelivery'))
      return
    }
    setBusy(`review-${result}`)
    try {
      const environment = (reviewEnv[current.order.publicId] ?? '').trim()
      await CapExchangeApi.recordReview(current.order.publicId, {
        result,
        deliveryRevision: latest.revision,
        failureCode: result === 'fail' ? 'local-verifier-failed' : undefined,
        evidenceDigest: simEvidenceDigest(`${current.order.publicId}:${latest.revision}:${result}`),
        environment: environment || undefined,
        idempotencyKey: marketKey('review'),
      })
      onFlash(t('capabilityMutualAid.common.done'))
      const resp = await CapExchangeApi.getOrder(current.order.publicId)
      setDetail(resp.order)
      await reload()
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [onError, onFlash, reload, t, reviewEnv])

  const openDispute = useCallback(async (current: MarketOrderDetail) => {
    setBusy('dispute')
    try {
      await CapExchangeApi.openDispute(current.order.publicId, {
        reasonCode: 'quality-mismatch',
        evidenceDigest: simEvidenceDigest(`${current.order.publicId}:dispute:${Date.now()}`),
        idempotencyKey: marketKey('dispute'),
      })
      onFlash(t('capabilityMutualAid.common.done'))
      const resp = await CapExchangeApi.getOrder(current.order.publicId)
      setDetail(resp.order)
      await reload()
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [onError, onFlash, reload, t])

  const loadReceipt = useCallback(async (publicId: string) => {
    setBusy('receipt')
    try {
      const resp = await CapExchangeApi.getOrderReceipt(publicId)
      setReceipt(resp)
    } catch (err) {
      onError(errorText(err))
    } finally {
      setBusy(null)
    }
  }, [onError])

  const orders = ledger?.orders ?? []
  const publishConsentCount = detail
    ? detail.events.filter(event => event.eventType === 'order.publish.consent' && event.actorMemberId !== null).length
    : 0
  const publishConsentRequired = detail
    ? 1 + new Set(detail.pledges.map(pledge => pledge.memberId)).size
    : 0
  const detailMe = detail ? {
    isSeller: detail.order.sellerMemberId === me,
    isFunder: detail.pledges.some(pledge => pledge.memberId === me),
    isParticipant:
      detail.order.buyerMemberId === me
      || detail.order.sellerMemberId === me
      || detail.pledges.some(pledge => pledge.memberId === me),
  } : null

  return (
    <ConfigPageSection
      title={t('capabilityMutualAid.market.title')}
      description={t('capabilityMutualAid.market.description')}
    >
      <Alert type="warning" message={t('capabilityMutualAid.market.simNotice')} />

      {ledger?.livePaused && (
        <Alert type="error" message={t('capabilityMutualAid.market.livePausedNotice')} />
      )}

      <ConfigPageRow label={t('capabilityMutualAid.market.gate')}>
        <span>
          {ledger
            ? `${t('capabilityMutualAid.market.phase')} ${ledger.phase.toUpperCase()} · ${ledger.liveEnabled ? t('capabilityMutualAid.market.liveEnabled') : t('capabilityMutualAid.market.liveDisabled')}${ledger.gateError ? ` · ${ledger.gateError}` : ''}`
            : '—'}
        </span>
      </ConfigPageRow>

      <ConfigPageRow label={t('capabilityMutualAid.market.liveBalance')} multiline>
        <div className="ai00-x-capability-mutual-aid__row">
          <span>
            {ledger
              ? `${t('capabilityMutualAid.market.availableCredits')} ${ledger.liveBalance.availableCredits} · ${t('capabilityMutualAid.market.eligibleForBounty')} ${ledger.liveBalance.eligibleForBounty} · ${t('capabilityMutualAid.market.frozenCredits')} ${ledger.liveBalance.frozenCredits} · ${t('capabilityMutualAid.market.expiringSoonCredits')} ${ledger.liveBalance.expiringSoonCredits}`
              : '—'}
          </span>
        </div>
        <span>{t('capabilityMutualAid.market.liveBalanceHint')}</span>
        {(ledger?.liveBalance.eligibleBatches ?? []).length > 0 && (
          <div className="ai00-x-capability-mutual-aid__list">
            {ledger?.liveBalance.eligibleBatches.map(batch => (
              <div key={batch.batchId} className="ai00-x-capability-mutual-aid__row">
                <span>
                  #{batch.batchId} · {batch.sourceType} · {batch.availableAmount}{t('capabilityMutualAid.market.pointsUnit')} · {t('capabilityMutualAid.market.expiresAt')} {batch.expiresAt ?? t('capabilityMutualAid.market.permanent')}
                </span>
              </div>
            ))}
          </div>
        )}
      </ConfigPageRow>

      <ConfigPageRow label={t('capabilityMutualAid.market.simBalance')}>
        <span>
          {ledger ? `${ledger.simBalance}${t('capabilityMutualAid.market.pointsUnit')}` : '—'}
          {' · '}
          {t('capabilityMutualAid.market.frozenAmount')} {ledger?.frozenAmount ?? 0}
        </span>
      </ConfigPageRow>

      <ConfigPageRow label={t('capabilityMutualAid.market.mandate')} multiline>
        <div className="ai00-x-capability-mutual-aid__row">
          <span>
            {activeMandate
              ? `${t('capabilityMutualAid.market.mandateActive')} · ${activeMandate.maxPerOrder}/${activeMandate.maxDaily}/${activeMandate.maxMonthly}/${activeMandate.maxParallel} · ${activeMandate.validUntil}${activeMandate.autoPausedReason ? ` · ${t('capabilityMutualAid.market.autoPausedReason')}: ${activeMandate.autoPausedReason}` : ''}`
              : t('capabilityMutualAid.market.mandateNone')}
          </span>
        </div>
        <div className="ai00-x-capability-mutual-aid__row">
          <Input
            value={maxPerOrder}
            onChange={event => setMaxPerOrder(event.target.value)}
            placeholder={t('capabilityMutualAid.market.perOrder')}
            aria-label={t('capabilityMutualAid.market.perOrder')}
          />
          <label className="ai00-x-capability-mutual-aid__inline">
            <Switch checked={allowGroupBuy} onChange={event => setAllowGroupBuy(event.currentTarget.checked)} aria-label={t('capabilityMutualAid.market.allowGroupBuy')} />
            {t('capabilityMutualAid.market.allowGroupBuy')}
          </label>
          <label className="ai00-x-capability-mutual-aid__inline">
            <Switch checked={autoApprove} onChange={event => setAutoApprove(event.currentTarget.checked)} aria-label={t('capabilityMutualAid.market.autoApprove')} />
            {t('capabilityMutualAid.market.autoApprove')}
          </label>
          <Button size="small" onClick={() => void saveMandate()} disabled={busy !== null}>
            {t('capabilityMutualAid.market.saveMandate')}
          </Button>
          {activeMandate && (
            <Button size="small" variant="secondary" onClick={() => void revokeMandate()} disabled={busy !== null}>
              {t('capabilityMutualAid.market.revokeMandate')}
            </Button>
          )}
        </div>
      </ConfigPageRow>

      <div className="ai00-x-capability-mutual-aid__list">
        {orders.length === 0 && <span>{t('capabilityMutualAid.market.noOrders')}</span>}
        {orders.map(order => (
          <div key={order.publicId} className="ai00-x-capability-mutual-aid__card">
            <div className="ai00-x-capability-mutual-aid__row">
              <strong>{order.publicId} · {order.familyId}</strong>
              <span>
                {order.fundingMode === 'live'
                  ? t('capabilityMutualAid.market.liveTag')
                  : t('capabilityMutualAid.market.simTag')}
                {' · '}{order.status}
              </span>
            </div>
            <div className="ai00-x-capability-mutual-aid__row">
              <span>
                {order.totalAmount}{t('capabilityMutualAid.market.pointsUnit')}
                {' · '}{t('capabilityMutualAid.market.fee')} {order.feeAmount}
                {' · '}{t('capabilityMutualAid.market.sellerNet')} {order.sellerNet}
                {' · '}{order.kind === 'group' ? t('capabilityMutualAid.market.kindGroup') : t('capabilityMutualAid.market.kindSingle')}
              </span>
              <Button size="small" variant="secondary" onClick={() => void openOrder(order.publicId)} disabled={busy !== null}>
                {t('capabilityMutualAid.market.detail')}
              </Button>
            </div>
          </div>
        ))}
      </div>

      {myCharges.length > 0 && (
        <div className="ai00-x-capability-mutual-aid__card">
          <div className="ai00-x-capability-mutual-aid__row">
            <strong>{t('capabilityMutualAid.market.serviceCharges')}</strong>
          </div>
          {myCharges.map(charge => (
            <div key={charge.id} className="ai00-x-capability-mutual-aid__row">
              <span>
                {charge.chargeType} · {charge.amount}{t('capabilityMutualAid.market.pointsUnit')} · {charge.status} · {charge.createdAt}
              </span>
            </div>
          ))}
        </div>
      )}

      {(ledger?.liveEntries ?? []).length > 0 && (
        <div className="ai00-x-capability-mutual-aid__card">
          <div className="ai00-x-capability-mutual-aid__row">
            <strong>{t('capabilityMutualAid.market.liveEntries')}</strong>
          </div>
          {(ledger?.liveEntries ?? []).slice(0, 10).map(entry => (
            <div key={entry.id} className="ai00-x-capability-mutual-aid__row">
              <span>
                {entry.entryType} · {entry.direction} {entry.amount}{t('capabilityMutualAid.market.pointsUnit')} · {entry.createdAt}
              </span>
            </div>
          ))}
        </div>
      )}

      {detail && detailMe && (
        <div className="ai00-x-capability-mutual-aid__card">
          <div className="ai00-x-capability-mutual-aid__row">
            <strong>{t('capabilityMutualAid.market.orderDetail')} · {detail.order.publicId}</strong>
            <span>{detail.order.status}</span>
          </div>
          <div className="ai00-x-capability-mutual-aid__row">
            <span>
              {t('capabilityMutualAid.market.deliverBy')} {detail.order.deliverBy}
              {detail.order.reviewDueAt ? ` · ${t('capabilityMutualAid.market.reviewDueAt')} ${detail.order.reviewDueAt}` : ''}
              {detail.order.observationDueAt ? ` · ${t('capabilityMutualAid.market.observationDueAt')} ${detail.order.observationDueAt}` : ''}
            </span>
          </div>
          <div className="ai00-x-capability-mutual-aid__row">
            <span>
              {t('capabilityMutualAid.market.pledges')}:
              {' '}{detail.pledges.map(pledge => `${pledge.memberId === me ? t('capabilityMutualAid.market.me') : pledge.memberId}:${pledge.amount}:${pledge.status}`).join(' / ') || '—'}
            </span>
          </div>
          <div className="ai00-x-capability-mutual-aid__row">
            <span>
              {t('capabilityMutualAid.market.deliveries')}:
              {' '}{detail.deliveries.map(delivery => `r${delivery.revision}:${delivery.artifactDigest.slice(0, 8)}`).join(' / ') || '—'}
            </span>
          </div>
          <div className="ai00-x-capability-mutual-aid__row">
            <span>
              {t('capabilityMutualAid.market.reviews')}:
              {' '}{detail.reviews.map(review => `r${review.deliveryRevision}:${review.result}${review.environment ? `@${review.environment}` : ''}`).join(' / ') || '—'}
            </span>
          </div>
          <div className="ai00-x-capability-mutual-aid__row">
            <span>
              {t('capabilityMutualAid.market.acceptanceSummary')}:
              {' '}{JSON.stringify(detail.order.acceptance ?? {})}
            </span>
          </div>
          {detail.disputes.length > 0 && (
            <div className="ai00-x-capability-mutual-aid__row">
              <span>
                {t('capabilityMutualAid.market.disputes')}:
                {' '}{detail.disputes.map(dispute => `${dispute.publicId}:${dispute.status}${dispute.resolutionCode ? `/${dispute.resolutionCode}` : ''}`).join(' / ')}
              </span>
            </div>
          )}
          {detail.allocations.length > 0 && (
            <div className="ai00-x-capability-mutual-aid__row">
              <span>
                {t('capabilityMutualAid.market.allocations')}:
                {' '}{detail.allocations.map(allocation => `#${allocation.id} ${allocation.memberId === me ? t('capabilityMutualAid.market.me') : allocation.memberId} ${allocation.amountFrozen}${allocation.amountAdjusted ? `(-${allocation.amountAdjusted})` : ''}(-${allocation.feePart}/${allocation.netPart}) ${allocation.expiresAt ?? t('capabilityMutualAid.market.permanent')} ${allocation.status}`).join(' / ')}
              </span>
            </div>
          )}
          <div className="ai00-x-capability-mutual-aid__row">
            <span>
              {t('capabilityMutualAid.market.visibility')}: {detail.order.visibility === 'private' ? t('capabilityMutualAid.requests.visibilityPrivateTag') : t('capabilityMutualAid.requests.visibilityPublic')}
            </span>
          </div>
          {(detail.revenueSplits ?? []).length > 0 && (
            <div className="ai00-x-capability-mutual-aid__row">
              <span>
                {t('capabilityMutualAid.market.revenueSplits')}:
                {' '}{(detail.revenueSplits ?? []).map(split => `${split.beneficiaryMemberId === me ? t('capabilityMutualAid.market.me') : split.beneficiaryMemberId ?? '-'}:${split.role}:${split.shareBps}bps/${split.amount}${t('capabilityMutualAid.market.pointsUnit')}`).join(' / ')}
              </span>
            </div>
          )}
          {detailMe.isSeller && !['settled', 'released'].includes(detail.order.status) && (
            <div className="ai00-x-capability-mutual-aid__row">
              <Input
                value={splitBeneficiary}
                onChange={event => setSplitBeneficiary(event.target.value)}
                placeholder={t('capabilityMutualAid.market.splitBeneficiaryPlaceholder')}
                aria-label={t('capabilityMutualAid.market.splitBeneficiaryPlaceholder')}
              />
              <Input
                value={splitBps}
                onChange={event => setSplitBps(event.target.value)}
                placeholder="3000"
                aria-label={t('capabilityMutualAid.market.splitBpsPlaceholder')}
              />
              <Button size="small" variant="secondary" onClick={() => void saveSplits(detail)} disabled={busy !== null}>
                {t('capabilityMutualAid.market.saveSplits')}
              </Button>
            </div>
          )}
          {detail.order.visibility === 'private' && (
            <div className="ai00-x-capability-mutual-aid__row">
              <span>
                {t('capabilityMutualAid.market.grants')}:
                {' '}{grants.map(grant => grant.granteeMemberId === me ? t('capabilityMutualAid.market.me') : grant.granteeMemberId).join(' / ') || '—'}
                {' · '}{t('capabilityMutualAid.market.publishConsent')} {publishConsentCount}/{publishConsentRequired}
              </span>
              {detail.order.buyerMemberId === me && (
                <>
                  <Input
                    value={grantMemberId}
                    onChange={event => setGrantMemberId(event.target.value)}
                    placeholder={t('capabilityMutualAid.market.grantMemberPlaceholder')}
                    aria-label={t('capabilityMutualAid.market.grantMemberPlaceholder')}
                  />
                  <Button size="small" variant="secondary" onClick={() => void addGrant(detail)} disabled={busy !== null}>
                    {t('capabilityMutualAid.market.addGrant')}
                  </Button>
                </>
              )}
              {(detail.order.buyerMemberId === me || detailMe.isFunder) && (
                <Button size="small" onClick={() => void publishCurrent(detail)} disabled={busy !== null}>
                  {t('capabilityMutualAid.market.publishOrder')}
                </Button>
              )}
            </div>
          )}
          <div className="ai00-x-capability-mutual-aid__row">
            {detailMe.isSeller && (detail.order.status === 'locked' || detail.order.status === 'repair') && (
              <Button size="small" onClick={() => void submitDelivery(detail)} disabled={busy !== null}>
                {t('capabilityMutualAid.market.submitDelivery')}
              </Button>
            )}
            {detailMe.isFunder && detail.order.status === 'review' && (
              <>
                <Input
                  value={reviewEnv[detail.order.publicId] ?? ''}
                  onChange={event => setReviewEnv(prev => ({ ...prev, [detail.order.publicId]: event.target.value }))}
                  placeholder={t('capabilityMutualAid.market.reviewEnvironmentPlaceholder')}
                  aria-label={t('capabilityMutualAid.market.reviewEnvironmentPlaceholder')}
                />
                <Button size="small" onClick={() => void recordReview(detail, 'pass')} disabled={busy !== null}>
                  {t('capabilityMutualAid.market.reviewPass')}
                </Button>
                <Button size="small" variant="secondary" onClick={() => void recordReview(detail, 'fail')} disabled={busy !== null}>
                  {t('capabilityMutualAid.market.reviewFail')}
                </Button>
                <Button size="small" variant="secondary" onClick={() => void recordReview(detail, 'unknown')} disabled={busy !== null}>
                  {t('capabilityMutualAid.market.reviewUnknown')}
                </Button>
              </>
            )}
            {detailMe.isParticipant && ['review', 'pending', 'repair'].includes(detail.order.status) && (
              <Button size="small" variant="secondary" onClick={() => void openDispute(detail)} disabled={busy !== null}>
                {t('capabilityMutualAid.market.openDispute')}
              </Button>
            )}
            <Button size="small" variant="secondary" onClick={() => void loadReceipt(detail.order.publicId)} disabled={busy !== null}>
              {t('capabilityMutualAid.market.receipt')}
            </Button>
          </div>
          {receipt && (
            <pre className="ai00-x-capability-mutual-aid__json">
              {JSON.stringify(receipt, null, 2)}
            </pre>
          )}
        </div>
      )}
    </ConfigPageSection>
  )
}

export default CapabilityMarketPanel
