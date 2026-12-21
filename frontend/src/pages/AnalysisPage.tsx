import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react'
import {
  Activity,
  ArrowUpRight,
  BarChart3,
  Cpu,
  Database,
  GitBranch,
  Loader2,
  RefreshCw,
  Search,
  Sparkles,
  Trophy,
} from 'lucide-react'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Panel } from '../components/ui/Panel'
import { Skeleton } from '../components/ui/Skeleton'
import { compareSearchMethods, fetchAnalytics } from '../lib/api'
import {
  formatCategoryLabel,
  formatMethodLabel,
  formatMs,
  formatPercent,
  formatPrice,
  formatPValue,
  formatRelativeTime,
} from '../lib/format'
import type { AnalyticsResponse, CompareResponse } from '../types/api'

const SAMPLE_COMPARE_QUERIES = [
  'wireless earbuds for running',
  'cheap phone with a big battery',
  'gaming laptop',
  'jbl speaker',
]

export function AnalysisPage() {
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null)
  const [selectedReport, setSelectedReport] = useState<string>('')
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [chartMetric, setChartMetric] = useState<string>('nDCG@10')
  const [insightTab, setInsightTab] = useState<'significance' | 'cutoffs'>('significance')
  const [activeCutoff, setActiveCutoff] = useState<string>('10')

  // Live side-by-side retrieval comparator state
  const [compareQuery, setCompareQuery] = useState('wireless earbuds for running')
  const [compareTopK, setCompareTopK] = useState<number>(5)
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null)
  const [comparing, setComparing] = useState(false)
  const [compareError, setCompareError] = useState<string | null>(null)

  const loadAnalytics = useCallback(async (report?: string, silent = false) => {
    if (silent) setRefreshing(true)
    else setLoading(true)
    setError(null)
    try {
      const data = await fetchAnalytics(report || undefined)
      setAnalytics(data)
      if (data.benchmark.selected_report) {
        setSelectedReport(data.benchmark.selected_report)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load retrieval analytics.')
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    void loadAnalytics()
  }, [loadAnalytics])

  const benchmark = analytics?.benchmark
  const metricColumns = useMemo(() => {
    if (!benchmark?.available) return []
    const firstMethod = benchmark.methods[0]
    if (!firstMethod) return []
    return Object.keys(benchmark.summary[firstMethod] ?? {})
  }, [benchmark])

  const selectableChartMetrics = useMemo(() => {
    const preferred = ['nDCG@10', 'MRR', 'P@10', 'P@5', 'MAP@10', 'R@10', 'ms/query']
    const available = preferred.filter((m) => metricColumns.includes(m))
    return available.length ? available : metricColumns
  }, [metricColumns])

  useEffect(() => {
    if (selectableChartMetrics.length && !selectableChartMetrics.includes(chartMetric)) {
      setChartMetric(selectableChartMetrics[0])
    }
  }, [selectableChartMetrics, chartMetric])

  const hasCutoffs = Boolean(benchmark && Object.keys(benchmark.cutoffs).length > 0)

  const handleRunCompare = async (e?: FormEvent, overrideQuery?: string) => {
    e?.preventDefault()
    const q = (overrideQuery ?? compareQuery).trim()
    if (!q || comparing) return
    setCompareQuery(q)
    setComparing(true)
    setCompareError(null)
    try {
      const res = await compareSearchMethods({ query: q, top_k: compareTopK })
      setCompareResult(res)
      // Refresh telemetry silently so live query counter updates right away
      void loadAnalytics(selectedReport || undefined, true)
    } catch (err) {
      setCompareError(err instanceof Error ? err.message : 'Comparison request failed.')
    } finally {
      setComparing(false)
    }
  }

  if (loading && !analytics) {
    return (
      <main className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
        <Skeleton className="h-16 w-full" />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[0, 1, 2, 3].map((i) => (
            <Skeleton key={i} className="h-32 w-full" />
          ))}
        </div>
        <Skeleton className="h-80 w-full" />
      </main>
    )
  }

  if (error && !analytics) {
    return (
      <main className="mx-auto max-w-3xl px-4 py-16 text-center">
        <Panel>
          <h1 className="font-display text-xl font-semibold text-[#111315]">
            Retrieval Analytics Unavailable
          </h1>
          <p className="mt-2 text-sm text-[#6B7280]">{error}</p>
          <div className="mt-5">
            <Button onClick={() => void loadAnalytics()}>
              <RefreshCw className="h-4 w-4" />
              Try again
            </Button>
          </div>
        </Panel>
      </main>
    )
  }

  if (!analytics) return null

  const { index, embeddings, link_graph, telemetry } = analytics
  const ndcgKey = `nDCG@${benchmark?.top_k ?? 10}`
  const bestMethod = benchmark?.best_method
  const bestSummary = bestMethod ? benchmark?.summary[bestMethod] : undefined

  const maxBarValue = (() => {
    if (!benchmark?.available) return 1
    if (chartMetric === 'ms/query') {
      return Math.max(
        1,
        ...benchmark.methods.map((m) => benchmark.summary[m]?.['ms/query'] ?? 0)
      )
    }
    return 1
  })()

  return (
    <main className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      {/* Page Header */}
      <div className="flex flex-col justify-between gap-4 border-b border-[#E5E7EB] pb-6 sm:flex-row sm:items-end">
        <div>
          <div className="flex items-center gap-2">
            <Badge variant="dark">IR Evaluation</Badge>
            <Badge variant="neutral">No ML Routing</Badge>
          </div>
          <h1 className="mt-2.5 font-display text-2xl font-semibold tracking-tight text-[#111315] sm:text-3xl">
            Retrieval Performance &amp; Analytics
          </h1>
          <p className="mt-1 text-sm text-[#6B7280]">
            Inverted index health, offline IR benchmark metrics, link-graph authority, and live
            retrieval comparison.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {benchmark && benchmark.available_reports.length > 0 && (
            <label className="flex items-center gap-2 rounded-xl border border-[#E5E7EB] bg-white px-3 py-2 text-xs text-[#6B7280]">
              <span>Snapshot</span>
              <select
                value={selectedReport}
                onChange={(e) => {
                  const next = e.target.value
                  setSelectedReport(next)
                  void loadAnalytics(next, true)
                }}
                className="cursor-pointer bg-transparent font-mono text-xs font-medium text-[#111315] focus:outline-none"
              >
                {benchmark.available_reports.map((rep) => (
                  <option key={rep.filename} value={rep.filename}>
                    {rep.timestamp} ({rep.methods.length} methods
                    {rep.has_cutoffs ? ', cutoffs' : ''})
                  </option>
                ))}
              </select>
            </label>
          )}

          <Button
            variant="secondary"
            size="md"
            onClick={() => void loadAnalytics(selectedReport || undefined, true)}
            disabled={refreshing}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`} />
            Refresh
          </Button>
        </div>
      </div>

      {/* Row 1: Studio KPI Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Panel className="flex flex-col justify-between">
          <div className="flex items-center justify-between text-xs text-[#6B7280]">
            <span>Indexed Catalog</span>
            <Database className="h-4 w-4 text-[#9CA3AF]" strokeWidth={1.75} />
          </div>
          <div className="mt-3">
            <p className="font-mono text-2xl font-semibold text-[#111315]">
              {index.total_products.toLocaleString()}
            </p>
            <p className="mt-1 text-xs text-[#6B7280]">
              <span className="font-mono text-[#111315]">
                {index.unique_terms.toLocaleString()}
              </span>{' '}
              terms · avg{' '}
              <span className="font-mono text-[#111315]">{index.avg_doc_length}</span> tok/doc
              {index.index_size_mb > 0 ? ` · ${index.index_size_mb} MB` : ''}
            </p>
          </div>
        </Panel>

        <Panel className="flex flex-col justify-between">
          <div className="flex items-center justify-between text-xs text-[#6B7280]">
            <span>Top Ranked Method</span>
            <Trophy className="h-4 w-4 text-[#9CA3AF]" strokeWidth={1.75} />
          </div>
          <div className="mt-3">
            <div className="flex items-baseline gap-2">
              <p className="font-mono text-2xl font-semibold text-[#111315]">
                {bestSummary ? (bestSummary[ndcgKey] ?? 0).toFixed(3) : '--'}
              </p>
              <span className="font-mono text-xs text-[#6B7280]">{ndcgKey}</span>
            </div>
            <p className="mt-1 text-xs text-[#6B7280]">
              <span className="font-medium text-[#111315]">
                {bestMethod ? formatMethodLabel(bestMethod) : 'No benchmark'}
              </span>
              {bestSummary?.MRR != null ? (
                <>
                  {' '}
                  · MRR{' '}
                  <span className="font-mono text-[#111315]">
                    {bestSummary.MRR.toFixed(3)}
                  </span>
                </>
              ) : null}
            </p>
          </div>
        </Panel>

        <Panel className="flex flex-col justify-between">
          <div className="flex items-center justify-between text-xs text-[#6B7280]">
            <span>Dense &amp; Link Graph</span>
            <GitBranch className="h-4 w-4 text-[#9CA3AF]" strokeWidth={1.75} />
          </div>
          <div className="mt-3">
            <div className="flex items-center gap-2">
              <Badge variant={embeddings.ready ? 'emerald' : 'warning'} dot>
                {embeddings.ready ? `${embeddings.dimensions}d Dense` : 'No Dense'}
              </Badge>
              <Badge variant={link_graph.ready ? 'emerald' : 'neutral'} dot>
                {link_graph.ready ? 'Graph Ready' : 'No Graph'}
              </Badge>
            </div>
            <p className="mt-2 text-xs text-[#6B7280]">
              {link_graph.ready ? (
                <>
                  <span className="font-mono text-[#111315]">
                    {link_graph.catalog_edges.toLocaleString()}
                  </span>{' '}
                  catalog edges ·{' '}
                  <span className="font-mono text-[#111315]">
                    {link_graph.notebookcheck_edges.toLocaleString()}
                  </span>{' '}
                  review links
                </>
              ) : (
                embeddings.model_name
              )}
            </p>
          </div>
        </Panel>

        <Panel className="flex flex-col justify-between">
          <div className="flex items-center justify-between text-xs text-[#6B7280]">
            <span>Live IR Telemetry</span>
            <Activity className="h-4 w-4 text-[#9CA3AF]" strokeWidth={1.75} />
          </div>
          <div className="mt-3">
            <div className="flex items-baseline gap-2">
              <p className="font-mono text-2xl font-semibold text-[#111315]">
                {telemetry.total_queries.toLocaleString()}
              </p>
              <span className="text-xs text-[#6B7280]">queries logged</span>
            </div>
            <p className="mt-1 text-xs text-[#6B7280]">
              p50 <span className="font-mono text-[#111315]">{formatMs(telemetry.p50_latency_ms)}</span>{' '}
              · p95 <span className="font-mono text-[#111315]">{formatMs(telemetry.p95_latency_ms)}</span>
            </p>
          </div>
        </Panel>
      </div>

      {/* Row 2: Offline Benchmark Comparison */}
      {benchmark?.available && (
        <Panel>
          <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
            <div>
              <h2 className="font-display text-base font-semibold text-[#111315]">
                IR Method Benchmark Comparison
              </h2>
              <p className="mt-0.5 text-xs text-[#6B7280]">
                {benchmark.n_queries} evaluation queries · top-{benchmark.top_k} · snapshot{' '}
                <span className="font-mono text-[#374151]">{benchmark.timestamp}</span>
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-1 rounded-xl border border-[#E5E7EB] bg-[#FAFAFB] p-1">
              {selectableChartMetrics.map((metric) => (
                <button
                  key={metric}
                  type="button"
                  onClick={() => setChartMetric(metric)}
                  className={`cursor-pointer rounded-lg px-2.5 py-1 font-mono text-[11px] font-medium transition-colors ${
                    chartMetric === metric
                      ? 'bg-[#111315] text-white'
                      : 'text-[#6B7280] hover:bg-white hover:text-[#111315]'
                  }`}
                >
                  {metric}
                </button>
              ))}
            </div>
          </div>

          {/* Horizontal Bar Visualization */}
          <div className="mt-5 space-y-3">
            {benchmark.methods.map((method) => {
              const value = benchmark.summary[method]?.[chartMetric] ?? 0
              const pct = Math.min(100, Math.max(2, (value / maxBarValue) * 100))
              const isBest = method === bestMethod && chartMetric !== 'ms/query'
              return (
                <div key={method} className="grid grid-cols-12 items-center gap-3 text-xs">
                  <div className="col-span-4 flex items-center gap-2 sm:col-span-3">
                    <span className="truncate font-medium text-[#111315]">
                      {formatMethodLabel(method)}
                    </span>
                    {isBest && <Badge variant="emerald">Best</Badge>}
                  </div>
                  <div className="col-span-6 sm:col-span-7">
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#F3F4F6]">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          isBest ? 'bg-[#111315]' : 'bg-[#4B5563]'
                        }`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                  <div className="col-span-2 text-right font-mono font-semibold text-[#111315]">
                    {chartMetric === 'ms/query' ? `${value.toFixed(1)} ms` : value.toFixed(3)}
                  </div>
                </div>
              )
            })}
          </div>

          {/* Full Benchmark Metrics Table */}
          <div className="mt-6 overflow-x-auto rounded-xl border border-[#E5E7EB]">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#E5E7EB] bg-[#FAFAFB] text-[11px] font-semibold text-[#6B7280] uppercase">
                <tr>
                  <th className="px-3.5 py-2.5">Method</th>
                  {metricColumns.map((col) => (
                    <th key={col} className="px-3 py-2.5 text-right font-mono">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F3F4F6]">
                {benchmark.methods.map((method) => {
                  const row = benchmark.summary[method] ?? {}
                  const isBest = method === bestMethod
                  return (
                    <tr
                      key={method}
                      className={isBest ? 'bg-[#FAFAFB] font-medium' : 'hover:bg-[#FAFAFB]/60'}
                    >
                      <td className="px-3.5 py-2.5 text-[#111315]">
                        <span className="inline-flex items-center gap-2">
                          <span>{formatMethodLabel(method)}</span>
                          {isBest && (
                            <span className="h-1.5 w-1.5 rounded-full bg-[#10B981]" />
                          )}
                        </span>
                      </td>
                      {metricColumns.map((col) => {
                        const val = row[col]
                        return (
                          <td
                            key={col}
                            className="px-3 py-2.5 text-right font-mono text-[#111315]"
                          >
                            {val == null
                              ? '--'
                              : col === 'ms/query'
                                ? `${val.toFixed(1)}`
                                : val.toFixed(3)}
                          </td>
                        )
                      })}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {/* Row 3: Query Group nDCG & Pairwise Significance / Multi-Cutoff */}
      {benchmark?.available && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {/* Query Groups */}
          <Panel>
            <div className="flex items-center justify-between">
              <div>
                <h2 className="font-display text-base font-semibold text-[#111315]">
                  {ndcgKey} by Query Group
                </h2>
                <p className="mt-0.5 text-xs text-[#6B7280]">
                  How lexical, link-analysis, dense, and hybrid rankers behave across query types.
                </p>
              </div>
              <BarChart3 className="h-4 w-4 text-[#9CA3AF]" />
            </div>

            <div className="mt-5 space-y-5">
              {Object.entries(benchmark.by_group).map(([group, methodsMap]) => (
                <div key={group} className="space-y-2">
                  <p className="text-xs font-semibold tracking-wide text-[#374151] uppercase">
                    {group.replace(/_/g, ' ')}
                  </p>
                  <div className="space-y-1.5">
                    {benchmark.methods.map((method) => {
                      const score = methodsMap[method]?.[ndcgKey] ?? 0
                      return (
                        <div key={method} className="grid grid-cols-12 items-center gap-2 text-xs">
                          <span className="col-span-4 truncate text-[#6B7280]">
                            {formatMethodLabel(method)}
                          </span>
                          <div className="col-span-6 h-2 overflow-hidden rounded-full bg-[#F3F4F6]">
                            <div
                              className="h-full rounded-full bg-[#111315]"
                              style={{ width: `${Math.min(100, score * 100)}%` }}
                            />
                          </div>
                          <span className="col-span-2 text-right font-mono text-[#111315]">
                            {score.toFixed(3)}
                          </span>
                        </div>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          </Panel>

          {/* Pairwise Significance & Multi-Cutoff Panel */}
          <Panel>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="font-display text-base font-semibold text-[#111315]">
                  Statistical Significance &amp; Cutoffs
                </h2>
                <p className="mt-0.5 text-xs text-[#6B7280]">
                  Paired t-test / Wilcoxon p-values and precision-recall progression.
                </p>
              </div>

              <div className="flex items-center gap-1 rounded-xl border border-[#E5E7EB] bg-[#FAFAFB] p-1">
                <button
                  type="button"
                  onClick={() => setInsightTab('significance')}
                  className={`cursor-pointer rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                    insightTab === 'significance'
                      ? 'bg-[#111315] text-white'
                      : 'text-[#6B7280] hover:text-[#111315]'
                  }`}
                >
                  Significance
                </button>
                <button
                  type="button"
                  onClick={() => setInsightTab('cutoffs')}
                  className={`cursor-pointer rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                    insightTab === 'cutoffs'
                      ? 'bg-[#111315] text-white'
                      : 'text-[#6B7280] hover:text-[#111315]'
                  }`}
                >
                  Multi-Cutoff
                </button>
              </div>
            </div>

            {insightTab === 'significance' ? (
              benchmark.pairwise_significance.length > 0 ? (
                <div className="mt-5 overflow-x-auto rounded-xl border border-[#E5E7EB]">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[#E5E7EB] bg-[#FAFAFB] text-[11px] text-[#6B7280] uppercase">
                      <tr>
                        <th className="px-3 py-2">Comparison</th>
                        <th className="px-3 py-2 text-right">Delta</th>
                        <th className="px-3 py-2 text-right">W/T/L</th>
                        <th className="px-3 py-2 text-right">Paired t p</th>
                        <th className="px-3 py-2 text-right">Wilcoxon p</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#F3F4F6]">
                      {benchmark.pairwise_significance.map((row) => {
                        const sig = row.paired_t_p < 0.05 || row.wilcoxon_p < 0.05
                        return (
                          <tr key={`${row.method_a}-${row.method_b}`}>
                            <td className="px-3 py-2.5 font-medium text-[#111315]">
                              {formatMethodLabel(row.method_a)} vs {formatMethodLabel(row.method_b)}
                            </td>
                            <td
                              className={`px-3 py-2.5 text-right font-mono font-semibold ${
                                row.mean_delta >= 0 ? 'text-[#047857]' : 'text-[#B91C1C]'
                              }`}
                            >
                              {row.mean_delta >= 0 ? '+' : ''}
                              {row.mean_delta.toFixed(3)}
                            </td>
                            <td className="px-3 py-2.5 text-right font-mono text-[#4B5563]">
                              {row.wins}/{row.ties}/{row.losses}
                            </td>
                            <td className="px-3 py-2.5 text-right font-mono">
                              <span
                                className={
                                  sig ? 'font-semibold text-[#111315]' : 'text-[#6B7280]'
                                }
                              >
                                {formatPValue(row.paired_t_p)}
                              </span>
                            </td>
                            <td className="px-3 py-2.5 text-right font-mono text-[#6B7280]">
                              {formatPValue(row.wilcoxon_p)}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="mt-6 text-xs text-[#6B7280]">
                  No paired comparisons available in this benchmark snapshot.
                </p>
              )
            ) : hasCutoffs ? (
              <div className="mt-4 space-y-3">
                <div className="flex items-center gap-1.5">
                  {Object.keys(benchmark.cutoffs).map((k) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setActiveCutoff(k)}
                      className={`cursor-pointer rounded-lg border px-2.5 py-1 font-mono text-[11px] font-medium ${
                        activeCutoff === k
                          ? 'border-[#111315] bg-[#111315] text-white'
                          : 'border-[#E5E7EB] bg-white text-[#6B7280] hover:text-[#111315]'
                      }`}
                    >
                      k={k}
                    </button>
                  ))}
                </div>
                <div className="overflow-x-auto rounded-xl border border-[#E5E7EB]">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[#E5E7EB] bg-[#FAFAFB] text-[11px] text-[#6B7280] uppercase">
                      <tr>
                        <th className="px-3 py-2">Method</th>
                        <th className="px-3 py-2 text-right font-mono">P@{activeCutoff}</th>
                        <th className="px-3 py-2 text-right font-mono">R@{activeCutoff}</th>
                        <th className="px-3 py-2 text-right font-mono">F1@{activeCutoff}</th>
                        <th className="px-3 py-2 text-right font-mono">MAP@{activeCutoff}</th>
                        <th className="px-3 py-2 text-right font-mono">nDCG@{activeCutoff}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#F3F4F6]">
                      {Object.entries(benchmark.cutoffs[activeCutoff] ?? {}).map(
                        ([method, vals]) => (
                          <tr key={method}>
                            <td className="px-3 py-2 font-medium text-[#111315]">
                              {formatMethodLabel(method)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono">
                              {(vals[`P@${activeCutoff}`] ?? 0).toFixed(3)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono">
                              {(vals[`R@${activeCutoff}`] ?? 0).toFixed(3)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono">
                              {(vals[`F1@${activeCutoff}`] ?? 0).toFixed(3)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono">
                              {(vals[`MAP@${activeCutoff}`] ?? 0).toFixed(3)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono font-semibold text-[#111315]">
                              {(vals[`nDCG@${activeCutoff}`] ?? 0).toFixed(3)}
                            </td>
                          </tr>
                        )
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : (
              <div className="mt-6 rounded-xl border border-dashed border-[#E5E7EB] bg-[#FAFAFB] p-4 text-xs text-[#6B7280]">
                This snapshot does not contain multi-cutoff metrics. Pick a snapshot marked{' '}
                <span className="font-mono text-[#111315]">cutoffs</span> from the dropdown above
                to inspect P/R/F1/MAP/nDCG at k=1, 3, 5, 10.
              </div>
            )}
          </Panel>
        </div>
      )}

      {/* Row 4: Live Interactive Retrieval Comparator */}
      <Panel>
        <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
          <div>
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-[#111315]" strokeWidth={1.75} />
              <h2 className="font-display text-base font-semibold text-[#111315]">
                Live Retrieval Method Comparator
              </h2>
            </div>
            <p className="mt-0.5 text-xs text-[#6B7280]">
              Execute a live query across every enabled IR ranker side by side and inspect top-k
              agreement.
            </p>
          </div>
          <div className="flex items-center gap-1.5 text-xs text-[#6B7280]">
            <span>Top-K</span>
            {[3, 5, 10].map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setCompareTopK(k)}
                className={`cursor-pointer rounded-lg border px-2.5 py-1 font-mono text-[11px] font-medium ${
                  compareTopK === k
                    ? 'border-[#111315] bg-[#111315] text-white'
                    : 'border-[#E5E7EB] bg-white text-[#4B5563] hover:text-[#111315]'
                }`}
              >
                {k}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={(e) => void handleRunCompare(e)} className="mt-4 flex flex-col gap-2 sm:flex-row">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[#9CA3AF]" />
            <input
              type="text"
              value={compareQuery}
              onChange={(e) => setCompareQuery(e.target.value)}
              placeholder="Enter any electronics search query..."
              className="h-10 w-full rounded-xl border border-[#E5E7EB] bg-[#FAFAFB] pr-3 pl-10 text-sm text-[#111315] placeholder:text-[#9CA3AF] focus:border-[#111315] focus:bg-white focus:outline-none"
            />
          </div>
          <Button type="submit" disabled={comparing || !compareQuery.trim()}>
            {comparing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Cpu className="h-4 w-4" />}
            Compare Methods
          </Button>
        </form>

        <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
          {SAMPLE_COMPARE_QUERIES.map((q) => (
            <button
              key={q}
              type="button"
              onClick={() => void handleRunCompare(undefined, q)}
              className="cursor-pointer rounded-full border border-[#E5E7EB] bg-[#FAFAFB] px-2.5 py-1 text-[11px] text-[#4B5563] transition-colors hover:border-[#9CA3AF] hover:bg-white hover:text-[#111315]"
            >
              {q}
            </button>
          ))}
        </div>

        {compareError && (
          <div className="mt-4 rounded-xl border border-[#FECACA] bg-[#FEF2F2] px-3.5 py-2.5 text-xs text-[#991B1B]">
            {compareError}
          </div>
        )}

        {compareResult && (
          <div className="mt-6 space-y-6">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
              {compareResult.methods.map((method) => {
                const run = compareResult.runs[method]
                return (
                  <div
                    key={method}
                    className="rounded-2xl border border-[#E5E7EB] bg-[#FAFAFB] p-4"
                  >
                    <div className="flex items-center justify-between border-b border-[#E5E7EB] pb-2.5">
                      <span className="font-display text-xs font-semibold text-[#111315]">
                        {formatMethodLabel(method)}
                      </span>
                      <span className="font-mono text-[11px] text-[#6B7280]">
                        {formatMs(run?.latency_ms)}
                      </span>
                    </div>
                    <ol className="mt-3 space-y-2.5">
                      {(run?.results ?? []).map((item, idx) => (
                        <li
                          key={`${item.product_id}-${idx}`}
                          className="rounded-xl border border-[#ECEEF1] bg-white p-2.5 text-xs"
                        >
                          <div className="flex items-start justify-between gap-2">
                            <p className="line-clamp-2 font-medium text-[#111315]">
                              <span className="mr-1.5 font-mono text-[#9CA3AF]">#{idx + 1}</span>
                              {item.title || item.product_id}
                            </p>
                            {item.source_url && (
                              <a
                                href={item.source_url}
                                target="_blank"
                                rel="noreferrer"
                                aria-label="Open product source"
                                className="shrink-0 text-[#9CA3AF] hover:text-[#111315]"
                              >
                                <ArrowUpRight className="h-3.5 w-3.5" />
                              </a>
                            )}
                          </div>
                          <div className="mt-1.5 flex items-center justify-between text-[11px] text-[#6B7280]">
                            <span className="truncate">
                              {formatCategoryLabel(item.category)} · {formatPrice(item.price)}
                            </span>
                            {item.score != null && (
                              <span className="font-mono text-[#111315]">
                                {item.score.toFixed(3)}
                              </span>
                            )}
                          </div>
                        </li>
                      ))}
                    </ol>
                  </div>
                )
              })}
            </div>

            {/* Overlap Matrix */}
            <div>
              <h3 className="text-xs font-semibold tracking-wide text-[#6B7280] uppercase">
                Pairwise Top-{compareResult.top_k} Overlap Matrix
              </h3>
              <div className="mt-2 overflow-x-auto rounded-xl border border-[#E5E7EB]">
                <table className="w-full text-xs">
                  <thead className="border-b border-[#E5E7EB] bg-[#FAFAFB]">
                    <tr>
                      <th className="px-3 py-2 text-left text-[11px] text-[#6B7280]">Method</th>
                      {compareResult.methods.map((m) => (
                        <th
                          key={m}
                          className="px-3 py-2 text-center font-mono text-[11px] text-[#4B5563]"
                        >
                          {formatMethodLabel(m)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F3F4F6]">
                    {compareResult.methods.map((rowM) => (
                      <tr key={rowM}>
                        <td className="px-3 py-2 font-medium text-[#111315]">
                          {formatMethodLabel(rowM)}
                        </td>
                        {compareResult.methods.map((colM) => {
                          const count = compareResult.overlap_matrix[rowM]?.[colM] ?? 0
                          const ratio = compareResult.top_k > 0 ? count / compareResult.top_k : 0
                          return (
                            <td
                              key={colM}
                              className="px-3 py-2 text-center font-mono"
                              style={{
                                backgroundColor: `rgba(17, 19, 21, ${(ratio * 0.14).toFixed(3)})`,
                              }}
                            >
                              {count}/{compareResult.top_k}
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </Panel>

      {/* Row 5: Catalog Breakdown, Link Graph Authorities & Live Telemetry */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Catalog Sources & Categories */}
        <Panel>
          <h2 className="font-display text-base font-semibold text-[#111315]">
            Catalog Distribution
          </h2>
          <p className="mt-0.5 text-xs text-[#6B7280]">
            {index.source_count} sources · {index.category_count} categories · price coverage{' '}
            {formatPercent(index.price_coverage, 0)}
          </p>

          <div className="mt-4 space-y-2.5">
            <p className="text-[11px] font-semibold tracking-wide text-[#9CA3AF] uppercase">
              By Source
            </p>
            {index.sources.map((src) => (
              <div key={src.name} className="space-y-1 text-xs">
                <div className="flex justify-between">
                  <span className="font-medium text-[#374151]">{src.name}</span>
                  <span className="font-mono text-[#6B7280]">
                    {src.count.toLocaleString()} ({formatPercent(src.share, 0)})
                  </span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-[#F3F4F6]">
                  <div
                    className="h-full rounded-full bg-[#111315]"
                    style={{ width: `${Math.max(3, src.share * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="mt-5 border-t border-[#F3F4F6] pt-4">
            <p className="text-[11px] font-semibold tracking-wide text-[#9CA3AF] uppercase">
              Top Categories
            </p>
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {index.top_categories.slice(0, 12).map((cat) => (
                <span
                  key={cat.name}
                  className="inline-flex items-center gap-1 rounded-full border border-[#E5E7EB] bg-[#FAFAFB] px-2.5 py-1 text-[11px] text-[#374151]"
                >
                  <span>{formatCategoryLabel(cat.name)}</span>
                  <span className="font-mono text-[#9CA3AF]">{cat.count}</span>
                </span>
              ))}
            </div>
          </div>
        </Panel>

        {/* Link Graph Authorities */}
        <Panel>
          <h2 className="font-display text-base font-semibold text-[#111315]">
            Link Graph &amp; Top PageRank
          </h2>
          <p className="mt-0.5 text-xs text-[#6B7280]">
            {link_graph.ready
              ? `${link_graph.catalog_nodes.toLocaleString()} nodes · ${link_graph.catalog_edges.toLocaleString()} directed edges (avg deg ${link_graph.avg_out_degree})`
              : 'Link graph not built yet'}
          </p>

          {link_graph.ready && link_graph.top_pagerank_products.length > 0 ? (
            <ol className="mt-4 space-y-2">
              {link_graph.top_pagerank_products.map((item) => (
                <li
                  key={item.product_id}
                  className="flex items-start justify-between gap-2 rounded-xl border border-[#F3F4F6] bg-[#FAFAFB] px-3 py-2 text-xs"
                >
                  <div className="min-w-0">
                    <p className="truncate font-medium text-[#111315]">
                      <span className="mr-1.5 font-mono text-[#9CA3AF]">#{item.rank}</span>
                      {item.title}
                    </p>
                    <p className="mt-0.5 text-[11px] text-[#6B7280]">
                      {item.brand || formatCategoryLabel(item.category)} · {formatPrice(item.price)}
                    </p>
                  </div>
                  <span className="shrink-0 rounded-md bg-white px-2 py-0.5 font-mono text-[10.5px] font-medium text-[#111315]">
                    {item.pagerank.toFixed(5)}
                  </span>
                </li>
              ))}
            </ol>
          ) : (
            <p className="mt-6 text-xs text-[#6B7280]">
              Run <code className="font-mono">python -m product_search_analysis.ranking.link_analysis</code>{' '}
              to compute PageRank &amp; HITS authority scores.
            </p>
          )}
        </Panel>

        {/* Live IR Query Telemetry */}
        <Panel>
          <h2 className="font-display text-base font-semibold text-[#111315]">
            Recent IR Queries
          </h2>
          <p className="mt-0.5 text-xs text-[#6B7280]">
            Avg {telemetry.avg_results} hits · zero-result rate{' '}
            {formatPercent(telemetry.zero_result_rate, 1)}
          </p>

          {Object.keys(telemetry.method_distribution).length > 0 && (
            <div className="mt-4 flex flex-wrap gap-1.5">
              {Object.entries(telemetry.method_distribution).map(([method, count]) => (
                <span
                  key={method}
                  className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FAFAFB] px-2.5 py-1 font-mono text-[11px] text-[#111315]"
                >
                  <span>{formatMethodLabel(method)}</span>
                  <span className="text-[#6B7280]">{count}</span>
                </span>
              ))}
            </div>
          )}

          {telemetry.recent_queries.length > 0 ? (
            <ul className="mt-4 space-y-2">
              {telemetry.recent_queries.slice(0, 8).map((q, idx) => (
                <li
                  key={`${q.created_at}-${idx}`}
                  className="rounded-xl border border-[#F3F4F6] bg-[#FAFAFB] px-3 py-2 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-medium text-[#111315]">{q.query}</span>
                    <span className="shrink-0 font-mono text-[11px] text-[#6B7280]">
                      {formatMs(q.latency_ms)}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center justify-between text-[10.5px] text-[#9CA3AF]">
                    <span className="font-mono">
                      {formatMethodLabel(q.method)} · {q.endpoint} · {q.result_count} hits
                    </span>
                    <span>{formatRelativeTime(q.created_at)}</span>
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <div className="mt-6 rounded-xl border border-dashed border-[#E5E7EB] bg-[#FAFAFB] p-4 text-center text-xs text-[#6B7280]">
              No live queries recorded yet. Ask the Assistant or run the Method Comparator above to
              populate live IR latency telemetry.
            </div>
          )}
        </Panel>
      </div>
    </main>
  )
}
