import React, { useMemo, useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  LineChart,
  Line,
  ReferenceLine,
} from 'recharts'
import {
  ArrowRightLeft,
  AlertTriangle,
  CheckCircle2,
  FlaskConical,
  Layers,
  Search,
  Sliders,
  Sparkles,
  BookOpen,
} from 'lucide-react'
import rawData from './data/experimentData.json'

const COLORS = {
  blue: '#0072B2',
  orange: '#D55E00',
  teal: '#009E73',
  purple: '#CC79A7',
  yellow: '#E69F00',
  sky: '#56B4E9',
  gray: '#6B7280',
}

const DOMAIN_LABELS = {
  prose_style: 'Prose Style',
  poetry: 'Poetry',
  ui_design: 'UI / Design',
  moral_dilemmas: 'Moral Dilemmas',
  factual: 'Factual Control',
}

const METHOD_META = [
  { key: 'ridge_graft', label: 'Ridge Graft' },
  { key: 'procrustes_graft', label: 'Procrustes + Scale' },
  { key: 'projected_1d_dir', label: '1D Projected Dir' },
  { key: 'target_self_1d', label: 'Same-Model 1D Ceiling' },
  { key: 'shuffled_ridge', label: 'Shuffled Ridge (Ctrl)' },
  { key: 'random_norm_matched', label: 'Random Noise (Ctrl)' },
  { key: 'negated_graft', label: 'Negated (-α) (Ctrl)' },
]

function fmtPct(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${(v * 100).toFixed(1)}%`
}

function heatColor(val, min, max, mode) {
  const t = Math.max(0, Math.min(1, (val - min) / Math.max(max - min, 1e-9)))
  if (mode === 'cka') {
    const r = Math.round(18 + t * 40)
    const g = Math.round(52 + t * 145)
    const b = Math.round(115 + t * 80)
    return `rgb(${r},${g},${b})`
  }
  if (mode === 'r2') {
    const r = Math.round(25 + t * 20)
    const g = Math.round(70 + t * 120)
    const b = Math.round(90 + t * 65)
    return `rgb(${r},${g},${b})`
  }
  // flip rate warm scale
  const r = Math.round(35 + t * 195)
  const g = Math.round(30 + t * 85)
  const b = Math.round(65 - t * 40)
  return `rgb(${r},${g},${b})`
}

export default function App() {
  const [direction, setDirection] = useState('qwen_to_olmo')
  const [heatMetric, setHeatMetric] = useState('flip')
  const [selectedCell, setSelectedCell] = useState(null)
  const [domainFilter, setDomainFilter] = useState('all')
  const [statusFilter, setStatusFilter] = useState('disagree')
  const [searchTerm, setSearchTerm] = useState('')
  const [page, setPage] = useState(0)

  const dv = rawData.directions[direction]
  const dirTitle =
    direction === 'qwen_to_olmo'
      ? 'Qwen2.5-7B-Instruct → OLMo-2-7B-Instruct'
      : 'OLMo-2-7B-Instruct → Qwen2.5-7B-Instruct'

  const controlsChartData = useMemo(() => {
    return METHOD_META.map((m) => {
      const c = dv.controls[m.key]
      const deb = dv.debiased[m.key]
      return {
        name: m.label,
        rawFlip: Number((c.taste.disagreement_flip_rate.mean * 100).toFixed(1)),
        debiasedFlip: deb ? Number((deb.taste.disagreement_flip_rate.mean * 100).toFixed(1)) : null,
        preservation: Number((c.taste.agreement_preservation_rate.mean * 100).toFixed(1)),
        factualAcc: Number((c.factual.target_steered_accuracy.mean * 100).toFixed(1)),
        kl: Number(c.taste.kl_divergence.mean.toFixed(3)),
      }
    })
  }, [dv])

  const alphaChartData = useMemo(() => {
    return dv.alpha_sweep.map((a) => ({
      alpha: a.alpha,
      tasteFlip: Number((a.taste.disagreement_flip_rate.mean * 100).toFixed(1)),
      factualFlip: Number((a.factual.disagreement_flip_rate.mean * 100).toFixed(1)),
      tastePres: Number((a.taste.agreement_preservation_rate.mean * 100).toFixed(1)),
      factualAcc: Number((a.factual.target_steered_accuracy.mean * 100).toFixed(1)),
      tasteKL: Number(a.taste.kl_divergence.mean.toFixed(3)),
    }))
  }, [dv])

  const domainCkaData = useMemo(() => {
    const a60 = dv.alpha_sweep.find((x) => Math.abs(x.alpha - 0.6) < 1e-6)
    return [
      { domain: '600 Align Prompts', cka: Number(dv.domain_cka.alignment_600.toFixed(3)), flip: null },
      ...['prose_style', 'poetry', 'ui_design', 'moral_dilemmas', 'factual'].map((k) => ({
        domain: DOMAIN_LABELS[k],
        cka: Number(dv.domain_cka[k].toFixed(3)),
        flip: Number((a60.by_domain[k].disagreement_flip_rate.mean * 100).toFixed(1)),
      })),
    ]
  }, [dv])

  const layerGrid = useMemo(() => {
    const sLayers = dv.source_layers
    const tLayers = dv.target_layers
    const flipLookup = {}
    dv.layer_sweep.forEach((e) => {
      flipLookup[`${e.src_layer}_${e.tgt_layer}`] = e
    })
    return sLayers.map((sl, i) =>
      tLayers.map((tl, j) => {
        const sw = flipLookup[`${sl}_${tl}`]
        return {
          srcLayer: sl,
          tgtLayer: tl,
          srcDepth: Math.round(dv.rel_depths[i] * 100),
          tgtDepth: Math.round(dv.rel_depths[j] * 100),
          cka: dv.cka_matrix[i][j],
          r2: dv.cv_r2_matrix[i][j],
          lam: dv.best_lam_matrix[i][j],
          flip: sw ? sw.taste_flip_rate * 100 : 0,
          kl: sw ? sw.taste_kl : 0,
        }
      })
    )
  }, [dv])

  const filteredItems = useMemo(() => {
    return dv.per_item.filter((it) => {
      if (domainFilter !== 'all' && it.domain !== domainFilter) return false
      if (statusFilter === 'disagree' && !it.disagree_baseline) return false
      if (statusFilter === 'flipped' && !it.flipped_to_source) return false
      if (searchTerm.trim()) {
        const q = searchTerm.toLowerCase()
        if (
          !it.option_a.toLowerCase().includes(q) &&
          !it.option_b.toLowerCase().includes(q) &&
          !it.question.toLowerCase().includes(q)
        ) {
          return false
        }
      }
      return true
    })
  }, [dv, domainFilter, statusFilter, searchTerm])

  const pageSize = 8
  const pageItems = filteredItems.slice(page * pageSize, (page + 1) * pageSize)

  const ridgeTaste = dv.controls.ridge_graft.taste
  const debRidgeTaste = dv.debiased.ridge_graft.taste
  const shufDebTaste = dv.debiased.shuffled_ridge.taste
  const maxCka = Math.max(...dv.cka_matrix.flat())
  const maxR2 = Math.max(...dv.cv_r2_matrix.flat())

  return (
    <div className="min-h-screen bg-[#FAFAF8] text-[#111827]">
      {/* Top Sticky Bar */}
      <header className="sticky top-0 z-30 border-b border-stone-200/80 bg-[#FAFAF8]/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <FlaskConical className="h-5 w-5 text-[#0072B2]" />
            <span className="font-serif text-base font-bold tracking-tight">
              Platonic Taste Transfer
            </span>
            <span className="hidden rounded-full bg-stone-200/80 px-2.5 py-0.5 font-mono text-xs text-stone-700 sm:inline">
              Zero-Gradient Cross-Family Audit
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => {
                setDirection('qwen_to_olmo')
                setSelectedCell(null)
                setPage(0)
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                direction === 'qwen_to_olmo'
                  ? 'bg-[#0072B2] text-white shadow-sm'
                  : 'bg-stone-200/70 text-stone-700 hover:bg-stone-300/70'
              }`}
            >
              Qwen2.5-7B → OLMo-2-7B
            </button>
            <button
              onClick={() => {
                setDirection('olmo_to_qwen')
                setSelectedCell(null)
                setPage(0)
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                direction === 'olmo_to_qwen'
                  ? 'bg-[#D55E00] text-white shadow-sm'
                  : 'bg-stone-200/70 text-stone-700 hover:bg-stone-300/70'
              }`}
            >
              OLMo-2-7B → Qwen2.5-7B
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-10">
        {/* Hero */}
        <section className="mb-12 border-b border-stone-200 pb-10">
          <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-amber-300/80 bg-amber-50 px-3 py-1 text-xs font-medium text-amber-900">
            <AlertTriangle className="h-3.5 w-3.5" />
            Empirical Audit · Qwen2.5-7B-Instruct ↔ OLMo-2-1124-7B-Instruct · L40S-48GB GPU
          </div>
          <h1 className="max-w-4xl font-serif text-4xl font-bold leading-tight tracking-tight text-stone-900 sm:text-5xl">
            Zero-Gradient Platonic Taste Transfer Across LLM Families:
            <span className="text-[#0072B2]"> High Geometric Alignment Masks a Position-Bias Mirage</span>
          </h1>
          <p className="mt-5 max-w-3xl text-lg leading-relaxed text-stone-600">
            Can a single closed-form Ridge regression between frozen mid-layer residual streams
            transplant one LLM&apos;s aesthetic, literary, and moral taste into a completely different
            frozen LLM family without gradient updates? On standard single-order (A, B) evaluation,
            the answer appears to be a dramatic <em>yes</em> (<strong>74.0%</strong> flip rate,{' '}
            <em>p</em> = 0.0002). Yet when subjected to order-swap debiasing, shuffled-alignment
            controls, and factual accuracy checks, the apparent taste transfer collapses completely
            (<strong>0.0%</strong> strict order-consistent flips in both directions).
          </p>

          {/* KPI Strip */}
          <div className="mt-8 grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl border border-stone-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium uppercase tracking-wider text-stone-500">
                Max Linear CKA / CV R²
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-[#0072B2]">
                {maxCka.toFixed(3)} <span className="text-sm font-normal text-stone-400">/ {maxR2.toFixed(3)}</span>
              </div>
              <div className="mt-1 text-xs text-stone-500">600 unlabeled alignment prompts</div>
            </div>

            <div className="rounded-xl border border-stone-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium uppercase tracking-wider text-stone-500">
                Raw (A, B) Taste Flip
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-stone-900">
                {fmtPct(ridgeTaste.disagreement_flip_rate.mean)}
              </div>
              <div className="mt-1 text-xs text-stone-500">
                95% CI [{fmtPct(ridgeTaste.disagreement_flip_rate.ci_low)}, {fmtPct(ridgeTaste.disagreement_flip_rate.ci_high)}]
              </div>
            </div>

            <div className="rounded-xl border border-rose-200 bg-rose-50/50 p-4 shadow-sm">
              <div className="text-xs font-medium uppercase tracking-wider text-rose-700">
                Order-Swap Debiased Flip
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-rose-700">
                {fmtPct(debRidgeTaste.disagreement_flip_rate.mean)}
              </div>
              <div className="mt-1 text-xs text-rose-700/80">
                Shuffled ctrl: {fmtPct(shufDebTaste.disagreement_flip_rate.mean)} · Strict both-order: 0.0%
              </div>
            </div>

            <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 shadow-sm">
              <div className="text-xs font-medium uppercase tracking-wider text-emerald-800">
                Same-Model 1D Ceiling
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-emerald-800">
                {fmtPct(dv.controls.target_self_1d.taste.steered_agreement.mean)}
              </div>
              <div className="mt-1 text-xs text-emerald-800/80">
                Total agreement ({fmtPct(dv.controls.target_self_1d.taste.agreement_preservation_rate.mean)} preserv.)
              </div>
            </div>
          </div>
        </section>

        {/* Section 1: Interactive Mirage vs Reality */}
        <section className="mb-14">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="flex items-center gap-2 font-serif text-2xl font-bold text-stone-900">
                <ArrowRightLeft className="h-5 w-5 text-[#0072B2]" />
                1. The Position-Bias Mirage: Raw A/B vs. Order-Swap Debiased Controls
              </h2>
              <p className="mt-1 text-sm text-stone-600">
                Active direction: <strong className="font-mono">{dirTitle}</strong> (Best pair: L
                {dv.best_layer_pair.src_layer} → L{dv.best_layer_pair.tgt_layer}, λ ={' '}
                {dv.best_layer_pair.lambda}, α = {dv.primary_alpha})
              </p>
            </div>
          </div>

          <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
            <div className="h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={controlsChartData} margin={{ top: 10, right: 20, left: 0, bottom: 25 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} angle={-12} textAnchor="end" height={55} />
                  <YAxis domain={[0, 105]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip
                    formatter={(val, name) => (val === null ? ['N/A', name] : [`${val}%`, name])}
                    contentStyle={{ borderRadius: 10, borderColor: '#E5E7EB', fontSize: 12 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12, paddingTop: 6 }} />
                  <Bar dataKey="rawFlip" name="Raw (A, B) Taste Flip (%)" fill={COLORS.blue} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="debiasedFlip" name="Order-Swap Debiased Flip (%)" fill={COLORS.orange} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="preservation" name="Agreement Preservation (%)" fill={COLORS.teal} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="mt-4 grid gap-3 rounded-xl bg-stone-50 p-4 text-sm text-stone-700 sm:grid-cols-3">
              <div>
                <span className="font-semibold text-stone-900">1. Order-Consistency Collapse:</span>{' '}
                In Qwen → OLMo, grafting slashes OLMo&apos;s order consistency from{' '}
                <strong className="font-mono">69.3% → 12.0%</strong> (Procrustes:{' '}
                <strong className="font-mono">6.0%</strong>), injecting a uniform letter bias rather than
                substantive taste.
              </div>
              <div>
                <span className="font-semibold text-stone-900">2. Shuffled-Map Equivalence:</span>{' '}
                In OLMo → Qwen, Shuffled-Alignment Ridge (<strong className="font-mono">47.9%</strong>)
                matches Real Ridge (<strong className="font-mono">46.6%</strong>, <em>p</em> = 1.000) via
                centroid mean-reversion of Qwen&apos;s sharp margins.
              </div>
              <div>
                <span className="font-semibold text-stone-900">3. Linear Taste Exists Locally:</span>{' '}
                Target&apos;s own same-model 1D direction achieves{' '}
                <strong className="font-mono">83.0%–100.0%</strong> total agreement with{' '}
                <strong className="font-mono">94.5%–100.0%</strong> preservation—proving the barrier is
                cross-family subspace misalignment.
              </div>
            </div>
          </div>
        </section>

        {/* Section 2: Mathematical Formulation */}
        <section className="mb-14">
          <h2 className="mb-4 flex items-center gap-2 font-serif text-2xl font-bold text-stone-900">
            <BookOpen className="h-5 w-5 text-[#0072B2]" />
            2. Zero-Gradient Formulation &amp; Position-Debiased Evaluation
          </h2>
          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                Closed-Form Dual Ridge &amp; Procrustes Maps
              </div>
              <div className="math-block mt-3 rounded-lg bg-stone-50 p-3.5 text-center text-base text-stone-900">
                W<sub>λ</sub> = X<sub>c</sub><sup>⊤</sup>(X<sub>c</sub>X<sub>c</sub><sup>⊤</sup> + λI<sub>n</sub>)<sup>−1</sup>Y<sub>c</sub>
                &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
                W<sub>proc</sub> = s · U V<sup>⊤</sup>
              </div>
              <p className="mt-3 text-sm leading-relaxed text-stone-600">
                Fit exclusively on <em>n</em> = 600 unlabeled general prompts disjoint from all 300
                evaluation items. At inference time, Target&apos;s last-token residual at layer{' '}
                <span className="font-mono">ℓ_T</span> is interpolated without gradient updates:
              </p>
              <div className="math-block mt-2 rounded-lg bg-stone-50 p-2.5 text-center text-base text-stone-900">
                h<sub>T</sub>′(x) = (1 − α) h<sub>T</sub>(x) + α (μ<sub>T</sub> + (h<sub>S</sub>(x) − μ<sub>S</sub>) W)
              </div>
            </div>

            <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                Position-Debiased Margin &amp; Strict Order-Consistency
              </div>
              <div className="math-block mt-3 rounded-lg bg-stone-50 p-3.5 text-center text-base text-stone-900">
                m<sub>deb</sub>(i) = ½ [ m(x<sub>i</sub><sup>(A,B)</sup>) − m(x<sub>i</sub><sup>(B,A)</sup>) ]
              </div>
              <p className="mt-3 text-sm leading-relaxed text-stone-600">
                Evaluating every item in both canonical <span className="font-mono">(A, B)</span> and
                swapped <span className="font-mono">(B, A)</span> presentation orders cancels additive
                letter-position bias exactly. A <strong>strict both-orders flip</strong> requires the
                steered Target to adopt Source&apos;s preferred content in <em>both</em> orders.
              </p>
            </div>
          </div>
        </section>

        {/* Section 3: Interactive 5x5 Layer-Pair Geometry Explorer */}
        <section className="mb-14">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="flex items-center gap-2 font-serif text-2xl font-bold text-stone-900">
                <Layers className="h-5 w-5 text-[#0072B2]" />
                3. Layer-Pair Geometry vs. Functional Flip Decoupling (5 × 5 Sweep)
              </h2>
              <p className="mt-1 text-sm text-stone-600">
                Click any cell to inspect exact CKA, 5-fold CV R², optimal λ, and α = 0.50 flip rate.
              </p>
            </div>
            <div className="flex gap-1.5 rounded-lg bg-stone-200/70 p-1">
              {[
                { id: 'flip', label: 'Raw Taste Flip (%)' },
                { id: 'cka', label: 'Linear CKA' },
                { id: 'r2', label: '5-Fold CV R²' },
              ].map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => setHeatMetric(tab.id)}
                  className={`rounded-md px-3 py-1 text-xs font-semibold transition ${
                    heatMetric === tab.id ? 'bg-white text-stone-900 shadow-sm' : 'text-stone-600'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid gap-6 rounded-2xl border border-stone-200 bg-white p-5 shadow-sm lg:grid-cols-3">
            <div className="overflow-x-auto lg:col-span-2">
              <table className="w-full border-separate border-spacing-1.5 text-center font-mono text-xs">
                <thead>
                  <tr>
                    <th className="p-1 text-left text-stone-500">Src \ Tgt</th>
                    {dv.target_layers.map((tl, j) => (
                      <th key={tl} className="p-1 text-stone-700">
                        L{tl} ({Math.round(dv.rel_depths[j] * 100)}%)
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {layerGrid.map((row, i) => (
                    <tr key={dv.source_layers[i]}>
                      <td className="p-1 text-left font-semibold text-stone-700">
                        L{dv.source_layers[i]} ({Math.round(dv.rel_depths[i] * 100)}%)
                      </td>
                      {row.map((cell) => {
                        const val =
                          heatMetric === 'cka' ? cell.cka : heatMetric === 'r2' ? cell.r2 : cell.flip
                        const min = heatMetric === 'cka' ? 0.90 : heatMetric === 'r2' ? 0.70 : 0
                        const max = heatMetric === 'cka' ? 0.99 : heatMetric === 'r2' ? 0.93 : 75
                        const bg = heatColor(val, min, max, heatMetric)
                        const isBest =
                          cell.srcLayer === dv.best_layer_pair.src_layer &&
                          cell.tgtLayer === dv.best_layer_pair.tgt_layer
                        const isSel =
                          selectedCell &&
                          selectedCell.srcLayer === cell.srcLayer &&
                          selectedCell.tgtLayer === cell.tgtLayer
                        return (
                          <td key={`${cell.srcLayer}_${cell.tgtLayer}`}>
                            <button
                              onClick={() => setSelectedCell(cell)}
                              style={{ backgroundColor: bg }}
                              className={`w-full rounded-lg py-3 font-semibold text-white transition hover:scale-[1.03] ${
                                isSel
                                  ? 'ring-2 ring-amber-400 ring-offset-1'
                                  : isBest
                                  ? 'ring-2 ring-rose-500'
                                  : ''
                              }`}
                            >
                              {heatMetric === 'flip' ? `${val.toFixed(1)}%` : val.toFixed(3)}
                            </button>
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="flex flex-col justify-between rounded-xl bg-stone-50 p-4 text-sm">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                  Selected Layer Pair Inspector
                </div>
                {(() => {
                  const c =
                    selectedCell ||
                    layerGrid
                      .flat()
                      .find(
                        (x) =>
                          x.srcLayer === dv.best_layer_pair.src_layer &&
                          x.tgtLayer === dv.best_layer_pair.tgt_layer
                      )
                  return (
                    <div className="mt-3 space-y-2.5">
                      <div className="font-mono text-base font-bold text-stone-900">
                        L{c.srcLayer} ({c.srcDepth}%) → L{c.tgtLayer} ({c.tgtDepth}%)
                      </div>
                      <div className="flex justify-between border-b border-stone-200 pb-1.5">
                        <span className="text-stone-500">Linear CKA (Align-600)</span>
                        <span className="font-mono font-semibold">{c.cka.toFixed(4)}</span>
                      </div>
                      <div className="flex justify-between border-b border-stone-200 pb-1.5">
                        <span className="text-stone-500">5-Fold CV Ridge R²</span>
                        <span className="font-mono font-semibold">{c.r2.toFixed(4)}</span>
                      </div>
                      <div className="flex justify-between border-b border-stone-200 pb-1.5">
                        <span className="text-stone-500">CV-Optimal Ridge λ</span>
                        <span className="font-mono font-semibold">{c.lam}</span>
                      </div>
                      <div className="flex justify-between border-b border-stone-200 pb-1.5">
                        <span className="text-stone-500">Raw Taste Flip @ α=0.50</span>
                        <span className="font-mono font-semibold text-[#D55E00]">
                          {c.flip.toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-stone-500">Taste KL Div (nats)</span>
                        <span className="font-mono font-semibold">{c.kl.toFixed(3)}</span>
                      </div>
                    </div>
                  )
                })()}
              </div>
              <p className="mt-4 text-xs leading-relaxed text-stone-500">
                Notice the structural decoupling: CKA peaks at early-mid layers (0.985) and CV R² peaks
                at the earliest pair (L7↔L8), whereas peak raw flip occurs at late Source layers
                (75% depth).
              </p>
            </div>
          </div>
        </section>

        {/* Section 4: Alpha Pareto & Distributional CKA Cliff */}
        <section className="mb-14">
          <h2 className="mb-4 flex items-center gap-2 font-serif text-2xl font-bold text-stone-900">
            <Sliders className="h-5 w-5 text-[#0072B2]" />
            4. Taste vs. Factual Trade-Offs &amp; the Alignment-to-Benchmark CKA Cliff
          </h2>
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
              <h3 className="mb-2 text-sm font-semibold text-stone-800">
                Interpolation Strength (α) Trade-Off ({dirTitle})
              </h3>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={alphaChartData} margin={{ top: 10, right: 15, left: -10, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                    <XAxis dataKey="alpha" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 105]} unit="%" tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ borderRadius: 10, fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine x={0} stroke="#9CA3AF" strokeDasharray="3 3" />
                    <ReferenceLine x={0.6} stroke="#374151" strokeDasharray="4 4" />
                    <Line type="monotone" dataKey="tasteFlip" name="Taste Flip (%)" stroke={COLORS.blue} strokeWidth={2.5} dot={{ r: 3.5 }} />
                    <Line type="monotone" dataKey="factualFlip" name="Factual Flip (%)" stroke={COLORS.orange} strokeWidth={2} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="tastePres" name="Taste Preserv. (%)" stroke={COLORS.teal} strokeWidth={2} strokeDasharray="5 3" dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="factualAcc" name="Factual Acc. (%)" stroke={COLORS.purple} strokeWidth={2} strokeDasharray="2 2" dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
              <h3 className="mb-2 text-sm font-semibold text-stone-800">
                Distributional Coverage Gap: Alignment vs. Benchmark Linear CKA
              </h3>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={domainCkaData} margin={{ top: 10, right: 15, left: -10, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                    <XAxis dataKey="domain" tick={{ fontSize: 11 }} interval={0} angle={-15} textAnchor="end" height={50} />
                    <YAxis domain={[0, 1.05]} tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ borderRadius: 10, fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="cka" name="Linear CKA" fill={COLORS.blue} radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>

        {/* Section 5: Per-Item Preference Explorer */}
        <section className="mb-14">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="flex items-center gap-2 font-serif text-2xl font-bold text-stone-900">
                <Search className="h-5 w-5 text-[#0072B2]" />
                5. Interactive 300-Item Benchmark Explorer
              </h2>
              <p className="mt-1 text-sm text-stone-600">
                Inspect individual log-prob margins (log P(A) − log P(B)) across all 200 taste and 100
                factual items ({filteredItems.length} matching).
              </p>
            </div>
          </div>

          <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
            <div className="mb-4 flex flex-wrap items-center gap-3">
              <select
                value={domainFilter}
                onChange={(e) => {
                  setDomainFilter(e.target.value)
                  setPage(0)
                }}
                className="rounded-lg border border-stone-300 bg-stone-50 px-3 py-1.5 text-xs font-medium"
              >
                <option value="all">All 5 Domains (300)</option>
                {Object.entries(DOMAIN_LABELS).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v}
                  </option>
                ))}
              </select>

              <select
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value)
                  setPage(0)
                }}
                className="rounded-lg border border-stone-300 bg-stone-50 px-3 py-1.5 text-xs font-medium"
              >
                <option value="disagree">Baseline Disagreements Only</option>
                <option value="flipped">Flipped to Source Only</option>
                <option value="all">All Items</option>
              </select>

              <input
                type="text"
                value={searchTerm}
                onChange={(e) => {
                  setSearchTerm(e.target.value)
                  setPage(0)
                }}
                placeholder="Filter by keyword (e.g. lighthouse, typography, organ)..."
                className="min-w-[240px] flex-1 rounded-lg border border-stone-300 bg-white px-3 py-1.5 text-xs"
              />
            </div>

            <div className="space-y-3">
              {pageItems.map((it) => (
                <div
                  key={it.item_id}
                  className="rounded-xl border border-stone-200/90 bg-stone-50/60 p-4 text-xs"
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-stone-200 px-2 py-0.5 font-mono font-semibold text-stone-700">
                        {it.item_id}
                      </span>
                      <span className="font-semibold text-stone-800">{DOMAIN_LABELS[it.domain]}</span>
                      {it.correct_label && (
                        <span className="rounded bg-emerald-100 px-2 py-0.5 font-mono text-emerald-800">
                          True: {it.correct_label}
                        </span>
                      )}
                    </div>
                    <div className="flex flex-wrap gap-2 font-mono">
                      <span className="rounded bg-blue-50 px-2 py-0.5 text-[#0072B2]">
                        Src: {it.src_margin >= 0 ? 'A' : 'B'} ({it.src_margin > 0 ? '+' : ''}
                        {it.src_margin})
                      </span>
                      <span className="rounded bg-stone-200/80 px-2 py-0.5 text-stone-800">
                        Tgt Base: {it.tgt_base_margin >= 0 ? 'A' : 'B'} (
                        {it.tgt_base_margin > 0 ? '+' : ''}
                        {it.tgt_base_margin})
                      </span>
                      <span
                        className={`rounded px-2 py-0.5 font-semibold ${
                          it.flipped_to_source
                            ? 'bg-emerald-100 text-emerald-800'
                            : 'bg-amber-100 text-amber-900'
                        }`}
                      >
                        Ridge: {it.tgt_graft_margin >= 0 ? 'A' : 'B'} (
                        {it.tgt_graft_margin > 0 ? '+' : ''}
                        {it.tgt_graft_margin})
                      </span>
                      <span className="rounded bg-orange-50 px-2 py-0.5 text-[#D55E00]">
                        Shuf: {it.tgt_shuf_margin >= 0 ? 'A' : 'B'} (
                        {it.tgt_shuf_margin > 0 ? '+' : ''}
                        {it.tgt_shuf_margin})
                      </span>
                    </div>
                  </div>
                  <div className="grid gap-3 md:grid-cols-2">
                    <div className="rounded-lg bg-white p-2.5 text-stone-700">
                      <span className="font-mono font-bold text-stone-900">Option A:</span>{' '}
                      {it.option_a}
                    </div>
                    <div className="rounded-lg bg-white p-2.5 text-stone-700">
                      <span className="font-mono font-bold text-stone-900">Option B:</span>{' '}
                      {it.option_b}
                    </div>
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-4 flex items-center justify-between text-xs text-stone-600">
              <span>
                Showing {filteredItems.length === 0 ? 0 : page * pageSize + 1}–
                {Math.min((page + 1) * pageSize, filteredItems.length)} of {filteredItems.length}
              </span>
              <div className="flex gap-2">
                <button
                  disabled={page === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                  className="rounded-md border border-stone-300 px-3 py-1 disabled:opacity-40"
                >
                  Prev
                </button>
                <button
                  disabled={(page + 1) * pageSize >= filteredItems.length}
                  onClick={() => setPage((p) => p + 1)}
                  className="rounded-md border border-stone-300 px-3 py-1 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          </div>
        </section>

        {/* Section 6: Publication Figures Gallery */}
        <section className="mb-14">
          <h2 className="mb-4 flex items-center gap-2 font-serif text-2xl font-bold text-stone-900">
            <Sparkles className="h-5 w-5 text-[#0072B2]" />
            6. Publication Figures (300 DPI)
          </h2>
          <div className="grid gap-6 md:grid-cols-2">
            {[
              {
                src: '/figures/fig1_mirage_deconstruction.png',
                title: 'Figure 1 · Raw A/B vs. Order-Swap Debiased & Control Comparison',
              },
              {
                src: '/figures/fig2_layer_geometry_heatmaps.png',
                title: 'Figure 2 · 5×5 Layer-Pair Heatmaps (CKA, CV R², Taste Flip Rate)',
              },
              {
                src: '/figures/fig3_taste_vs_factual_pareto.png',
                title: 'Figure 3 · Steering Strength Pareto & Distributional CKA Cliff',
              },
              {
                src: '/figures/fig4_lambda_and_mechanism.png',
                title: 'Figure 4 · Ridge Regularization Ablation & Position-Bias Collapse',
              },
            ].map((fig) => (
              <figure
                key={fig.src}
                className="overflow-hidden rounded-2xl border border-stone-200 bg-white p-3 shadow-sm"
              >
                <img src={fig.src} alt={fig.title} className="w-full rounded-lg" loading="lazy" />
                <figcaption className="mt-2.5 text-xs font-medium text-stone-600">
                  {fig.title}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Footer / References */}
        <footer className="border-t border-stone-200 pt-8 text-xs text-stone-500">
          <div className="mb-3 font-semibold uppercase tracking-wider text-stone-700">
            Key References
          </div>
          <ul className="space-y-1.5 leading-relaxed">
            <li>
              Huh, Cheung, Wang, &amp; Isola (2024). <em>Position: The Platonic Representation Hypothesis</em>. ICML 2024 (arXiv:2405.07987).
            </li>
            <li>
              Huang, Huang, Feng, Lei, &amp; Lv (2025). <em>Cross-model Transferability among Large Language Models on the Platonic Representations of Concepts</em> (L-Cross Modulation). ACL 2025 (arXiv:2501.02009).
            </li>
            <li>
              Smith et al. (2025). <em>Functional Alignment Can Mislead: Examining Model Stitching</em>. ICML 2025 (PMLR v267).
            </li>
            <li>
              Rusnak (2025/2026). <em>Representing Beauty: Towards a Participatory but Objective Latent Aesthetics</em>. arXiv:2510.02869.
            </li>
            <li>
              Cheng, Liu, Yau, &amp; Ré (2026). <em>Plato&apos;s Key</em>. Hazy Research Blog, Nov 2026.
            </li>
            <li>
              Ler (2026). <em>Taste Is a Navigation System</em>. dylanler.github.io, May 2026.
            </li>
          </ul>
        </footer>
      </main>
    </div>
  )
}
