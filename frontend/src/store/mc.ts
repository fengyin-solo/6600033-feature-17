import { defineStore } from 'pinia'
import { ref, computed } from 'vue'

export interface MCScenario {
  id: string
  name: string
  description: string
  params: Record<string, number>
  category: string
}

export interface MCResult {
  scenario: string
  iterations: number
  estimate: number
  trueValue?: number
  error?: number
  samples: number[]
  convergence: number[]
}

export interface HypTestResult {
  testType: string
  statistic: number
  pValue: number
  significant: boolean
  alpha: number
  df?: number
}

function normalRandom(): number {
  let u = 0, v = 0
  while (u === 0) u = Math.random()
  while (v === 0) v = Math.random()
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v)
}

const CHUNK_SIZE = 200

interface MCState {
  samples: number[]
  convergence: number[]
  scenario: string
  iterations: number
}

function initState(scenario: MCScenario, n: number): MCState & { extra: any } {
  const base: MCState = { samples: [], convergence: [], scenario: scenario.id, iterations: n }
  if (scenario.id === 'pi') return { ...base, extra: { inside: 0 } }
  if (scenario.id === 'brownian') return { ...base, extra: { pos: 0, dt: scenario.params.dt || 0.01 } }
  if (scenario.id === 'option') {
    const { S0 = 100, K = 105, r = 0.05, sigma = 0.2, T = 1 } = scenario.params
    return { ...base, extra: { payoffSum: 0, S0, K, r, sigma, T } }
  }
  if (scenario.id === 'random_walk') return { ...base, extra: { pos: 0 } }
  if (scenario.id === 'diffusion') {
    const { D = 1, dt = 0.01 } = scenario.params
    return { ...base, extra: { x: 0, y: 0, D, dt } }
  }
  const { p = 0.45, bankroll = 50, goal = 100 } = scenario.params
  return { ...base, extra: { ruinCount: 0, p, bankroll, goal } }
}

function processChunk(state: MCState & { extra: any }, scenario: MCScenario, start: number, end: number): void {
  const n = state.iterations
  if (scenario.id === 'pi') {
    for (let i = start; i < end; i++) {
      const x = Math.random() * 2 - 1, y = Math.random() * 2 - 1
      if (x * x + y * y <= 1) state.extra.inside++
      state.samples.push(x * x + y * y <= 1 ? 1 : 0)
      state.convergence.push((state.extra.inside / (i + 1)) * 4)
    }
  } else if (scenario.id === 'brownian') {
    const dt = state.extra.dt
    for (let i = start; i < end; i++) {
      state.extra.pos += normalRandom() * Math.sqrt(dt)
      state.samples.push(state.extra.pos)
    }
    state.convergence.push(...state.samples.slice(Math.max(0, start), Math.min(200, end)))
  } else if (scenario.id === 'option') {
    const { S0, K, r, sigma, T } = state.extra
    for (let i = start; i < end; i++) {
      const ST = S0 * Math.exp((r - 0.5 * sigma * sigma) * T + sigma * Math.sqrt(T) * normalRandom())
      const p = Math.max(ST - K, 0)
      state.extra.payoffSum += p
      state.samples.push(p)
      if ((i + 1) % 50 === 0) state.convergence.push((state.extra.payoffSum / (i + 1)) * Math.exp(-r * T))
    }
  } else if (scenario.id === 'random_walk') {
    for (let i = start; i < end; i++) {
      state.extra.pos += Math.random() > 0.5 ? 1 : -1
      state.samples.push(state.extra.pos)
    }
    state.convergence.push(...state.samples.slice(Math.max(0, start), Math.min(200, end)))
  } else if (scenario.id === 'diffusion') {
    const { D, dt } = state.extra
    for (let i = start; i < end; i++) {
      state.extra.x += normalRandom() * Math.sqrt(2 * D * dt)
      state.extra.y += normalRandom() * Math.sqrt(2 * D * dt)
      state.samples.push(Math.sqrt(state.extra.x * state.extra.x + state.extra.y * state.extra.y))
    }
    state.convergence.push(...state.samples.slice(Math.max(0, start), Math.min(200, end)))
  } else {
    const { p, bankroll, goal } = state.extra
    for (let i = start; i < end; i++) {
      let money = bankroll
      let steps = 0
      while (money > 0 && money < goal && steps < 10000) { money += Math.random() < p ? 1 : -1; steps++ }
      if (money <= 0) state.extra.ruinCount++
      state.samples.push(money <= 0 ? 0 : 1)
      state.convergence.push(state.extra.ruinCount / (i + 1))
    }
  }
}

function finalizeResult(state: MCState & { extra: any }, scenario: MCScenario): MCResult {
  const n = state.iterations
  if (scenario.id === 'pi') {
    const estimate = (state.extra.inside / n) * 4
    return { scenario: 'pi', iterations: n, estimate, trueValue: Math.PI, error: Math.abs(estimate - Math.PI), samples: state.samples, convergence: state.convergence }
  }
  if (scenario.id === 'brownian') {
    return { scenario: 'brownian', iterations: n, estimate: state.extra.pos, samples: state.samples, convergence: state.convergence }
  }
  if (scenario.id === 'option') {
    const { r, T } = state.extra
    return { scenario: 'option', iterations: n, estimate: (state.extra.payoffSum / n) * Math.exp(-r * T), samples: state.samples, convergence: state.convergence }
  }
  if (scenario.id === 'random_walk') {
    return { scenario: 'random_walk', iterations: n, estimate: state.extra.pos, samples: state.samples, convergence: state.convergence }
  }
  if (scenario.id === 'diffusion') {
    return { scenario: 'diffusion', iterations: n, estimate: Math.sqrt(state.extra.x * state.extra.x + state.extra.y * state.extra.y), samples: state.samples, convergence: state.convergence }
  }
  return { scenario: 'gambler', iterations: n, estimate: state.extra.ruinCount / n, samples: state.samples, convergence: state.convergence }
}

export const SCENARIOS: MCScenario[] = [
  { id: 'pi', name: '圆周率π估算', description: '随机投点估算π值，观察收敛过程', params: {}, category: '基础' },
  { id: 'brownian', name: '布朗运动模拟', description: '粒子热运动随机路径模拟', params: { dt: 0.01 }, category: '物理' },
  { id: 'option', name: '欧式期权定价', description: 'Black-Scholes期权价格蒙特卡洛估算', params: { S0: 100, K: 105, r: 0.05, sigma: 0.2, T: 1 }, category: '金融' },
  { id: 'random_walk', name: '随机游走', description: '一维离散随机游走轨迹模拟', params: {}, category: '基础' },
  { id: 'diffusion', name: '粒子扩散', description: '二维粒子随机扩散位移分析', params: { D: 1, dt: 0.01 }, category: '物理' },
  { id: 'gambler', name: '赌徒破产', description: '不利赌局下资金耗尽概率估算', params: { p: 0.45, bankroll: 50, goal: 100 }, category: '概率' }
]

export const useMCStore = defineStore('mc', () => {
  const currentScenario = ref<MCScenario>(SCENARIOS[0])
  const iterations = ref(1000)
  const result = ref<MCResult | null>(null)
  const testResult = ref<HypTestResult | null>(null)
  const isRunning = ref(false)
  const progress = ref(0)
  const cancelRequested = ref(false)
  const liveConvergence = ref<number[]>([])

  async function runSimulation() {
    if (isRunning.value) return
    isRunning.value = true
    progress.value = 0
    cancelRequested.value = false
    result.value = null
    liveConvergence.value = []

    const scenario = currentScenario.value
    const n = iterations.value
    const state = initState(scenario, n)

    for (let i = 0; i < n; i += CHUNK_SIZE) {
      if (cancelRequested.value) break
      const end = Math.min(i + CHUNK_SIZE, n)
      processChunk(state, scenario, i, end)
      progress.value = Math.min(100, Math.round((end / n) * 100))
      liveConvergence.value = state.convergence.slice()
      await new Promise(resolve => setTimeout(resolve, 0))
    }

    if (!cancelRequested.value) {
      result.value = finalizeResult(state, scenario)
    }

    progress.value = 0
    isRunning.value = false
    cancelRequested.value = false
  }

  function cancelSimulation() {
    if (isRunning.value) cancelRequested.value = true
  }

  function runTest(g1: number[], g2: number[]) {
    const n1 = g1.length, n2 = g2.length
    const m1 = g1.reduce((a, b) => a + b, 0) / n1
    const m2 = g2.reduce((a, b) => a + b, 0) / n2
    const v1 = g1.reduce((s, x) => s + (x - m1) ** 2, 0) / (n1 - 1)
    const v2 = g2.reduce((s, x) => s + (x - m2) ** 2, 0) / (n2 - 1)
    const se = Math.sqrt(v1 / n1 + v2 / n2)
    const t = (m1 - m2) / se
    const df = Math.round((v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)))
    const pValue = 2 * (1 - Math.min(0.9999, Math.abs(t) / (Math.abs(t) + Math.sqrt(df))))
    testResult.value = { testType: 'Welch T检验', statistic: Math.round(t * 1000) / 1000, pValue: Math.round(pValue * 10000) / 10000, significant: pValue < 0.05, alpha: 0.05, df }
  }

  function setScenario(s: MCScenario) {
    if (isRunning.value) cancelSimulation()
    currentScenario.value = s
    result.value = null
    liveConvergence.value = []
  }

  const convergenceData = computed(() => {
    const data = isRunning.value ? liveConvergence.value : (result.value?.convergence ?? [])
    return data.slice(0, 200).map((v, i): [number, number] => [i, Math.round(v * 100000) / 100000])
  })

  const histogramData = computed(() => {
    if (!result.value) return { xAxis: [] as number[], data: [] as number[] }
    const s = result.value.samples.slice(0, 1000)
    const mn = Math.min(...s), mx = Math.max(...s)
    const bins = 20, bs = (mx - mn) / bins || 1
    const counts = new Array(bins).fill(0)
    s.forEach(v => { counts[Math.min(bins - 1, Math.floor((v - mn) / bs))]++ })
    return { xAxis: Array.from({ length: bins }, (_, i) => Math.round((mn + i * bs) * 100) / 100), data: counts }
  })

  return { currentScenario, iterations, result, testResult, isRunning, progress, convergenceData, histogramData, runSimulation, cancelSimulation, runTest, setScenario }
})
