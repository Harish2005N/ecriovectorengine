// Browser API client for the Vector Search Engine backend.

const BASE = ""

export async function api(path, opts = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...opts.headers },
    ...opts,
  })
  if (!res.ok) {
    const text = await res.text().catch(() => "")
    throw new Error(text || `Request failed ${res.status}`)
  }
  const ct = res.headers.get("content-type") || ""
  if (ct.includes("application/json")) return res.json()
  return res.text()
}

export const getHealth = () => api("/api/health")
export const getDatasetInfo = () => api("/api/dataset/info")
export const getEngines = () => api("/api/engines")
export const getConfig = () => api("/api/config")
export const search = (body) => api("/api/search", { method: "POST", body: JSON.stringify(body) })
export const runBenchmark = (body) =>
  api("/api/benchmark/run", { method: "POST", body: JSON.stringify(body) })
export const getBenchmarkResults = () => api("/api/benchmark/results")
export const getCharts = () => api("/api/benchmark/charts")
export const chartUrl = (name) => `${BASE}/api/benchmark/charts/${name}`
