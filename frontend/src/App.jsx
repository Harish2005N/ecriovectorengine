import { useState, useEffect, useCallback } from "react"
import {
  BarChart, Bar, LineChart, Line, ScatterChart, Scatter,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, PieChart,
  Pie, Cell, Area, AreaChart,
} from "recharts"
import {
  getHealth, getDatasetInfo, getEngines, getConfig, search,
  runBenchmark, getBenchmarkResults, getCharts, chartUrl,
} from "./api.js"

const TABS = [
  "Overview",
  "Vector Search",
  "Performance Comparison",
  "Benchmark Configuration",
  "Technical Information",
]

function cn(...classes) {
  return classes.filter(Boolean).join(" ")
}

function Card({ title, value }) {
  return (
    <div className="Card">
      <div className="card-value">{value}</div>
      <div className="card-title">{title}</div>
    </div>
  )
}

export default function App() {
  const [theme, setTheme] = useState(localStorage.getItem("theme") || "dark")
  const [activeTab, setActiveTab] = useState(TABS[0])
  const [dataset, setDataset] = useState(null)
  const [engines, setEngines] = useState([])
  const [config, setConfig] = useState(null)
  const [health, setHealth] = useState(null)

  // Search
  const [query, setQuery] = useState("word_000001")
  const [searchK, setSearchK] = useState(10)
  const [searchEngine, setSearchEngine] = useState("numpy-bf-fp32")
  const [nlist, setNlist] = useState(200)
  const [nprobe, setNprobe] = useState(20)
  const [precision, setPrecision] = useState("fp32")
  const [searchResult, setSearchResult] = useState(null)
  const [searchError, setSearchError] = useState(null)
  const [searching, setSearching] = useState(false)

  // Benchmark
  const [benchN, setBenchN] = useState(100)
  const [benchK, setBenchK] = useState(10)
  const [benchNlist, setBenchNlist] = useState(200)
  const [benchNprobe, setBenchNprobe] = useState(20)
  const [benchQmode, setBenchQmode] = useState("fp32")
  const [benchImpl, setBenchImpl] = useState("all")
  const [benchRows, setBenchRows] = useState([])
  const [benchRunning, setBenchRunning] = useState(false)
  const [benchMessage, setBenchMessage] = useState("")

  // Charts
  const [charts, setCharts] = useState([])
  const [resultsRows, setResultsRows] = useState([])

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme)
    localStorage.setItem("theme", theme)
  }, [theme])

  useEffect(() => {
    Promise.all([getHealth(), getDatasetInfo(), getEngines(), getConfig()])
      .then(([h, d, e, c]) => {
        setHealth(h)
        setDataset(d)
        setEngines(Array.isArray(e) ? e : (e?.engines || []))
        setConfig(c)
      })
      .catch((err) => console.warn("init load failed", err))
    getCharts().then((c) => setCharts(c.charts || [])).catch(() => {})
    getBenchmarkResults().then((r) => setResultsRows(r?.rows || [])).catch(() => {})
  }, [])

  const handleSearch = async (e) => {
    e.preventDefault()
    setSearching(true); setSearchError(null)
    try {
      const data = await search({ word: query, k: searchK, engine: searchEngine, nlist, nprobe, precision })
      setSearchResult(data)
    } catch (err) {
      setSearchError(err.message)
    } finally {
      setSearching(false)
    }
  }

  const handleBenchmark = async (e) => {
    e.preventDefault()
    setBenchRunning(true); setBenchMessage("")
    try {
      const data = await runBenchmark({
        num_queries: benchN,
        k: benchK,
        nlist: benchNlist,
        nprobe: benchNprobe,
        quantization_mode: benchQmode,
        search_implementation: benchImpl,
      })
      setBenchMessage(data.message)
      setBenchRows(data.rows || [])
    } catch (err) {
      setBenchMessage(err.message)
    } finally {
      setBenchRunning(false)
    }
  }

  const toggleTheme = () => setTheme((t) => (t === "dark" ? "light" : "dark"))

  return (
    <div className={cn("app", theme === "dark" ? "theme-dark" : "theme-light")}>
      <header className="header">
        <div className="header-inner">
          <div className="brand">
            <span className="brand-mark">VS</span>
            <span className="brand-name">Vector Search Engine</span>
          </div>
          <nav className="nav">
            <button onClick={toggleTheme} className="icon-btn" aria-label="Toggle theme">
              {theme === "dark" ? "☀️" : "🌙"}
            </button>
          </nav>
        </div>
      </header>

      <nav className="tabs">
        {TABS.map((tab) => (
          <button
            key={tab}
            type="button"
            onClick={() => setActiveTab(tab)}
            className={cn("tab", activeTab === tab && "active")}
          >
            {tab}
          </button>
        ))}
      </nav>

      <main className="page">
        <section id="overview" className={cn("section", activeTab === "Overview" && "active")}>
          <h2>Overview</h2>
          <div className="grid grid-4">
            <Card title="Vocabulary Size" value={dataset ? dataset.num_vectors.toLocaleString() : "–"} />
            <Card title="Embedding Dimension" value={dataset ? dataset.dim : "–"} />
            <Card title="Search Engines" value={engines.length} />
            <Card title="Dataset Memory" value={dataset ? dataset.memory_mb.toFixed(2) + " MB" : "–"} />
          </div>
          <div className="muted">Source: {dataset ? dataset.source : "–"}</div>
          {health && <div className="muted">Status: {health.status} &nbsp;|&nbsp; Dataset: {health.dataset_loaded ? "loaded" : "not loaded"} &nbsp;|&nbsp; Engines: {health.engines_initialized ? "initialized" : "not initialized"}</div>}
        </section>

        <section id="vector-search" className={cn("section", activeTab === "Vector Search" && "active")}>
          <h2>Vector Search</h2>
          <div className="panel">
            <form onSubmit={handleSearch} className="search-form">
              <label>Word</label>
              <input value={query} onChange={(e) => setQuery(e.target.value)} />
              <label>K</label>
              <input type="number" value={searchK} onChange={(e) => setSearchK(parseInt(e.target.value) || 10)} min="1" max="100" />
              <label>Engine</label>
              <select value={searchEngine} onChange={(e) => setSearchEngine(e.target.value)}>
                {engines.map((e) => <option key={e.id} value={e.id}>{e.name} ({e.precision})</option>)}
              </select>
              <label>IVF nlist</label>
              <input type="number" value={nlist} onChange={(e) => setNlist(parseInt(e.target.value) || 200)} />
              <label>IVF nprobe</label>
              <input type="number" value={nprobe} onChange={(e) => setNprobe(parseInt(e.target.value) || 20)} />
              <label>Precision</label>
              <select value={precision} onChange={(e) => setPrecision(e.target.value)}>
                <option value="fp32">FP32</option>
                <option value="int8">INT8</option>
              </select>
              <button type="submit" disabled={searching} className="btn primary">
                {searching ? "Searching…" : "Search"}
              </button>
            </form>
            {searchError && <div className="error">Error: {searchError}</div>}
            {searchResult && (
              <div className="results">
                <h3>Results for "{searchResult.word}" ({searchResult.engine}, {searchResult.precision.toUpperCase()})</h3>
                <div className="result-meta">
                  <span>Latency: {searchResult.latency_ms.toFixed(3)} ms</span>
                  <span>k = {searchResult.k}</span>
                </div>
                <div className="result-list">
                  {searchResult.words.map((w, i) => (
                    <div key={i} className="result-item">
                      <span className="rank">#{i + 1}</span>
                      <span className="word">{w}</span>
                      <span className="score">{searchResult.scores[i].toFixed(4)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>

        <section id="performance" className={cn("section", activeTab === "Performance Comparison" && "active")}>
          <h2>Performance Comparison</h2>
          <div className="charts-grid">
            {charts.map((c) => (
              <div key={c.name} className="chart-card">
                <img src={chartUrl(c.name)} alt={c.name} className="chart-img" />
              </div>
            ))}
            {charts.length === 0 && <div className="muted">No charts available. Run benchmarks to generate charts.</div>}
          </div>
          {resultsRows.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Engine</th><th>Queries</th><th>K</th><th>QPS</th><th>Mean Latency (ms)</th><th>Recall@10</th><th>Memory (MB)</th></tr>
                </thead>
                <tbody>
                  {resultsRows.map((r, idx) => (
                    <tr key={`${r.engine}-${r.query_load}-${idx}`}>
                      <td>{r.engine}</td>
                      <td>{r.query_load}</td>
                      <td>{r.k}</td>
                      <td>{Number(r.qps).toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                      <td>{Number(r.mean_latency_ms).toFixed(2)}</td>
                      <td>{Number(r.recall_at_10).toFixed(3)}</td>
                      <td>{Number(r.memory_mb).toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section id="benchmark-config" className={cn("section", activeTab === "Benchmark Configuration" && "active")}>
          <h2>Benchmark Configuration</h2>
          <div className="panel">
            <form onSubmit={handleBenchmark} className="bench-form">
              <div className="form-row">
                <label>Number of queries</label>
                <input type="number" value={benchN} onChange={(e) => setBenchN(parseInt(e.target.value) || 100)} min="1" max="5000" />
                <label>K</label>
                <input type="number" value={benchK} onChange={(e) => setBenchK(parseInt(e.target.value) || 10)} min="1" max="100" />
                <label>IVF nlist</label>
                <input type="number" value={benchNlist} onChange={(e) => setBenchNlist(parseInt(e.target.value) || 200)} />
                <label>IVF nprobe</label>
                <input type="number" value={benchNprobe} onChange={(e) => setBenchNprobe(parseInt(e.target.value) || 20)} />
              </div>
              <div className="form-row">
                <label>Quantization mode</label>
                <select value={benchQmode} onChange={(e) => setBenchQmode(e.target.value)}>
                  <option value="fp32">FP32</option>
                  <option value="int8">INT8</option>
                </select>
                <label>Search implementation</label>
                <select value={benchImpl} onChange={(e) => setBenchImpl(e.target.value)}>
                  <option value="all">All engines</option>
                  {engines.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}
                </select>
              </div>
              <button type="submit" disabled={benchRunning} className="btn primary">
                {benchRunning ? "Running benchmarks…" : "Run Benchmark"}
              </button>
              {benchMessage && <div className="muted">{benchMessage}</div>}
            </form>
          </div>
          {benchRows.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Engine</th><th>Queries</th><th>K</th><th>QPS</th><th>Mean Latency (ms)</th><th>Recall@10</th><th>Memory (MB)</th></tr>
                </thead>
                <tbody>
                  {benchRows.map((r) => (
                    <tr key={`${r.engine}-${r.query_load}`}>
                      <td>{r.engine}</td><td>{r.query_load}</td><td>{r.k}</td>
                      <td>{r.qps.toLocaleString(undefined, { minimumFractionDigits: 0, maximumFractionDigits: 0 })}</td>
                      <td>{r.mean_latency_ms.toFixed(2)}</td>
                      <td>{r.recall_at_10.toFixed(3)}</td>
                      <td>{r.memory_mb.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section id="technical" className={cn("section", activeTab === "Technical Information" && "active")}>
          <h2>Technical Information</h2>
          <div className="grid grid-2">
            <div className="panel">
              <h3>What are word embeddings?</h3>
              <p>Dense vector representations of words where semantically similar words are close in vector space. This project uses GloVe 6B embeddings (400k vocabulary, 50/100/200/300 dims).</p>
              <h3>How does vector search work?</h3>
              <p>Given a query vector, find the nearest corpus vectors by similarity (cosine similarity). Exact search scans everything; approximate methods trade a little accuracy for speed.</p>
              <h3>What is brute-force search?</h3>
              <p>Exact nearest-neighbor: compute similarity against every vector. Ground-truth reference, O(N·D) per query.</p>
            </div>
            <div className="panel">
              <h3>What is IVF?</h3>
              <p>Inverted File Index: K-Means clusters the corpus; at query time only the nearest nprobe clusters are scanned. Approximate, much faster.</p>
              <h3>What is SIMD?</h3>
              <p>Single Instruction Multiple Data — CPU vector instructions (AVX-512/AVX2) that process multiple floats per cycle. Mojo exposes these directly.</p>
              <h3>What is INT8 quantization?</h3>
              <p>Represent vectors as 8-bit integers with a scale factor, cutting memory ~4× vs FP32 with small accuracy loss.</p>
            </div>
            <div className="panel">
              <h3>What is Mojo?</h3>
              <p>A systems language for AI infrastructure with first-class SIMD, used here for optimized search kernels.</p>
              <h3>What is Modular MAX?</h3>
              <p>A graph-based inference framework. We build a MAX graph computing cosine similarity and execute it through the MAX engine.</p>
              <h3>Limitations</h3>
              <p>No GPU detected; all execution is CPU. Mojo/MAX toolchains were not installable in this environment, so NumPy fallbacks mirror their algorithms.</p>
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}
