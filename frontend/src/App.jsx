import { useCallback, useRef, useState } from 'react'
import './App.css'

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

function App() {
  const [previewUrl, setPreviewUrl] = useState(null)
  const [file, setFile] = useState(null)
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const inputRef = useRef(null)

  const selectFile = useCallback((selected) => {
    if (!selected) return
    setFile(selected)
    setResults(null)
    setError(null)
    setPreviewUrl(URL.createObjectURL(selected))
  }, [])

  const handleDrop = useCallback(
    (e) => {
      e.preventDefault()
      setIsDragging(false)
      const dropped = e.dataTransfer.files?.[0]
      selectFile(dropped)
    },
    [selectFile],
  )

  const handleSearch = useCallback(async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    setResults(null)
    try {
      const formData = new FormData()
      formData.append('file', file)
      const res = await fetch(`${API_BASE}/search`, { method: 'POST', body: formData })
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || `Request failed (${res.status})`)
      }
      setResults(data.results)
    } catch (err) {
      setError(err.message || 'Something went wrong. Is the backend running?')
    } finally {
      setLoading(false)
    }
  }, [file])

  return (
    <div className="page">
      <h1>Visual Product Search</h1>
      <p className="subtitle">Upload a product photo to find the Top-5 most visually similar items.</p>

      <div
        className={`dropzone ${isDragging ? 'dragging' : ''}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setIsDragging(true)
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        {previewUrl ? (
          <img src={previewUrl} alt="Upload preview" className="preview" />
        ) : (
          <p>Drag & drop an image here, or click to browse</p>
        )}
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => selectFile(e.target.files?.[0])}
        />
      </div>

      <button className="search-btn" onClick={handleSearch} disabled={!file || loading}>
        {loading ? 'Searching...' : 'Search'}
      </button>

      {error && <p className="error">{error}</p>}

      {results && (
        <div className="results-grid">
          {results.map((r) => (
            <div className="result-card" key={r.product_id}>
              <img src={`${API_BASE}${r.image_url}`} alt={r.name} />
              <div className="result-info">
                <p className="result-name">{r.name}</p>
                <p className="result-category">{r.category}</p>
                <p className="result-score">{(r.score * 100).toFixed(1)}% match</p>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

export default App
