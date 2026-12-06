import { useState, useRef, useEffect, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import axios from 'axios'
import { Send, FileText, Upload, AlertCircle, Trash2, ArrowLeft, CheckCircle2, Loader2, X } from 'lucide-react'

const API = 'http://localhost:8000'
const SESSION_ID = 'session-' + Math.random().toString(36).slice(2, 9)

const ACCEPTED_TYPES = {
  'application/pdf': ['.pdf'],
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
  'text/csv': ['.csv'],
  'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx'],
  'text/plain': ['.txt'],
  'text/markdown': ['.md'],
  'application/vnd.openxmlformats-officedocument.presentationml.presentation': ['.pptx'],
}

// ─── Upload Page ──────────────────────────────────────────────────────────────

function UploadPage({ onEnterChat }) {
  const [pendingFiles, setPendingFiles] = useState([])
  const [ingesting, setIngesting] = useState(false)
  const [indexedFiles, setIndexedFiles] = useState([])
  const [ingestError, setIngestError] = useState(null)

  useEffect(() => {
    axios.get(`${API}/files`)
      .then(r => setIndexedFiles(r.data.files || []))
      .catch(() => {})
  }, [])

  const onDrop = useCallback(accepted => {
    setPendingFiles(prev => {
      const existing = new Set(prev.map(f => f.name))
      return [...prev, ...accepted.filter(f => !existing.has(f.name))]
    })
    setIngestError(null)
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: ACCEPTED_TYPES,
  })

  const removePending = name =>
    setPendingFiles(prev => prev.filter(f => f.name !== name))

  const handleIngest = async () => {
    if (!pendingFiles.length) return
    setIngesting(true)
    setIngestError(null)
    try {
      const form = new FormData()
      pendingFiles.forEach(f => form.append('files', f))
      const res = await axios.post(`${API}/ingest`, form)
      setIndexedFiles(prev => {
        const existing = new Set(prev)
        return [...prev, ...res.data.files.filter(n => !existing.has(n))]
      })
      setPendingFiles([])
    } catch (e) {
      setIngestError(e.response?.data?.detail || 'Indexing failed. Check that the backend is running.')
    } finally {
      setIngesting(false)
    }
  }

  const handleClearIndex = async () => {
    if (!window.confirm('Remove all indexed documents?')) return
    try {
      await axios.delete(`${API}/files`)
      setIndexedFiles([])
    } catch {
      // ignore clear errors
    }
  }

  return (
    <div className="upload-page">
      <div className="upload-hero">
        <div className="upload-logo">ContextIQ</div>
        <p className="upload-tagline">Enterprise Document Intelligence</p>
        <p className="upload-desc">
          Upload your documents — PDFs, Word, PowerPoint, Spreadsheets, Markdown, or plain text.<br />
          ContextIQ indexes them and answers your questions with exact source citations.
        </p>
      </div>

      <div className="upload-card">
        <div {...getRootProps()} className={`drop-zone-lg ${isDragActive ? 'active' : ''}`}>
          <input {...getInputProps()} />
          <Upload size={32} className="upload-icon" />
          <p className="drop-primary">
            {isDragActive ? 'Drop your files here…' : 'Drag & drop documents here'}
          </p>
          <p className="drop-secondary">
            or click to browse — PDF, DOCX, PPTX, XLSX, CSV, TXT, MD
          </p>
        </div>

        {pendingFiles.length > 0 && (
          <div className="pending-section">
            <div className="section-label">Ready to index</div>
            <div className="file-list">
              {pendingFiles.map((f, i) => (
                <div key={i} className="file-item">
                  <FileText size={14} />
                  <span className="name">{f.name}</span>
                  <span className="file-size">{(f.size / 1024).toFixed(0)} KB</span>
                  <button className="remove-btn" onClick={() => removePending(f.name)}>✕</button>
                </div>
              ))}
            </div>
            {ingestError && <div className="error-banner">{ingestError}</div>}
            <button
              className="btn btn-primary btn-full"
              onClick={() => void handleIngest()}
              disabled={ingesting}
            >
              {ingesting
                ? <><Loader2 size={15} className="spin" /> Indexing…</>
                : `Index ${pendingFiles.length} file${pendingFiles.length > 1 ? 's' : ''}`
              }
            </button>
          </div>
        )}

        {indexedFiles.length > 0 && (
          <div className="indexed-section">
            <div className="section-label">
              Indexed documents
              <button className="clear-link" onClick={() => void handleClearIndex()}>clear all</button>
            </div>
            <div className="file-list">
              {indexedFiles.map((name, i) => (
                <div key={i} className="file-item indexed">
                  <CheckCircle2 size={14} className="check-icon" />
                  <span className="name">{name}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        <button
          className="btn btn-primary btn-full btn-start"
          onClick={onEnterChat}
          disabled={indexedFiles.length === 0}
        >
          Start Chatting →
        </button>
        {indexedFiles.length === 0 && (
          <p className="hint">Index at least one document to start chatting</p>
        )}
      </div>
    </div>
  )
}

// ─── Chat Page ────────────────────────────────────────────────────────────────

function ChatPage({ onBack }) {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [indexedFiles, setIndexedFiles] = useState([])
  const [selectedCitation, setSelectedCitation] = useState(null)
  const chatEndRef = useRef(null)

  useEffect(() => {
    axios.get(`${API}/files`)
      .then(r => setIndexedFiles(r.data.files || []))
      .catch(() => {})
  }, [])

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const handleClearSession = async () => {
    try {
      await axios.delete(`${API}/session/${SESSION_ID}`)
    } catch {
      // ignore
    }
    setMessages([])
  }

  const handleSend = async () => {
    const q = input.trim()
    if (!q || loading) return

    setMessages(prev => [...prev, { role: 'user', content: q }])
    setInput('')
    setLoading(true)

    setMessages(prev => [...prev, {
      role: 'assistant',
      content: '',
      citations: [],
      confident: true,
      streaming: true,
    }])

    try {
      const response = await fetch(`${API}/query/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, session_id: SESSION_ID }),
      })

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { value, done } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop()

        let eventType = null
        for (const line of lines) {
          if (line.startsWith('event: ')) {
            eventType = line.slice(7).trim()
          } else if (line.startsWith('data: ') && eventType) {
            const data = JSON.parse(line.slice(6))
            if (eventType === 'citations') {
              setMessages(prev => prev.map((m, i) =>
                i === prev.length - 1
                  ? { ...m, citations: data.citations, confident: data.confident, condensed_query: data.condensed_query }
                  : m
              ))
            } else if (eventType === 'token') {
              setMessages(prev => prev.map((m, i) =>
                i === prev.length - 1 ? { ...m, content: m.content + data.token } : m
              ))
            } else if (eventType === 'done') {
              setMessages(prev => prev.map((m, i) =>
                i === prev.length - 1 ? { ...m, streaming: false } : m
              ))
            } else if (eventType === 'error') {
              setMessages(prev => prev.map((m, i) =>
                i === prev.length - 1
                  ? { ...m, content: 'Error: ' + data.message, streaming: false }
                  : m
              ))
            }
            eventType = null
          }
        }
      }
    } catch (e) {
      setMessages(prev => prev.map((m, i) =>
        i === prev.length - 1
          ? { ...m, content: 'Connection error: ' + e.message, streaming: false }
          : m
      ))
    } finally {
      setLoading(false)
      setMessages(prev => prev.map((m, i) =>
        i === prev.length - 1 ? { ...m, streaming: false } : m
      ))
    }
  }

  const handleKeyDown = e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend() }
  }

  return (
    <div className="app">
      {/* Sidebar */}
      <div className="sidebar">
        <div className="logo">
          ContextIQ
          <span>Enterprise Document Assistant</span>
        </div>

        <button className="btn btn-ghost" onClick={onBack} style={{ gap: 6 }}>
          <ArrowLeft size={13} /> Upload more
        </button>

        {indexedFiles.length > 0 && (
          <div className="file-list">
            <div className="section-label-sm">Indexed documents</div>
            {indexedFiles.map((name, i) => (
              <div key={i} className="file-item">
                <CheckCircle2 size={13} className="check-icon" />
                <span className="name">{name}</span>
              </div>
            ))}
          </div>
        )}

        {messages.length > 0 && (
          <button className="btn btn-ghost" onClick={() => void handleClearSession()} style={{ marginTop: 'auto' }}>
            <Trash2 size={13} /> Clear chat
          </button>
        )}
      </div>

      {/* Main */}
      <div className="main">
        <div className="chat-area">
          {messages.length === 0 && (
            <div className="empty-state">
              <h2>Ask anything about your documents</h2>
              <p>
                {indexedFiles.length} document{indexedFiles.length !== 1 ? 's' : ''} indexed.
                Ask questions and get cited answers.
              </p>
            </div>
          )}

          {messages.map((msg, i) => (
            <div key={i} className={`message ${msg.role}`}>
              <div className="bubble">
                {msg.content}
                {msg.streaming && <span className="cursor">▋</span>}
              </div>

              {msg.role === 'assistant' && msg.condensed_query && msg.condensed_query !== messages[i - 1]?.content && (
                <div className="condensed-query">↳ searched: <em>{msg.condensed_query}</em></div>
              )}

              {msg.role === 'assistant' && msg.citations?.length > 0 && (
                <div className="citations">
                  {msg.citations.map((c, j) => (
                    <button key={`${j}-${c.source}`} className="citation-tag" onClick={() => setSelectedCitation(c)}>
                      <span className="doc">[{j + 1}]</span>
                      {c.source}{c.page ? ` · p${c.page}` : ' · table'}
                    </button>
                  ))}
                </div>
              )}

              {msg.role === 'assistant' && !msg.confident && !msg.streaming && (
                <div className="insufficient">
                  <AlertCircle size={12} /> Low confidence — answer may be incomplete
                </div>
              )}
            </div>
          ))}

          <div ref={chatEndRef} />
        </div>

        <div className="input-bar">
          <textarea
            rows={1}
            placeholder="Ask a question about your documents… (Enter to send)"
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={loading}
          />
          <button className="send-btn" onClick={handleSend} disabled={loading || !input.trim()}>
            <Send size={16} />
          </button>
        </div>
      </div>

      <SourceDrawer citation={selectedCitation} onClose={() => setSelectedCitation(null)} />
    </div>
  )
}

// ─── Source drawer ───────────────────────────────────────────────────────────

function SourceDrawer({ citation, onClose }) {
  if (!citation) return null
  return (
    <>
      {/* eslint-disable-next-line jsx-a11y/no-static-element-interactions */}
      <div className="drawer-backdrop" aria-hidden="true" onClick={onClose} onKeyDown={e => e.key === 'Escape' && onClose()} />
      <div className="drawer">
        <div className="drawer-header">
          <span>[{citation.rank}] {citation.source}{citation.page ? ` · p${citation.page}` : ' · table'}</span>
          <button className="drawer-close" onClick={onClose}><X size={16} /></button>
        </div>
        <div className="drawer-score">Relevance: {(citation.score * 100).toFixed(0)}%</div>
        <div className="drawer-body">{citation.text}</div>
      </div>
    </>
  )
}

// ─── App root ─────────────────────────────────────────────────────────────────

export default function App() {
  const [page, setPage] = useState('upload')

  if (page === 'chat') {
    return <ChatPage onBack={() => setPage('upload')} />
  }
  return <UploadPage onEnterChat={() => setPage('chat')} />
}
