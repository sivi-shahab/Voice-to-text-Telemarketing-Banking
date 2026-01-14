// pdf-viewer.tsx
"use client"

import { useEffect, useState } from "react"

function normalizeBase(u: string) {
  let x = (u || "").trim()
  if (x.endsWith(":")) x = x.slice(0, -1)
  while (x.endsWith("/")) x = x.slice(0, -1)
  return x
}

// const API_BASE_URL = normalizeBase(process.env.NEXT_PUBLIC_API_DB_URL || "http://10.158.32.26:8010")
const API_BASE_URL = normalizeBase(process.env.NEXT_PUBLIC_API_DB_URL || "https://dashboard-vctx.bankmega.local")

export function PDFViewer({
  ticket,
  onClose,
}: {
  ticket: {
    id?: string
    tiket_id?: string
    ticketNumber?: string
    title?: string
    pdfUrl?: string
  }
  onClose: () => void
}) {
  const [pdfUrl, setPdfUrl] = useState<string | null>(null)
  const [iframeKey, setIframeKey] = useState(0)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
  const load = async () => {
    setIsLoading(true)
    setError(null)

    // PAKAI URL DARI TOMBOL (handleViewPDF)
    if (ticket.pdfUrl) {
      console.log("[PDFViewer] pakai pdfUrl dari ticket:", ticket.pdfUrl)
      setPdfUrl(ticket.pdfUrl)
      setIframeKey(k => k + 1)
      setIsLoading(false)
      return
    }

    // fallback (jarang kepakai sekarang)
    const id = ticket.ticketNumber || ticket.tiket_id || ticket.id
    if (!id) { setError("ticket_id kosong"); setIsLoading(false); return }
    const url = `${API_BASE_URL}/api/view-stream/${encodeURIComponent(id)}`
    console.log("[PDFViewer] pakai fallback url:", url)
    setPdfUrl(url)
    setIframeKey(k => k + 1)
    setIsLoading(false)
  }
  load()
}, [ticket])

  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50">
      <div className="bg-white rounded-xl w-[95vw] h-[90vh] max-w-6xl overflow-hidden flex flex-col">
        <div className="flex items-center justify-between px-4 py-2 border-b">
          <div className="font-medium truncate">
            {ticket.title ?? ticket.ticketNumber ?? ticket.tiket_id ?? ticket.id}
          </div>
          <button onClick={onClose} className="px-3 py-1.5 border rounded hover:bg-muted">
            Tutup
          </button>
        </div>

        <div className="flex-1 relative bg-gray-50">
          {isLoading && (
            <div className="absolute inset-0 flex items-center justify-center bg-white/70 z-10 text-sm text-muted-foreground">
              Memuat PDF...
            </div>
          )}
          {error && (
            <div className="absolute inset-0 flex items-center justify-center bg-white/70 z-10 text-sm text-red-600">
              {error}
            </div>
          )}
          {pdfUrl && (
            <iframe
              key={iframeKey}
              src={pdfUrl}
              className="w-full h-full border-0"
              title="PDF Viewer"
            />
          )}
        </div>
      </div>
    </div>
  )
}
