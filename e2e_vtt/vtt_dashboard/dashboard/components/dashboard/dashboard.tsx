// app/dashboard/dashboard.tsx
"use client"

import { useState, useEffect } from "react"
import { useAuth } from "@/hooks/use-auth"
import { Header } from "./header"
import { SearchSection } from "./search-section"
import { TicketTable } from "./ticket-table"
import { PDFViewer } from "./pdf-viewer"
import { SearchSectionHistory } from "./search-section-history"
import { HistoryTable } from "./history-table"

// Tipe dipindah ke ticket-table.tsx, tapi kita re-export agar konsisten
export type { BackendTicket } from "./ticket-table"

type RowWithUrls = import("./ticket-table").BackendTicket & {
  __viewUrl?: string
  __downloadUrl?: string
}

function normalizeBase(u: string) {
  let x = (u || "").trim()
  if (x.endsWith(":")) x = x.slice(0, -1)
  while (x.endsWith("/")) x = x.slice(0, -1)
  return x
}

const API_TICKETS = normalizeBase(process.env.NEXT_PUBLIC_API_URL || "https://dashboard-vctx.bankmega.local")
const API_FILES = normalizeBase(process.env.NEXT_PUBLIC_API_DB_URL || "https://dashboard-vctx.bankmega.local")

const apiTickets = (p: string) => `${API_TICKETS}${p.startsWith("/") ? "" : "/"}${p}`
const apiFiles = (p: string) => `${API_FILES}${p.startsWith("/") ? "" : "/"}${p}`

export function Dashboard() {
  const { user } = useAuth()
  
  // =============== TAB 1: CARI TIKET (100% SAMA SEPERTI VERSI LAMA) ===============
  const [rows, setRows] = useState<RowWithUrls[]>([])
  const [showPDFViewer, setShowPDFViewer] = useState(false)
  const [isSearching, setIsSearching] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [selectedTicket, setSelectedTicket] = useState<RowWithUrls | null>(null)

  const handleSearch = async (ticketId: string) => {
    setIsSearching(true)
    setError(null)
    try {
      const res = await fetch(
        apiTickets(`/tickets?id=${encodeURIComponent(ticketId)}&limit=25&offset=0`),
        { headers: { accept: "application/json" }, cache: "no-store" }
      )
      if (!res.ok) {
        throw new Error(await res.text().catch(() => `HTTP ${res.status}`))
      }
      const data = (await res.json()) as { total: number; items: import("./ticket-table").BackendTicket[] }
      const baseRows = data.items || []
      const rowsWithUrls: RowWithUrls[] = baseRows.map(row => {
        const id = row.tiket_id || row.id
        return {
          ...row,
          __viewUrl: apiFiles(`/api/view-stream/${encodeURIComponent(id)}`),
          __downloadUrl: apiFiles(`/api/download/${encodeURIComponent(id)}`)
        }
      })
      if (rowsWithUrls.length === 0) {
        setError(`Tidak ada tiket ditemukan untuk ID: ${ticketId}`)
      }
      setRows(rowsWithUrls)
    } catch (e) {
      console.error("Error saat search:", e)
      setError("Gagal melakukan pencarian tiket. Silakan coba lagi.")
      setRows([])
    } finally {
      setIsSearching(false)
    }
  }

  const handleViewPDF = (ticket: RowWithUrls) => {
    const id = ticket.tiket_id || ticket.id
    if (!id) {
      console.error("Ticket ID kosong")
      setError("Ticket ID tidak valid")
      return
    }
    const viewUrl = apiFiles(`/api/view-stream/${encodeURIComponent(id)}`)
    console.log("[FE] Membuka PDF:", viewUrl)
    setSelectedTicket({ ...ticket, __viewUrl: viewUrl })
    setShowPDFViewer(true)
  }

  const handleDownloadPDF = (ticket: RowWithUrls) => {
    const id = ticket.tiket_id || ticket.id
    if (!id) {
      console.error("Ticket ID kosong")
      setError("Ticket ID tidak valid")
      return
    }
    const downloadUrl = apiFiles(`/api/download/${encodeURIComponent(id)}`)
    console.log("[FE] Downloading PDF:", downloadUrl)
    window.open(downloadUrl, "_blank")
  }

  const handleClosePDFViewer = () => {
    setShowPDFViewer(false)
    setSelectedTicket(null)
  }

  // =============== TAB 2: HISTORY DATA ===============
  const [activeTab, setActiveTab] = useState<"search" | "history">("search")
  const [historyRows, setHistoryRows] = useState<import("./ticket-table").BackendTicket[]>([])
  const [isFetchingHistory, setIsFetchingHistory] = useState(false)
  const [historyError, setHistoryError] = useState<string | null>(null)
  const [currentPage, setCurrentPage] = useState(1)
  const [totalPages, setTotalPages] = useState(1)
  const [historySearchQuery, setHistorySearchQuery] = useState("")

  const fetchHistoryData = async (page: number = 1, search: string = "") => {
    setIsFetchingHistory(true)
    setHistoryError(null)
    try {
      const params = new URLSearchParams({
        limit: "50",
        page: String(page),
        ...(search && { q: search })
      })

      const res = await fetch(
        `${apiTickets("/tickets/history")}?${params}`,
        {
          headers: {
            accept: "application/json",
            "Cache-Control": "no-cache, no-store, must-revalidate"
          },
          cache: "no-store"
        }
      )

      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()
      const { items = [], totalPages: total = 1 } = data

      setHistoryRows(items)
      setTotalPages(total)
      setCurrentPage(page)
    } catch (e) {
      console.error("Error fetching history:", e)
      setHistoryError("Gagal memuat data history.")
      setHistoryRows([])
    } finally {
      setIsFetchingHistory(false)
    }
  }

  const triggerRefresh = async () => {
    setIsFetchingHistory(true)
    setHistoryError(null)
    try {
      // 🔁 Panggil API refresh
      const refreshRes = await fetch(apiTickets("/api/refresh"), {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          accept: "application/json"
        },
        cache: "no-store"
      })

      if (!refreshRes.ok) {
        throw new Error(`Refresh gagal: ${refreshRes.status}`)
      }

      // ✅ Ambil data terbaru
      await fetchHistoryData(currentPage, historySearchQuery)
    } catch (e) {
      console.error("Error during refresh:", e)
      setHistoryError("Gagal memperbarui data. Silakan coba lagi.")
    } finally {
      setIsFetchingHistory(false)
    }
  }

  const handleHistorySearch = (query: string) => {
    setHistorySearchQuery(query)
    setCurrentPage(1)
  }

  const handleHistoryReset = () => {
    setHistorySearchQuery("")
    setCurrentPage(1)
  }

  useEffect(() => {
    if (activeTab === "history") {
      fetchHistoryData(currentPage, historySearchQuery)
    }
  }, [activeTab, currentPage, historySearchQuery])

  // =============== RENDER ===============
  return (
    <div className="min-h-screen bg-background">
      <Header user={user} />
      
      <main className="container mx-auto px-4 py-6 space-y-6">
        <div className="flex border-b">
          <button
            className={`px-4 py-2 font-medium ${activeTab === "search" ? "text-primary border-b-2 border-primary" : "text-muted-foreground"}`}
            onClick={() => setActiveTab("search")}
          >
            Cari Tiket
          </button>
          <button
            className={`px-4 py-2 font-medium ${activeTab === "history" ? "text-primary border-b-2 border-primary" : "text-muted-foreground"}`}
            onClick={() => {
              setActiveTab("history")
              if (currentPage !== 1) setCurrentPage(1)
            }}
          >
            History Data
          </button>
        </div>

        {activeTab === "search" ? (
          <>
            <SearchSection 
              onSearch={handleSearch} 
              isSearching={isSearching} 
            />
            {error && (
              <div className="bg-red-50 border border-red-200 rounded-lg p-4 text-red-800">
                {error}
              </div>
            )}
            <TicketTable 
              rows={rows} 
              onViewPDF={handleViewPDF} 
              onDownloadPDF={handleDownloadPDF} 
            />
          </>
        ) : (
          <>
            <SearchSectionHistory
              onSearch={handleHistorySearch}
              onReset={handleHistoryReset}
              disabled={isFetchingHistory}
              initialQuery={historySearchQuery}
            />
            <HistoryTable
              rows={historyRows}
              isLoading={isFetchingHistory}
              error={historyError}
              currentPage={currentPage}
              totalPages={totalPages}
              onRefresh={triggerRefresh}
              onPageChange={setCurrentPage}
              searchQuery={historySearchQuery}
            />
          </>
        )}
      </main>

      {showPDFViewer && selectedTicket && (
        <PDFViewer
          ticket={selectedTicket}
          onClose={handleClosePDFViewer}
        />
      )}
    </div>
  )
}