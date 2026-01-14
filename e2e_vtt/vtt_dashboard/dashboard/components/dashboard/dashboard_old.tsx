"use client"

import { useState } from "react"
import { useAuth } from "@/hooks/use-auth"
import { Header } from "./header"
import { SearchSection } from "./search-section"
import { TicketTable } from "./ticket-table"
import { PDFViewer } from "./pdf-viewer"

export interface TicketData {
  id: string
  ticketNumber: string
  title: string
  status: "open" | "in-progress" | "closed"
  priority: "low" | "medium" | "high"
  createdAt: string
  assignee: string
  description: string
  pdfUrl?: string
}

export function Dashboard() {
  const { user } = useAuth()
  const [searchResults, setSearchResults] = useState<TicketData[]>([])
  const [selectedTicket, setSelectedTicket] = useState<TicketData | null>(null)
  const [showPDFViewer, setShowPDFViewer] = useState(false)
  const [isSearching, setIsSearching] = useState(false)

  const handleSearch = async (ticketId: string) => {
    setIsSearching(true)

    // Simulate API call
    await new Promise((resolve) => setTimeout(resolve, 1000))

    // Mock data - in real app, this would come from API
    const mockResults: TicketData[] = [
      {
        id: "1",
        ticketNumber: ticketId || "TKT-001",
        title: "Masalah Login Sistem",
        status: "open",
        priority: "high",
        createdAt: "2024-01-15",
        assignee: "John Doe",
        description: "User tidak dapat login ke sistem dengan kredensial yang benar",
        pdfUrl: "/placeholder.pdf",
      },
      {
        id: "2",
        ticketNumber: ticketId ? `${ticketId}-002` : "TKT-002",
        title: "Error Database Connection",
        status: "in-progress",
        priority: "medium",
        createdAt: "2024-01-14",
        assignee: "Jane Smith",
        description: "Koneksi database terputus secara intermiten",
        pdfUrl: "/placeholder.pdf",
      },
    ]

    setSearchResults(mockResults)
    setIsSearching(false)
  }

  const handleViewPDF = (ticket: TicketData) => {
    setSelectedTicket(ticket)
    setShowPDFViewer(true)
  }

  const handleDownloadPDF = (ticket: TicketData) => {
    // In real app, this would download the actual PDF
    const link = document.createElement("a")
    link.href = ticket.pdfUrl || "/placeholder.pdf"
    link.download = `${ticket.ticketNumber}.pdf`
    link.click()
  }

  return (
    <div className="min-h-screen bg-background">
      <Header user={user} />

      <main className="container mx-auto px-4 py-6 space-y-6">
        <SearchSection onSearch={handleSearch} isSearching={isSearching} />

        {searchResults.length > 0 && (
          <TicketTable tickets={searchResults} onViewPDF={handleViewPDF} onDownloadPDF={handleDownloadPDF} />
        )}
      </main>

      {showPDFViewer && selectedTicket && <PDFViewer ticket={selectedTicket} onClose={() => setShowPDFViewer(false)} />}
    </div>
  )
}
