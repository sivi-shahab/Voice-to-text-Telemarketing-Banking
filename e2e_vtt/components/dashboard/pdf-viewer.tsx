"use client"

import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { X, Download, FileText, Calendar, User, ExternalLink } from "lucide-react"
import type { TicketData } from "./dashboard"

interface PDFViewerProps {
  ticket: TicketData
  onClose: () => void
}

export function PDFViewer({ ticket, onClose }: PDFViewerProps) {
  const [isLoading, setIsLoading] = useState(true)

  const handleDownload = () => {
    const link = document.createElement("a")
    link.href = ticket.pdfUrl || "/placeholder.pdf"
    link.download = `${ticket.ticketNumber}.pdf`
    link.click()
  }

  const handleExternalView = () => {
    window.open(ticket.pdfUrl || "/placeholder.pdf", "_blank")
  }

  const getStatusBadge = (status: TicketData["status"]) => {
    const variants = {
      open: "bg-red-500/10 text-red-500 border-red-500/20",
      "in-progress": "bg-yellow-500/10 text-yellow-500 border-yellow-500/20",
      closed: "bg-green-500/10 text-green-500 border-green-500/20",
    }

    const labels = {
      open: "Terbuka",
      "in-progress": "Dalam Proses",
      closed: "Selesai",
    }

    return (
      <Badge variant="outline" className={variants[status]}>
        {labels[status]}
      </Badge>
    )
  }

  const getPriorityBadge = (priority: TicketData["priority"]) => {
    const variants = {
      low: "bg-blue-500/10 text-blue-500 border-blue-500/20",
      medium: "bg-orange-500/10 text-orange-500 border-orange-500/20",
      high: "bg-red-500/10 text-red-500 border-red-500/20",
    }

    const labels = {
      low: "Rendah",
      medium: "Sedang",
      high: "Tinggi",
    }

    return (
      <Badge variant="outline" className={variants[priority]}>
        {labels[priority]}
      </Badge>
    )
  }

  return (
    <div className="fixed inset-0 bg-black/50 flex items-center justify-center p-4 z-50">
      <div className="bg-background rounded-lg shadow-xl w-full max-w-6xl h-[90vh] flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between p-4 border-b border-border">
          <div className="flex items-center gap-3">
            <FileText className="h-5 w-5 text-primary" />
            <div>
              <h2 className="text-lg font-semibold text-foreground">PDF Viewer - {ticket.ticketNumber}</h2>
              <p className="text-sm text-muted-foreground">{ticket.title}</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button variant="outline" size="sm" onClick={handleExternalView}>
              <ExternalLink className="h-4 w-4 mr-2" />
              Buka di Tab Baru
            </Button>
            <Button variant="outline" size="sm" onClick={handleDownload}>
              <Download className="h-4 w-4 mr-2" />
              Unduh PDF
            </Button>
            <Button variant="outline" size="sm" onClick={onClose}>
              <X className="h-4 w-4" />
            </Button>
          </div>
        </div>

        <div className="flex flex-1 overflow-hidden">
          {/* Sidebar with ticket details */}
          <div className="w-80 border-r border-border p-4 overflow-y-auto">
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-base">Detail Tiket</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <label className="text-sm font-medium text-muted-foreground">Nomor Tiket</label>
                  <p className="font-mono text-sm mt-1">{ticket.ticketNumber}</p>
                </div>

                <div>
                  <label className="text-sm font-medium text-muted-foreground">Judul</label>
                  <p className="text-sm mt-1">{ticket.title}</p>
                </div>

                <div>
                  <label className="text-sm font-medium text-muted-foreground">Deskripsi</label>
                  <p className="text-sm mt-1 text-muted-foreground">{ticket.description}</p>
                </div>

                <div className="flex gap-4">
                  <div>
                    <label className="text-sm font-medium text-muted-foreground">Status</label>
                    <div className="mt-1">{getStatusBadge(ticket.status)}</div>
                  </div>
                  <div>
                    <label className="text-sm font-medium text-muted-foreground">Prioritas</label>
                    <div className="mt-1">{getPriorityBadge(ticket.priority)}</div>
                  </div>
                </div>

                <div>
                  <label className="text-sm font-medium text-muted-foreground">Tanggal Dibuat</label>
                  <div className="flex items-center gap-2 mt-1">
                    <Calendar className="h-4 w-4 text-muted-foreground" />
                    <span className="text-sm">{new Date(ticket.createdAt).toLocaleDateString("id-ID")}</span>
                  </div>
                </div>

                <div>
                  <label className="text-sm font-medium text-muted-foreground">Assignee</label>
                  <div className="flex items-center gap-2 mt-1">
                    <User className="h-4 w-4 text-muted-foreground" />
                    <span className="text-sm">{ticket.assignee}</span>
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* PDF Viewer */}
          <div className="flex-1 p-4">
            <div className="w-full h-full bg-muted rounded-lg flex items-center justify-center relative overflow-hidden">
              {isLoading && (
                <div className="absolute inset-0 flex items-center justify-center bg-background/80">
                  <div className="text-center">
                    <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary mx-auto mb-2"></div>
                    <p className="text-sm text-muted-foreground">Memuat PDF...</p>
                  </div>
                </div>
              )}

              {/* PDF Embed */}
              <iframe
                src={`/placeholder.svg?height=800&width=600&query=PDF document preview for ticket ${ticket.ticketNumber}`}
                className="w-full h-full border-0 rounded-lg"
                title={`PDF - ${ticket.ticketNumber}`}
                onLoad={() => setIsLoading(false)}
              />

              {/* Fallback content */}
              <div className="absolute inset-0 flex items-center justify-center bg-muted/50 backdrop-blur-sm">
                <div className="text-center p-8">
                  <FileText className="h-16 w-16 text-muted-foreground mx-auto mb-4" />
                  <h3 className="text-lg font-semibold text-foreground mb-2">Preview PDF</h3>
                  <p className="text-sm text-muted-foreground mb-4">Dokumen PDF untuk tiket {ticket.ticketNumber}</p>
                  <div className="flex gap-2 justify-center">
                    <Button variant="outline" onClick={handleExternalView}>
                      <ExternalLink className="h-4 w-4 mr-2" />
                      Buka di Tab Baru
                    </Button>
                    <Button onClick={handleDownload}>
                      <Download className="h-4 w-4 mr-2" />
                      Unduh PDF
                    </Button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
